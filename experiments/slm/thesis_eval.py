"""Evaluate TOVA on an explicitly paired full-Transformer thesis checkpoint."""
import argparse
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.slm.thesis_train import prepare
from needle_task import train
from needle_task.config import DataConfig, assoc_recall_kwargs, parse_range
from needle_task.data import CharTokenizer, NeedleDataset
from needle_task.mqar import atomic_mqar
from needle_task.slm.thesis_streaming import StreamingTransformer


def data_config(args):
    """The same initial dataset construction as needle_task.train.main."""
    return DataConfig(task=args.task, haystack=args.haystack, train_examples=args.train_examples,
        context_length=parse_range(args.context_length), num_needles=parse_range(args.num_needles),
        needle_length=parse_range(args.needle_length), max_seq_len=args.max_seq_len,
        payload_vocab_size=args.payload_vocab_size, seed=args.seed, **assoc_recall_kwargs(args))


def load_dataset_config(path):
    values = json.loads(Path(path).read_text())
    if not isinstance(values,dict) or set(values) != {f.name for f in fields(DataConfig)}:
        raise ValueError('Dataset JSON must specify the complete DataConfig, without inferred defaults')
    return DataConfig(**{k:tuple(v) if isinstance(v,list) else v for k,v in values.items()})


def _character_scope(cfg):
    if atomic_mqar(cfg) or cfg.mkvt_tokenization != 'legacy':
        raise ValueError('Only the selected historical character/legacy tokenization is supported')


def load_full_checkpoint(path, *, device):
    """Restore the saved full policy strictly; TOVA is never part of training state."""
    path = Path(path)
    with path.open('rb') as source:
        digest = hashlib.file_digest(source,'sha256').hexdigest()
    checkpoint = torch.load(path,map_location='cpu',weights_only=False)
    if not isinstance(checkpoint,dict) or not {'args','model_state_dict'} <= checkpoint.keys():
        raise ValueError('Require a current small-benchmark thesis checkpoint')
    saved = checkpoint['args']
    if not isinstance(saved,dict) or not isinstance(saved.get('thesis_spec'),str):
        raise ValueError('Require the saved thesis specification; legacy checkpoints are unsupported')
    spec = json.loads(saved['thesis_spec'])
    if spec.get('model',{}).get('kind') != 'attention' or spec['model'].get('policy') != 'full':
        raise ValueError('Paired checkpoint must be a pure full-attention Transformer')
    args,factory,protocol = prepare(spec)
    cfg = data_config(args)
    _character_scope(cfg)
    tokenizer = CharTokenizer(cfg)
    saved_args = argparse.Namespace(**saved)
    if (CharTokenizer(data_config(saved_args)).itos != tokenizer.itos or
        train.model_config(saved_args,tokenizer.vocab_size) != train.model_config(args,tokenizer.vocab_size)):
        raise ValueError('Saved model/tokenizer arguments disagree with the thesis specification')
    if protocol is not None:
        raise ValueError('The full checkpoint must not require a training protocol')
    state = checkpoint['model_state_dict']
    if any(v.is_floating_point() and v.dtype != torch.float32 for v in state.values()
           if isinstance(v,torch.Tensor)):
        raise ValueError('Require the selected FP32 checkpoint weights')
    model = factory(pad_id=tokenizer.pad_id,**train.model_config(args,tokenizer.vocab_size))
    model.load_state_dict(state,strict=True)
    model.to(device).eval()
    return model,tokenizer,dict(path=str(path.resolve()),checkpoint_sha256=digest,
                               training_policy='full',thesis_spec=spec)


def _limits(dataset,examples,batch_size):
    if type(examples) is not int or not 0 < examples <= len(dataset):
        raise ValueError('examples must explicitly select a positive available prefix of the split')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be positive')


@torch.no_grad()
def evaluate_teacher_forced(adapter,dataset,*,examples,batch_size,device):
    """Source mean-of-batch masked token CE, token accuracy and whole-answer exact."""
    _limits(dataset,examples,batch_size)
    losses = tokens = hits = exact = batches = 0
    for start in range(0,examples,batch_size):
        groups = {}
        for i in range(start,min(start+batch_size,examples)):
            item = dataset[i]
            groups.setdefault(len(item['input_ids']),[]).append(item)
        batch_loss = batch_tokens = 0
        for length,items in groups.items():
            ids = torch.stack([x['input_ids'] for x in items]).to(device)
            targets = torch.stack([x.get('target_ids',x['input_ids']) for x in items]).to(device)
            mask = torch.stack([x['answer_mask'] for x in items]).to(device)
            correct = torch.ones(len(items),dtype=torch.bool,device=device)
            cache = adapter.new_cache()
            for t in range(length-1):
                logits = adapter.step(ids[:,t],cache)
                active = mask[:,t+1]
                n = int(active.sum())
                if n:
                    batch_loss += float(F.cross_entropy(logits[active],targets[:,t+1][active],reduction='sum'))
                    batch_tokens += n
                matched = logits.argmax(-1) == targets[:,t+1]
                hits += int((matched & active).sum())
                correct &= matched | ~active
            exact += int(correct.sum())
        if not batch_tokens:
            raise ValueError('Evaluation batch has no supervised next-token targets')
        losses += batch_loss/batch_tokens
        tokens += batch_tokens
        batches += 1
    return dict(loss=losses/batches,token_acc=hits/tokens,exact=exact/examples)


@torch.no_grad()
def evaluate_generation(adapter,dataset,tokenizer,*,examples,batch_size,device):
    """Historical reference-length greedy generation, with one persistent cache."""
    _limits(dataset,examples,batch_size)
    groups = {}
    for i in range(examples):
        item = dataset[i]
        groups.setdefault((item['answer_start'],len(item['answer'])),[]).append(i)
    correct = 0
    stats = dict(pos_hit=0,pos_n=0,live_hit=0,live_n=0)
    for (prefix_length,steps),indices in groups.items():
        if prefix_length < 1 or steps < 1:
            raise ValueError('Generation requires a nonempty prompt and reference answer')
        for start in range(0,len(indices),batch_size):
            items = [dataset[i] for i in indices[start:start+batch_size]]
            ids = torch.stack([x['input_ids'][:prefix_length] for x in items]).to(device)
            cache = adapter.new_cache()
            logits = adapter.prefill(ids,cache)
            generated = []
            for t in range(steps):
                token = logits.argmax(-1)
                generated.append(token.cpu())
                if t+1 < steps:
                    logits = adapter.step(token,cache)
            for row,item in zip(torch.stack(generated,1),items):
                decoded = tokenizer.decode(row.tolist())
                answer = item['answer']
                correct += train.answer_matches(dataset.cfg.task,decoded,answer)
                stats['pos_hit'] += sum(a == b for a,b in zip(decoded,answer))
                stats['pos_n'] += len(answer)
                stats['live_hit'] += sum(a == b for a,b in zip(decoded,answer) if b != '~')
                stats['live_n'] += sum(b != '~' for b in answer)
    return dict(exact=correct/examples,**stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','dataset-config','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--split',choices=('train','val','test'),required=True)
    parser.add_argument('--tie-break',choices=('evict_low_index','evict_high_index'),required=True)
    for name in ('capacity','batch-size','teacher-forced-examples','generation-examples'):
        parser.add_argument('--'+name,type=int,required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args(argv)
    temporary = args.output.with_suffix(args.output.suffix+'.tmp')
    inputs = {args.checkpoint.resolve(),args.dataset_config.resolve()}
    if any(path.resolve() in inputs for path in (args.output,temporary)):
        raise ValueError('Evaluation output must differ from its checkpoint and dataset inputs, including temporary output')
    model,tokenizer,checkpoint = load_full_checkpoint(args.checkpoint,device=args.device)
    cfg = load_dataset_config(args.dataset_config)
    _character_scope(cfg)
    if CharTokenizer(cfg).itos != tokenizer.itos:
        raise ValueError('Evaluation tokenizer differs from the checkpoint tokenizer')
    dataset = NeedleDataset(cfg,args.split,tokenizer)
    policy = dict(policy='tova',capacity=args.capacity,window=None,sinks=None,
                  tie_break=args.tie_break,prefill_convention='streaming')
    adapter = StreamingTransformer(model.reader,**policy)
    common = dict(batch_size=args.batch_size,device=args.device)
    result = dict(schema_version=1,checkpoint=checkpoint,policy=policy,
        evaluation=dict(dataset=asdict(cfg),split=args.split,batch_size=args.batch_size,
            teacher_forced_examples=args.teacher_forced_examples,generation_examples=args.generation_examples),
        teacher_forced=evaluate_teacher_forced(adapter,dataset,examples=args.teacher_forced_examples,**common),
        generation=evaluate_generation(adapter,dataset,tokenizer,examples=args.generation_examples,**common))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
