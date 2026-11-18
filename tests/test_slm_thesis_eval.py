"""Post-hoc TOVA restores full checkpoints and preserves historical metrics."""
from dataclasses import asdict, replace
from functools import partial
import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from experiments.slm.thesis_train import prepare
from experiments.slm.thesis_eval import (data_config, load_full_checkpoint,
    evaluate_teacher_forced, evaluate_generation, load_dataset_config, main)
from needle_task import train
from needle_task.data import CharTokenizer, NeedleDataset, collate_examples


def checkpoint(tmp_path):
    spec = dict(schema_version=1, precision='fp32_native_bf16', training={},
        model=dict(kind='attention', policy='full', capacity=None, window=None,
                   sinks=None, tie_break='evict_low_index'),
        benchmark_args=['--task','copy','--context-length','8:16','--needle-length','2',
            '--max-seq-len','32','--train-examples','20','--val-examples','7',
            '--n-layers','2','--d-model','16','--n-heads','2','--d-ff','24',
            '--dropout','0','--no-curriculum-evict','--device','cpu'])
    args, factory, _ = prepare(spec)
    cfg = data_config(args)
    tokenizer = CharTokenizer(cfg)
    model = factory(pad_id=tokenizer.pad_id, **train.model_config(args,tokenizer.vocab_size))
    path = tmp_path/'full.pt'
    torch.save(dict(args=vars(args),model_state_dict=model.state_dict()),path)
    return path,cfg,tokenizer,model


def test_strict_full_restore_and_no_added_parameters(tmp_path):
    path,cfg,tok,original = checkpoint(tmp_path)
    model,tokenizer,provenance = load_full_checkpoint(path,device='cpu')
    assert tokenizer.itos == tok.itos
    assert provenance['checkpoint_sha256'] and provenance['training_policy'] == 'full'
    for key,value in original.state_dict().items():
        if isinstance(value,torch.Tensor):
            torch.testing.assert_close(value,model.state_dict()[key],atol=0,rtol=0)
    assert not model.training
    saved = torch.load(path,weights_only=False)
    del saved['model_state_dict']['reader.tok_emb.weight']
    torch.save(saved,path)
    with pytest.raises(RuntimeError,match='Missing key'):
        load_full_checkpoint(path,device='cpu')


@pytest.mark.parametrize('mutation',['policy','extra_state','native','missing_spec'])
def test_rejects_incompatible_checkpoint(tmp_path,mutation):
    path,_,_,_ = checkpoint(tmp_path)
    saved = torch.load(path,weights_only=False)
    spec = json.loads(saved['args']['thesis_spec'])
    if mutation == 'policy':
        spec['model']['policy'] = 'tova'; spec['model']['capacity'] = 4
    elif mutation == 'native':
        spec['model']['kind'] = 'native'
    elif mutation == 'extra_state':
        saved['model_state_dict']['_extra_state']['capacity'] = 4
    if mutation == 'missing_spec':
        del saved['args']['thesis_spec']
    else:
        saved['args']['thesis_spec'] = json.dumps(spec)
    torch.save(saved,path)
    with pytest.raises((ValueError,RuntimeError)):
        load_full_checkpoint(path,device='cpu')


@pytest.mark.parametrize('capacity',[0,4,64])
def test_streaming_metrics_and_generation_match_historical_path(tmp_path,capacity):
    path,cfg,tok,_ = checkpoint(tmp_path)
    model,_,_ = load_full_checkpoint(path,device='cpu')
    model.policy,model.capacity = 'tova',capacity
    dataset = NeedleDataset(cfg,'val',tok)
    train.load_torch()
    loader = DataLoader(dataset,batch_size=3,collate_fn=partial(collate_examples,pad_id=tok.pad_id))
    expected = train.evaluate_teacher_forced(model,loader,'cpu',None,1,1,False)
    adapter = model.adapter()
    actual = evaluate_teacher_forced(adapter,dataset,examples=7,batch_size=3,device='cpu')
    assert actual == pytest.approx(expected,abs=1e-6)
    stats = {}
    expected_exact = train.evaluate_generation(model,dataset,tok,'cpu',7,False,stats=stats)
    actual_generation = evaluate_generation(adapter,dataset,tok,examples=7,batch_size=3,device='cpu')
    assert actual_generation == dict(exact=expected_exact,**stats)


def test_cli_requires_explicit_dataset_and_limits_and_writes_provenance(tmp_path):
    path,cfg,_,_ = checkpoint(tmp_path)
    dataset_path = tmp_path/'data.json'
    dataset_path.write_text(json.dumps(asdict(cfg)))
    output = tmp_path/'eval.json'
    main(['--checkpoint',str(path),'--dataset-config',str(dataset_path),'--split','val',
          '--capacity','4','--tie-break','evict_low_index','--batch-size','3',
          '--teacher-forced-examples','7','--generation-examples','7',
          '--device','cpu','--output',str(output)])
    result = json.loads(output.read_text())
    assert result['policy']['prefill_convention'] == 'streaming'
    assert result['evaluation']['split'] == 'val'
    assert result['checkpoint']['training_policy'] == 'full'
    data = asdict(cfg); del data['seed']; dataset_path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='complete DataConfig'):
        load_dataset_config(dataset_path)


def test_generation_prefills_once_then_continues_same_cache(tmp_path,monkeypatch):
    path,cfg,tok,_ = checkpoint(tmp_path)
    model,_,_ = load_full_checkpoint(path,device='cpu')
    model.policy,model.capacity = 'tova',4
    adapter = model.adapter()
    dataset = NeedleDataset(replace(cfg,context_length=12,needle_length=3),'val',tok)
    original_prefill,original_step = adapter.prefill,adapter.step
    calls,steps,caches = [],[],[]
    def prefill(ids,cache,**kwargs):
        assert not kwargs.get('return_all_logits',False)
        result = original_prefill(ids,cache,**kwargs)
        calls.append((cache,len(steps)))
        caches.append(cache)
        assert result.shape == (len(ids),tok.vocab_size)
        return result
    def step(ids,cache):
        result = original_step(ids,cache)
        steps.append(cache)
        assert result.ndim == 2
        assert all(layer.key.shape[2] <= 4 for layer in cache.layers)
        return result
    monkeypatch.setattr(adapter,'prefill',prefill)
    monkeypatch.setattr(adapter,'step',step)
    evaluate_generation(adapter,dataset,tok,examples=7,batch_size=3,device='cpu')
    assert len(caches) == 3 and len({id(c) for c in caches}) == 3
    for cache,end_of_prefill in calls:
        assert steps[end_of_prefill:end_of_prefill+2] == [cache,cache]


def test_noncontiguous_supervision_and_unequal_batch_token_counts(tmp_path):
    path,cfg,tok,_ = checkpoint(tmp_path)
    model,_,_ = load_full_checkpoint(path,device='cpu')
    model.policy,model.capacity = 'tova',4
    dataset = NeedleDataset(cfg,'val',tok)
    items = [dataset[i] for i in range(7)]
    for i,item in enumerate(items):
        item['answer_mask'].zero_()
        item['answer_mask'][1::i+2] = True
        item['target_ids'] = item['input_ids'].roll(1)
    train.load_torch()
    loader = DataLoader(items,batch_size=3,collate_fn=partial(collate_examples,pad_id=tok.pad_id))
    expected = train.evaluate_teacher_forced(model,loader,'cpu',None,1,1,False)
    actual = evaluate_teacher_forced(model.adapter(),items,examples=7,batch_size=3,device='cpu')
    assert actual == pytest.approx(expected,abs=1e-6)


def test_requested_example_limits_are_never_silently_clipped(tmp_path):
    path,cfg,tok,_ = checkpoint(tmp_path)
    model,_,_ = load_full_checkpoint(path,device='cpu')
    dataset = NeedleDataset(cfg,'val',tok)
    with pytest.raises(ValueError,match='available prefix'):
        evaluate_teacher_forced(model.adapter(),dataset,examples=8,batch_size=3,device='cpu')


def test_output_cannot_overwrite_checkpoint(tmp_path):
    path,cfg,_,_ = checkpoint(tmp_path)
    data = tmp_path/'data.json'; data.write_text(json.dumps(asdict(cfg)))
    original = path.read_bytes()
    with pytest.raises(ValueError,match='output must differ'):
        main(['--checkpoint',str(path),'--dataset-config',str(data),'--split','val',
              '--capacity','4','--tie-break','evict_low_index','--batch-size','3',
              '--teacher-forced-examples','7','--generation-examples','7',
              '--device','cpu','--output',str(path)])
    assert path.read_bytes() == original


def test_temporary_output_cannot_overwrite_checkpoint(tmp_path):
    path,cfg,_,_ = checkpoint(tmp_path)
    checkpoint_path=tmp_path/'result.json.tmp';path.rename(checkpoint_path)
    data=tmp_path/'data.json';data.write_text(json.dumps(asdict(cfg)))
    original=checkpoint_path.read_bytes()
    with pytest.raises(ValueError,match='temporary output'):
        main(['--checkpoint',str(checkpoint_path),'--dataset-config',str(data),'--split','val',
              '--capacity','4','--tie-break','evict_low_index','--batch-size','3',
              '--teacher-forced-examples','7','--generation-examples','7',
              '--device','cpu','--output',str(tmp_path/'result.json')])
    assert checkpoint_path.read_bytes()==original


def test_teacher_exact_counts_only_causally_shifted_masked_targets():
    class Scripted:
        def new_cache(self): return [0]
        def step(self,ids,cache):
            logits = torch.zeros(len(ids),6)
            logits[:,[2,0,4][cache[0]]] = 5
            cache[0] += 1
            return logits
    items = [dict(input_ids=torch.tensor([1,2,3,4]),answer_mask=torch.tensor(mask))
             for mask in ([False,True,False,True],[False,False,True,True])]
    result = evaluate_teacher_forced(Scripted(),items,examples=2,batch_size=2,device='cpu')
    assert result['token_acc'] == .75 and result['exact'] == .5


def test_generation_retains_ruler_set_metric_and_position_counts():
    class Dataset:
        cfg = SimpleNamespace(task='ruler_vt')
        def __len__(self): return 1
        def __getitem__(self,i):
            return dict(input_ids=torch.tensor([1,2,3,4]),answer_start=1,answer='a b')
    class Scripted:
        def new_cache(self): return [0]
        def prefill(self,ids,cache): return self.step(ids[:,0],cache)
        def step(self,ids,cache):
            logits = torch.zeros(len(ids),128)
            logits[:,ord('b a'[cache[0]])] = 5
            cache[0] += 1
            return logits
    tokenizer = SimpleNamespace(decode=lambda ids: ''.join(map(chr,ids)))
    result = evaluate_generation(Scripted(),Dataset(),tokenizer,examples=1,batch_size=1,device='cpu')
    assert result == dict(exact=1.,pos_hit=1,pos_n=3,live_hit=1,live_n=3)
