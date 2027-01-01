"""Scorer transfer with a shared tokenizer: a trained scorer on a reader it was never trained with, evaluated
zero-shot. The scorer keeps its trained memory layout and reads token embeddings from a table chosen per experiment
(its source model's, or the new reader's); the reader reads with its own embeddings and its own weights. Readers: the
post-trained 400M Transformer (2K pretraining, 8K task attention) converted to an SSA reader (scorer_retrofit), and
Qwen3 behind the SSA adapter (qwen_ssa). The different-tokenizer reader is gemma_transfer.py.

Generation is native greedy (qwen_retrofit_eval.greedy: cached drafts accepted only where one native forward of the
same padded shape agrees), so a 400M cell scored here equals what evaluate.py's full-prefix recomputation gives.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from unittest import mock

import torch
from torch import nn
import torch.nn.functional as F

from ..ssa_parallel import forward_parallel, sweep_decisions
from .cached_decode import CachedDecoder
from .data import ExampleCorpus, atomic_json, file_hash


class TransferCachedDecoder(CachedDecoder):
    """CachedDecoder over a TransferLM: the reader steps with its own embeddings, the scorer scores with the
    transfer model's embedding table. Plain learned re-scoring memory only."""

    def __init__(self, model):
        c = model.reader.cfg
        if (not isinstance(model, TransferLM) or c.position_mode != 'original' or c.evict_mode != 'learned' or c.evict_delay
                or c.score_ema or c.score_norm or c.mem_chunks < 1 or model.scorer.mode != 'rescore' or model.scorer.posf is not None):
            raise ValueError('Expected a transfer model with a plain learned re-scoring memory')
        self.backend, self.model, self.reader, self.cfg, self.ssa, self.kv, self.ids = 'sdpa', model, model.reader, c, True, [], None

    def _admit(self):
        c, ids = self.cfg, self.ids
        k = ids.shape[1] // c.chunk_size - 1
        if k < c.window_chunks: return
        full = torch.cat([self.order, ids.new_full((ids.shape[0], 1), k - c.window_chunks)], 1)
        if self.order.shape[1] < c.mem_chunks: self.order = full; return
        tokens = lambda chunks: ids.gather(1, (chunks[:, :, None]*c.chunk_size + torch.arange(c.chunk_size, device=ids.device)).flatten(1))
        window = torch.arange(k - c.window_chunks + 1, k + 1, device=ids.device).expand(ids.shape[0], -1)
        drop = self.model.scorer(*(self.model.features(tokens(x)) for x in (self.order, full[:, -1:], window))).argmin(1)
        keep = torch.arange(c.mem_chunks, device=ids.device).expand(ids.shape[0], -1)
        self.order = full.gather(1, keep + (keep >= drop[:, None]).long())


class TransferLM(nn.Module):
    """A frozen SSA reader with a scorer that reads `scorer_tok` instead of the reader's embeddings."""
    architecture, cached_decoder, evaluation_precision = 'ssa', TransferCachedDecoder, 'float32'   # loaders set the run's precision

    def __init__(self, reader, scorer, scorer_tok):
        super().__init__()
        if scorer_tok.num_embeddings != reader.cfg.vocab_size: raise ValueError('The scorer table must cover the reader vocabulary')
        self.reader, self.scorer, self.scorer_tok = reader, scorer, scorer_tok
        self.requires_grad_(False); self.eval()

    def features(self, ids):
        """[B, n*C] token ids -> [B, n, C, d] scorer features."""
        return self.scorer_tok(ids).unflatten(1, (-1, self.reader.cfg.chunk_size))

    def forward(self, input_ids, attention_mask=None, phase=None, grad_checkpoint=False, return_aux=False):
        if attention_mask is not None and (attention_mask[:, 1:] & ~attention_mask[:, :-1]).any():   # as LocalLM: right padding
            raise ValueError('Local readers require right padding')                                  # cannot reach earlier tokens
        c = self.reader.cfg; ids = F.pad(input_ids, (0, -input_ids.shape[1] % c.chunk_size), value=c.pad_id)
        feats = self.features(ids)
        mem = sweep_decisions(self.scorer, feats, feats.shape[1], c)
        logits = forward_parallel(self.reader, input_ids, mem, embeddings=self.reader.tok(ids))
        return (logits, mem) if return_aux else logits


def embedding(table):
    return nn.Embedding.from_pretrained(table.detach().float().clone(), freeze=True)


def load_400m(ssa_path, transformer_path, embeddings, context_limit, device):
    """The 400M SSA's scorer on the post-trained 400M Transformer converted to an SSA reader with the scorer's layout;
    the scorer reads the SSA reader's embeddings ('source') or the Transformer's ('reader'). Returns (model, info)."""
    from . import scorer_retrofit as sr
    from .models import make_model
    if embeddings not in ('source', 'reader'): raise ValueError('embeddings is source or reader')
    ssa, tx = (torch.load(p, map_location='cpu', weights_only=False) for p in (ssa_path, transformer_path))
    r, scorer = ssa['config']['model']['reader'], ssa['config']['model']['scorer']
    if ssa['config']['model']['architecture'] != 'ssa' or any(r[k] != v for k, v in sr.SSA_ONLY.items() if k not in ('seg_bias', 'kv_dtype', 'ste_temp')):
        raise ValueError('Expected a plain learned-memory SSA as the scorer source')
    mark = sr.marker(mem_chunks=r['mem_chunks'], window_chunks=r['window_chunks'], chunk_size=r['chunk_size'], scorer=scorer, reader_sha256='0'*64)
    model = make_model(sr.model_config(tx['config']['model'], mark, context_limit)); sr.load_reader(model, tx['model'])
    model.scorer.load_state_dict({k[len('scorer.'):]: v for k, v in ssa['model'].items() if k.startswith('scorer.')}, strict=True)
    t = TransferLM(model.reader, model.scorer, embedding(ssa['model']['reader.tok.weight'] if embeddings == 'source' else model.reader.tok.weight))
    t.evaluation_precision = 'bfloat16'
    return t.to(device), dict(embeddings=embeddings, scorer_source=str(ssa_path), reader=str(transformer_path), layout=[r['mem_chunks'], r['window_chunks'], r['chunk_size']])


def load_qwen(scorer_path, reader_model, reader_revision, device):
    """A Qwen retrofit scorer with its own Qwen3 base embeddings on another Qwen3 reader behind the SSA adapter, with
    the scorer's layout. Returns (model, checkpoint)."""
    from transformers import AutoModelForCausalLM
    from . import qwen_retrofit as qr
    ck = torch.load(scorer_path, map_location='cpu', weights_only=False); cfg, mark = ck['config'], ck['config']['protocol'][qr.KEY]
    hf = AutoModelForCausalLM.from_pretrained(reader_model, revision=reader_revision, torch_dtype=torch.float32, cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    model = qr.build(hf, mark, cfg['seed'])
    # Qwen3-1.7B differs from its Base only in pad_id and max_seq_len: pad_id fills the tail of the last partial chunk,
    # which no real position reads, and max_seq_len is not read on this path. Every other field must match.
    loose = lambda m: {**m, 'reader': {k: v for k, v in m['reader'].items() if k not in ('pad_id', 'max_seq_len')}}
    if loose(qr.model_config(model)) != loose(cfg['model']): raise ValueError('The new reader differs from the one the scorer trained with')
    model.scorer.load_state_dict({k[len('scorer.'):]: v for k, v in ck['model'].items() if k.startswith('scorer.')}, strict=True)
    base = AutoModelForCausalLM.from_pretrained(mark['model'], revision=mark['revision'], torch_dtype=torch.float32, cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    t = TransferLM(model.reader, model.scorer, embedding(base.get_input_embeddings().weight)); t.evaluation_precision = cfg['precision']
    del base
    return t.to(device), ck


def checked_generate(model, input_ids, *, max_new_tokens, context_limit, device, attention_mask=None):
    """evaluate.greedy_generate's contract (exactly max_new_tokens greedy tokens of the full-prefix forward) through
    qwen_retrofit_eval.greedy's checked drafts."""
    from .qwen_retrofit_eval import greedy
    ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
    ids = ids[None] if ids.ndim == 1 else ids
    if ids.shape[1] + max_new_tokens > context_limit: raise ValueError('Prompt plus requested generation exceeds context_limit; truncation is forbidden')
    tokens, stats = greedy(model, ids, max_new_tokens=max_new_tokens)
    return dict(sequences=torch.cat([ids, ids.new_tensor([tokens])], 1), strategy='full_prefix_recompute', **stats)


def score_cell(model, ev, out, identity, device='cuda'):
    """One 400M evaluation cell (an entry of a post-training plan's 'evaluations': held-out loss or a task) with
    evaluate.py's heldout_nll or evaluate_prepared, journaled per batch or row; a journal whose identity differs
    (another GPU type after a requeue) is moved aside and the cell starts over. Writes `out` and returns the result."""
    import math
    from . import evaluate as E
    from .data import TokenCorpus
    from .eval_journal import EvaluationJournal
    from .suite import evaluation_options
    from .train import source_identity
    spec, loss = ev['spec'], ev['spec']['kind'] == 'loss'
    data = (TokenCorpus if loss else ExampleCorpus)(spec['corpus'] if loss else spec['data'], verify=True)
    if data.identity != ev['identity'] or spec['kind'] not in ('loss', 'task'): raise ValueError('Evaluation cell data differs from the plan')
    protocol = (dict(batch_rows=spec['batch_rows'], context=spec['context']) if loss else
                dict(metric=spec['metric'], max_new_tokens=spec.get('max_new_tokens'), context_limit=spec['context_limit'],
                     generation_length=spec['generation_length'], skip_special_tokens=spec.get('skip_special_tokens'), generation_strategy='checked_drafts'))
    total = math.ceil(len(data.tokens)/(spec['batch_rows']*spec['context'])) if loss else data.manifest['examples']
    full = dict(identity, data_identity=data.identity, protocol=protocol, evaluator_identity=source_identity()['commit'],
                runtime=E.evaluation_runtime(device, model.evaluation_precision))
    path = Path(str(out) + '.journal.jsonl')
    with ExitStack() as stack:
        try: journal = stack.enter_context(EvaluationJournal(path, full, total))
        except ValueError:                                  # another runtime or identity: start the cell over
            for f in path.parent.glob(path.name + '*'): f.rename(f.with_name(f.name + '.restarted'))
            journal = stack.enter_context(EvaluationJournal(path, full, total))
        if loss:
            result = E.heldout_nll(model, data, batch_rows=spec['batch_rows'], context=spec['context'], device=device, journal=journal)
        else:
            with mock.patch.object(E, 'greedy_generate', checked_generate):
                result = E.evaluate_prepared(model, spec['data'], metric=spec['metric'], max_new_tokens=spec.get('max_new_tokens'),
                    context_limit=spec['context_limit'], device=device, skip_special_tokens=spec.get('skip_special_tokens'),
                    generation_length=spec['generation_length'], expected_data_identity=ev['identity'],
                    generation_strategy='full_prefix_recompute', journal=journal)
            result.update(generation_implementation='checked_drafts', evaluation_options=evaluation_options(spec))
        result['transfer'] = full
        atomic_json(out, result); journal.finalize()
    return result

def score_qwen(model, reader_model, reader_revision, test, label, out, extra):
    """One prepared Qwen RULER test set with the full-attention baselines' decoding: greedy, at most the task's
    max_new_tokens, a stop at the reader's end-of-text tokens, special tokens skipped, official string match."""
    from transformers import AutoTokenizer, GenerationConfig
    from .qwen_retrofit_eval import evaluate_set
    source = dict(revision=reader_revision, cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    stop = GenerationConfig.from_pretrained(reader_model, **source).eos_token_id
    if stop is None: raise ValueError('The reader names no end-of-text token')
    return evaluate_set(model, AutoTokenizer.from_pretrained(reader_model, **source), test['path'], Path(out)/label, metric=test['metric'],
                        max_new_tokens=test['max_new_tokens'], stop_tokens=[stop] if isinstance(stop, int) else list(stop),
                        expected_identity=test['identity'], device=next(model.parameters()).device.type,
                        extra=dict(extra, label=label, source_context_limit=test['source_context_limit']))


def hf_greedy(model, prompt, *, max_new_tokens, stop_tokens):
    """transformers' greedy generation, stopping after the first stop token, in greedy()'s return format."""
    stop = list(stop_tokens)
    out = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                         eos_token_id=stop, pad_token_id=stop[0])
    tokens = out[0, prompt.shape[1]:].tolist()
    return tokens, dict(generated_tokens=len(tokens), native_prefill_calls=0, native_verification_calls=0, draft_mismatches=0)


def baseline_qwen(reader_model, reader_revision, test, label, out):
    """The full-attention reader on one prepared Qwen RULER set, as the Qwen3-1.7B-Base baseline was run: bfloat16
    weights, greedy, the task's max_new_tokens, a stop at the reader's end-of-text tokens, official string match."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from .qwen_retrofit_eval import evaluate_set
    source = dict(revision=reader_revision, cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    model = AutoModelForCausalLM.from_pretrained(reader_model, torch_dtype=torch.bfloat16, **source).cuda().eval()
    stop = GenerationConfig.from_pretrained(reader_model, **source).eos_token_id
    return evaluate_set(model, AutoTokenizer.from_pretrained(reader_model, **source), test['path'], Path(out)/label, metric=test['metric'],
                        max_new_tokens=test['max_new_tokens'], stop_tokens=[stop] if isinstance(stop, int) else list(stop),
                        expected_identity=test['identity'], device='cuda', generate=hf_greedy,
                        extra=dict(label=label, reader_model=reader_model, reader_revision=reader_revision, mode='full_attention_baseline',
                                   precision='bfloat16', source_context_limit=test['source_context_limit']))


def main(argv=None):
    """One task of a transfer evaluation.
      cell-400m --ssa P --ssa-sha S --transformer P --transformer-sha S --embeddings source|reader --plan <manifest> --index i --output-dir D
      set-qwen --scorer P --scorer-sha S --scorer-step N --reader-model M --reader-revision R --tests <tests.json> --index i --output-dir D
      baseline-qwen --reader-model M --reader-revision R --tests <tests.json> --index i --output-dir D"""
    from .launch import configure_kernel_cache
    p = argparse.ArgumentParser(description=main.__doc__); sub = p.add_subparsers(dest='command', required=True)
    a400 = sub.add_parser('cell-400m'); aq = sub.add_parser('set-qwen'); ab = sub.add_parser('baseline-qwen')
    for name in ('--reader-model', '--reader-revision', '--tests', '--output-dir'): ab.add_argument(name, required=True)
    for name in ('--ssa', '--ssa-sha', '--transformer', '--transformer-sha', '--plan', '--output-dir'): a400.add_argument(name, required=True)
    a400.add_argument('--embeddings', choices=['source', 'reader'], required=True)
    for name in ('--scorer', '--scorer-sha', '--reader-model', '--reader-revision', '--tests', '--output-dir'): aq.add_argument(name, required=True)
    aq.add_argument('--scorer-step', type=int, required=True)
    for a in (a400, aq, ab): a.add_argument('--index', type=int, required=True)
    a = p.parse_args(argv); configure_kernel_cache(); out = Path(a.output_dir)
    if a.command == 'cell-400m':
        if (file_hash(a.ssa), file_hash(a.transformer)) != (a.ssa_sha, a.transformer_sha): raise ValueError('A checkpoint differs from its pinned hash')
        ev = json.loads(Path(a.plan).read_text())['runs'][0]['evaluations'][a.index]; dest = out/f'{a.index:03d}.json'
        if dest.exists(): print('already scored:', dest); return
        model, info = load_400m(a.ssa, a.transformer, a.embeddings, ev['spec'].get('context_limit', ev['spec'].get('context')), 'cuda')
        result = score_cell(model, ev, dest, dict(info, ssa_sha256=a.ssa_sha, transformer_sha256=a.transformer_sha))
        print(json.dumps(dict(index=a.index, kind=ev['spec']['kind'], metric=result.get('metric'), score=result.get('score', result.get('nll')))), flush=True)
    else:
        tests = json.loads(Path(a.tests).read_text())['tests']; labels = sorted(tests)
        if len(labels) != 26 or not 0 <= a.index < 26: raise ValueError('Expected the 26 prepared RULER test sets and an index among them')
        label = labels[a.index]
        if (out/f'{label}.json').exists(): print('already scored:', label); return
        if a.command == 'baseline-qwen':
            result = baseline_qwen(a.reader_model, a.reader_revision, tests[label], label, out)
            print(json.dumps({k: result[k] for k in ('label', 'score_percent', 'examples')}), flush=True); return
        if file_hash(a.scorer) != a.scorer_sha: raise ValueError('Scorer checkpoint differs from its pinned hash')
        model, ck = load_qwen(a.scorer, a.reader_model, a.reader_revision, 'cuda')
        if ck['step'] != a.scorer_step: raise ValueError('Scorer checkpoint is not at the expected update')
        result = score_qwen(model, a.reader_model, a.reader_revision, tests[label], label, out,
                            dict(scorer=a.scorer, scorer_sha256=a.scorer_sha, scorer_step=a.scorer_step, reader_model=a.reader_model,
                                 reader_revision=a.reader_revision, embeddings='source', precision=model.evaluation_precision))
        print(json.dumps({k: result[k] for k in ('label', 'score_percent', 'examples', 'draft_mismatches')}), flush=True)


if __name__ == '__main__':
    main()
