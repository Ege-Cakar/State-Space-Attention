"""Evaluate a finished Qwen3 scorer-retrofit checkpoint on Qwen-tokenized RULER test sets, with the decoding of the
Qwen3-1.7B-Base full-attention evaluation (qwen_full_context_eval.py): greedy, at most the task's max_new_tokens, a
stop at end-of-text, special tokens skipped, official string match. A row is read whole at any length: nothing is
truncated, and the reader's rotary positions are absolute token indices.

Generation is the model's native greedy output: a token is accepted only if the ordinary forward over its prefix
gives it. To avoid one full forward per token, tokens are drafted from a key/value cache up to the next chunk
boundary and the draft is checked by one native forward of the same padded shape, which is
cached_decode.verified_cached_greedy_generate for the Qwen adapter, with the stop token.
"""
import json
from pathlib import Path

import torch

from . import qwen_retrofit as qr
from .cached_decode import CachedDecoder
from .data import ExampleCorpus, atomic_json
from .evaluate import _records, score_predictions
from .qwen_ssa import QwenSSALM

COUNTERS = ('generated_tokens', 'native_prefill_calls', 'native_verification_calls', 'draft_mismatches')


class QwenCachedDecoder(CachedDecoder):
    """CachedDecoder's prefill and step over the Qwen adapter, which exposes Qwen's modules under the names that
    code drives. Its tokens are drafts; `greedy` accepts only what the native forward confirms."""

    def __init__(self, model):
        c = model.reader.cfg
        if (type(model) is not QwenSSALM or c.position_mode != 'original' or c.evict_mode != 'learned' or c.evict_delay
                or c.score_ema or c.seg_bias or c.mem_chunks < 1 or model.scorer.mode != 'rescore'):
            raise ValueError('Expected a Qwen retrofit model with a plain learned re-scoring memory')
        self.backend, self.model, self.reader, self.cfg, self.ssa, self.kv, self.ids = 'sdpa', model, model.reader, c, True, [], None


@torch.no_grad()
def greedy(model, prompt, *, max_new_tokens, stop_tokens=()):
    """Native greedy continuation of one unpadded prompt [1, L]: at most max_new_tokens tokens, ending with the
    first stop token (kept). Returns (tokens, counters)."""
    if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.shape[1] or type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('Expected one nonempty prompt and a positive max_new_tokens')
    ids, c, start = prompt, model.reader.cfg.chunk_size, prompt.shape[1]
    stops = torch.tensor(sorted(stop_tokens), dtype=torch.long, device=prompt.device)
    decoder = getattr(model, 'cached_decoder', QwenCachedDecoder)      # a transfer model brings its own
    cache = decoder(model); logits = cache.prefill(ids)
    stats = dict(native_prefill_calls=1, native_verification_calls=0, draft_mismatches=0); finished = False
    while not finished:
        length = ids.shape[1]
        count = min(max_new_tokens - (length - start), (-length) % c + 1)   # the check's input stays inside this padded length
        draft = []
        for j in range(count):
            draft.append(logits.argmax(-1, keepdim=True))
            if j + 1 < count: logits = cache.step(draft[-1])
        draft = torch.cat(draft, 1)
        verifier = decoder(model)
        native = verifier.prefill(torch.cat([ids, draft[:, :-1]], 1), return_all_logits=True)[:, length - 1:].argmax(-1)
        stats['native_prefill_calls'] += 1; stats['native_verification_calls'] += 1
        wrong = (native != draft)[0].nonzero().flatten()
        accepted = draft if not wrong.numel() else torch.cat([draft[:, :wrong[0]], native[:, wrong[0]:wrong[0] + 1]], 1)
        stats['draft_mismatches'] += int(wrong.numel() > 0)
        stop = torch.isin(accepted[0], stops).nonzero().flatten()
        if stop.numel(): accepted = accepted[:, :stop[0] + 1]
        ids = torch.cat([ids, accepted], 1)
        finished = bool(stop.numel()) or ids.shape[1] - start == max_new_tokens
        if not finished:
            if wrong.numel():
                cache = decoder(model); logits = cache.prefill(ids); stats['native_prefill_calls'] += 1
            else:
                cache = verifier; logits = cache.step(accepted[:, -1:])
    tokens = ids[0, start:].tolist()
    return tokens, dict(stats, generated_tokens=len(tokens))


def load(checkpoint, *, device):
    """The model of a scorer-only retrofit checkpoint: Qwen's weights from the Hugging Face cache named by
    QWEN_CACHE_DIR, checked against the checkpoint's reader hash, and the trained scorer; in evaluation mode with
    the run's precision. Returns (model, checkpoint)."""
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['config']; qr.validate_config(cfg)
    if cfg['precision'] not in ('float32', 'bfloat16') or (cfg['precision'] == 'bfloat16' and torch.device(device).type != 'cuda'):
        raise ValueError('bfloat16 evaluation requires CUDA')
    model = qr.make_model(cfg); qr.load_checkpoint(model, ck)
    model.evaluation_precision = cfg['precision']
    return model.to(device).eval(), ck


def journal_rows(path):
    """Rows already written to a journal; a last line cut off by a kill is dropped from the file."""
    if not path.exists(): return []
    lines, rows = path.read_text().splitlines(keepends=True), []
    for line in lines:
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: break
    if len(rows) < len(lines) or (lines and not lines[-1].endswith('\n')):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    if [row['index'] for row in rows] != list(range(len(rows))): raise ValueError('Journal rows are out of order')
    return rows


def evaluate_set(model, tokenizer, data, out, *, metric, max_new_tokens, stop_tokens, expected_identity, device, extra=None, generate=None):
    """Score one prepared RULER test set. Rows are journaled in `out`.jsonl, so an interrupted job continues;
    the result is written to `out`.json and returned. generate: greedy by default (a full-attention baseline passes
    transformers' own generation)."""
    journal, final = Path(str(out) + '.jsonl'), Path(str(out) + '.json')
    corpus = ExampleCorpus(data, verify=True)
    if (corpus.identity != expected_identity or not metric.startswith('ruler_')
            or corpus.manifest['provenance'].get('ruler_metric') != metric):
        raise ValueError('Test set or its official RULER metric differs from the prepared one')
    journal.parent.mkdir(parents=True, exist_ok=True)
    records, done = _records(corpus), journal_rows(journal)
    with journal.open('a') as log:
        for number in range(len(done), len(records)):
            a, cut = int(corpus.offsets[number]), records[number]['prompt_length']
            if type(cut) is not int or not 0 < cut < int(corpus.offsets[number + 1]) - a:
                raise ValueError('Each row needs an in-range prompt_length')
            prompt = torch.tensor(corpus.tokens[a:a + cut].astype('int64'), device=device)[None]
            tokens, stats = (generate or greedy)(model, prompt, max_new_tokens=max_new_tokens, stop_tokens=stop_tokens)
            done.append(dict(index=number, prediction=tokenizer.decode(tokens, skip_special_tokens=True),
                             reference=records[number]['outputs'], qwen_prompt_tokens=cut, **stats))
            log.write(json.dumps(done[-1]) + '\n'); log.flush()
    n = len(done)
    result = dict(extra or {}, data=str(data), data_identity=corpus.identity, metric=metric, max_new_tokens=max_new_tokens,
                  stop_tokens=sorted(stop_tokens), examples=n,
                  score_percent=score_predictions(metric, [r['prediction'] for r in done], [r['reference'] for r in done]),
                  mean_qwen_prompt_tokens=sum(r['qwen_prompt_tokens'] for r in done)/n,
                  longest_row_tokens=max(r['qwen_prompt_tokens'] + r['generated_tokens'] for r in done),
                  **{k: sum(r[k] for r in done) for k in COUNTERS})
    atomic_json(final, result)
    return result


def score(checkpoint, sha256, step, test, label, out, *, device='cuda'):
    """Score a finished or retained retrofit checkpoint (first stage or continuation) on one prepared test set (an
    entry of the 'tests' of a tests.json, qwen_retrofit_data.py) with the baseline's decoding: stop at the model's
    end-of-text token. Writes `out`/<label>.json (rows journaled next to it) and returns the result."""
    import os
    from transformers import AutoTokenizer, GenerationConfig
    from .data import file_hash
    if file_hash(checkpoint) != sha256: raise ValueError('Checkpoint differs from its pinned hash')
    model, ck = load(checkpoint, device=device)
    if ck['step'] != step: raise ValueError('Checkpoint is not at the expected update')
    mark = ck['config']['protocol'][qr.KEY]; source = dict(revision=mark['revision'], cache_dir=os.environ.get('QWEN_CACHE_DIR'))
    stop = GenerationConfig.from_pretrained(mark['model'], **source).eos_token_id          # what the baseline's generate stopped on
    if stop is None: raise ValueError('The model names no end-of-text token')
    return evaluate_set(model, AutoTokenizer.from_pretrained(mark['model'], **source), test['path'], Path(out)/label,
        metric=test['metric'], max_new_tokens=test['max_new_tokens'], stop_tokens=[stop] if isinstance(stop, int) else stop,
        expected_identity=test['identity'], device=device,
        extra=dict(label=label, checkpoint=str(checkpoint), checkpoint_sha256=sha256, step=step, precision=ck['config']['precision'],
                   initialization=ck['config']['protocol']['initialization'], source_context_limit=test['source_context_limit']))


def main(argv=None):
    """One scoring task: python -m needle_task.slm.qwen_retrofit_eval --checkpoint ... --sha256 ... --step ... --tests
    <tests.json> --index <0-25> --output-dir <dir>."""
    import argparse
    from .launch import configure_kernel_cache
    p = argparse.ArgumentParser(description=main.__doc__)
    for name in ('--checkpoint', '--sha256', '--tests', '--output-dir'): p.add_argument(name, required=True)
    p.add_argument('--step', type=int, required=True); p.add_argument('--index', type=int, required=True)
    a = p.parse_args(argv); configure_kernel_cache()
    tests = json.loads(Path(a.tests).read_text())['tests']; labels = sorted(tests)
    if len(labels) != 26 or not 0 <= a.index < 26: raise ValueError('Expected the 26 prepared RULER test sets and an index among them')
    label = labels[a.index]
    if (Path(a.output_dir)/f'{label}.json').exists(): print('already scored:', label); return
    result = score(a.checkpoint, a.sha256, a.step, tests[label], label, a.output_dir)
    print(json.dumps({k: result[k] for k in ('label', 'step', 'score_percent', 'examples', 'longest_row_tokens', 'draft_mismatches')}), flush=True)


if __name__ == '__main__':
    main()
