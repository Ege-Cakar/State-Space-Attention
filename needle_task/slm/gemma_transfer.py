"""Scorer transfer across tokenizers: a Qwen-trained scorer chooses what Gemma 4 E2B keeps. Runs in the Gemma
environment (configs/400m/inputs/gemma-requirements.txt, transformers 5.24.1).

Design: the scorer sweeps its own 16-token chunks of the Qwen tokenization, with its own Qwen3-1.7B-Base embeddings
and trained layout. Memory holds the Gemma tokens that cover the text of the kept scorer
chunks (the fewest Gemma tokens whose text spans the chunk, so about R tokens instead of exactly R). A Gemma token's
local window and current chunk also go through the scorer's chunks. Only Gemma's global (full-attention) layers read
this bounded set; its local layers keep their native sliding window. <bos> is prepended and always readable. During
generation the scorer keeps deciding: after each Gemma token the generated text is re-tokenized with Qwen's
tokenizer, and a scorer token is committed once it is no longer the last one.

Implementation: Gemma's own forward with one attention mask per layer type. The global layers get the mask of the
readable set (full attention restricted to it, which is SSA's read with original positions); the local layers get
transformers' own sliding-window mask. The key/value cache is kept in full; the bound is on what is read.
"""
import torch

from ..ssa import SSAConfig
from ..ssa_parallel import TokenScorer, sweep_decisions


def regions(spans, n, C):
    """Character start of every scorer chunk region for n committed scorer tokens with character spans: Tc = n // C
    complete chunks plus the current one (partial, or empty at the end). Region k is [starts[k], starts[k+1]); the
    last region runs to the end of the text. The first region starts at character 0."""
    starts = [spans[k*C][0] for k in range(-(-n//C))]
    if n % C == 0: starts.append(spans[n - 1][1] if n else 0)
    starts[0] = 0
    return torch.tensor(starts)


def readable(starts, residents, window, a, e, queries):
    """Bool [len(queries), len(a)]: which reader tokens each query reader token reads in a global layer. a, e: start
    and end characters of every reader token (token 0 is <bos>, always readable); residents [regions, M]: chunk ids
    in memory at each region (-1 empty). A query in region j reads the tokens covering its memory chunks and the
    window chunks j-w..j-1, and the tokens of region j up to itself."""
    a, e, q = torch.as_tensor(a), torch.as_tensor(e), torch.as_tensor(queries)
    lo = torch.searchsorted(starts, a, right=True) - 1                     # region of each token's first character
    hi = torch.searchsorted(starts, torch.maximum(a, e - 1), right=True) - 1   # and of its last
    R = len(starts); k = torch.arange(R)
    cm = torch.zeros(R, R, dtype=torch.int).scatter_add_(1, residents.clamp(min=0), (residents >= 0).int()) > 0   # cm[j, k]: chunk k
    cm |= (k[None] >= k[:, None] - window) & (k[None] < k[:, None])                                          # readable from region j
    j = lo[q]
    allowed = torch.zeros(len(q), len(a), dtype=torch.bool)
    for d in range(int((hi - lo).max()) + 1):                              # a token covers one or a few regions
        c = (lo + d).clamp(max=R - 1)
        allowed |= cm[j][:, c] & ((lo + d) <= hi)[None]
    allowed |= lo[None] == j[:, None]
    allowed &= torch.arange(len(a))[None] <= q[:, None]
    allowed[:, 0] = True
    return allowed


class Scorer:
    """The transferred scorer: a Qwen retrofit checkpoint's scorer with its trained layout, reading its own base
    model's embeddings. decide(ids) -> residents [regions, M] for committed scorer tokens."""

    def __init__(self, checkpoint, embeddings, device):
        cfg = checkpoint['config']; self.cfg = SSAConfig(**cfg['model']['reader'])
        self.scorer = TokenScorer(self.cfg, **cfg['model']['scorer']).to(device).eval().requires_grad_(False)
        self.scorer.load_state_dict({k[len('scorer.'):]: v for k, v in checkpoint['model'].items() if k.startswith('scorer.')}, strict=True)
        self.tok = torch.nn.Embedding.from_pretrained(embeddings.float(), freeze=True).to(device)
        self.precision, self.device = cfg['precision'], device

    @torch.no_grad()
    def decide(self, ids):
        C = self.cfg.chunk_size; n = len(ids); R = n // C + 1
        padded = torch.tensor(list(ids) + [self.cfg.pad_id]*(R*C - n), device=self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.precision == 'bfloat16' and self.device != 'cpu'):
            feats = self.tok(padded).view(1, R, C, -1)
            mem = sweep_decisions(self.scorer, feats, R, self.cfg)
        return mem.residents[0].cpu()


class Reader:
    """Gemma's text model, final norm and soft-capped tied head, driven one call at a time with a cache."""

    def __init__(self, text_model, lm_head):
        self.model, self.head, self.config = text_model, lm_head, text_model.config

    @torch.no_grad()
    def __call__(self, ids, positions, full_mask, cache, keep=None):
        """Logits [1, keep or q, V] of the last `keep` (default all) of token ids [1, q] at positions [1, q]; full_mask:
        bool [q, past + q] for the global layers. With keep, transformers runs the key-value-shared layers on those
        positions only, as its own generation does."""
        from transformers.masking_utils import create_sliding_window_causal_mask
        kw = dict(config=self.config, inputs_embeds=self.model.embed_tokens(ids), attention_mask=None, cache=cache, position_ids=positions)
        masks = dict(full_attention=full_mask[None, None].to(ids.device), sliding_attention=create_sliding_window_causal_mask(**kw))
        h = self.model(input_ids=ids, attention_mask=masks, position_ids=positions, cache=cache, use_cache=True, logits_to_keep=keep or 0).last_hidden_state
        logits = self.head(h[:, -keep:] if keep else h).float()
        cap = self.config.final_logit_softcapping
        return torch.tanh(logits / cap) * cap if cap else logits


def encode(tokenizer, text, bos=None):
    out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = list(out['input_ids']), [tuple(s) for s in out['offset_mapping']]
    return ([bos] + ids, [(0, 0)] + spans) if bos is not None else (ids, spans)


@torch.no_grad()
def generate(reader, gemma_tok, prompt, max_new_tokens, stop_tokens, scorer=None, qwen_tok=None, expected_qwen=None):
    """Greedy continuation of `prompt` by Gemma with <bos> prepended: with a scorer, its global layers read the
    readable set above; without one, plain full attention. Stops after the first stop token or max_new_tokens.
    Returns (generated token ids, statistics)."""
    from transformers import DynamicCache
    device = reader.head.weight.device
    ids, spans = encode(gemma_tok, prompt, bos=gemma_tok.bos_token_id)
    stats = dict(prompt_tokens=len(ids), retokenization_conflicts=0, decisions_during_generation=0)
    if scorer is not None:
        committed, sspans = encode(qwen_tok, prompt)
        if expected_qwen is not None and committed != list(expected_qwen): raise ValueError('Qwen tokens differ from the prepared test set')
        prompt_qwen, C = len(committed), scorer.cfg.chunk_size; residents = scorer.decide(committed)
    cache, out, n = DynamicCache(config=reader.config), [], 0
    while True:
        a, e = [s[0] for s in spans], [s[1] for s in spans]; q = list(range(n, len(ids)))
        if scorer is None:
            mask = torch.ones(len(q), len(ids), dtype=torch.bool).tril(n)
        else:
            mask = readable(regions(sspans, len(committed), C), residents, scorer.cfg.window_chunks, a, e, q)
            if n == 0: stats['readable_at_prompt_end'] = int(mask[-1].sum())
        logits = reader(torch.tensor([ids[n:]], device=device), torch.tensor([q], device=device), mask, cache, keep=1)
        token = int(logits[0, -1].argmax()); out.append(token); n = len(ids)
        if token in stop_tokens or len(out) == max_new_tokens: break
        text = gemma_tok.decode(out, skip_special_tokens=True); before = len(prompt) + len(gemma_tok.decode(out[:-1], skip_special_tokens=True))
        ids.append(token); spans.append((before, max(before, len(prompt) + len(text))))
        if scorer is not None:                                     # commit every re-tokenized Qwen token but the last
            gen, gspans = encode(qwen_tok, text)
            candidate, cspans = committed[:prompt_qwen] + gen[:-1], sspans[:prompt_qwen] + [(s + len(prompt), t + len(prompt)) for s, t in gspans[:-1]]
            if candidate[:len(committed)] != committed: stats['retokenization_conflicts'] += 1
            elif len(candidate) // C > len(committed) // C:
                committed, sspans = candidate, cspans; new = scorer.decide(committed)
                if not torch.equal(new[:len(residents)], residents): raise RuntimeError('Earlier decisions changed')
                stats['decisions_during_generation'] += len(new) - len(residents); residents = new
            else: committed, sspans = candidate, cspans
    stats['generated_tokens'] = len(out)
    return out, stats


def load_reader(model, revision, device):
    """Gemma 4's text model and head from the full checkpoint, bfloat16 weights. transformers' default attention is
    kept (its audio tower has no scaled-dot-product version); the text model must have resolved to it."""
    import os
    from transformers import AutoModelForCausalLM
    full = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16, cache_dir=os.environ.get('QWEN_CACHE_DIR')).to(device).eval()
    text = full.model.language_model if hasattr(full.model, 'language_model') else full.model
    if text.config._attn_implementation != 'sdpa': raise ValueError(f'Gemma text attention is {text.config._attn_implementation}, expected sdpa')
    return Reader(text, full.lm_head), full


def prompt_text(qwen_tok, tokens):
    """The text of prepared Qwen prompt tokens, checked to re-encode to exactly those tokens (Qwen's byte-level
    tokenizer decodes losslessly), so Gemma and the scorer read the text the Qwen runs read."""
    text = qwen_tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if encode(qwen_tok, text)[0] != list(tokens): raise ValueError('Prepared Qwen tokens do not round-trip through their text')
    return text


def score_set(test, out, reader, gemma_tok, stop_tokens, qwen_tok, scorer=None, extra=None):
    """One prepared Qwen RULER test set read by Gemma, on the text of the prepared Qwen prompt tokens. Rows are
    journaled in `out`.jsonl; the result goes to `out`.json and is returned."""
    import json
    from pathlib import Path
    from .data import ExampleCorpus, atomic_json
    from .evaluate import _records, score_predictions
    from .qwen_retrofit_eval import journal_rows
    corpus = ExampleCorpus(test['path'], verify=True)
    if corpus.identity != test['identity'] or corpus.manifest['provenance'].get('ruler_metric') != test['metric']: raise ValueError('Test set differs from the prepared one')
    records, journal, final = _records(corpus), Path(str(out) + '.jsonl'), Path(str(out) + '.json')
    journal.parent.mkdir(parents=True, exist_ok=True); done = journal_rows(journal)
    with journal.open('a') as log:
        for number in range(len(done), len(records)):
            row = records[number]; b = int(corpus.offsets[number])
            expected = corpus.tokens[b:b + row['prompt_length']].astype('int64').tolist(); prompt = prompt_text(qwen_tok, expected)
            tokens, stats = generate(reader, gemma_tok, prompt, test['max_new_tokens'], stop_tokens, scorer, qwen_tok if scorer else None, expected)
            done.append(dict(index=number, prediction=gemma_tok.decode(tokens, skip_special_tokens=True), reference=row['outputs'], **stats))
            log.write(json.dumps(done[-1]) + '\n'); log.flush()
    n = len(done)
    result = dict(extra or {}, data=test['path'], data_identity=corpus.identity, metric=test['metric'], max_new_tokens=test['max_new_tokens'],
                  stop_tokens=sorted(stop_tokens), examples=n, source_context_limit=test['source_context_limit'],
                  score_percent=score_predictions(test['metric'], [r['prediction'] for r in done], [r['reference'] for r in done]),
                  mean_prompt_tokens=sum(r['prompt_tokens'] for r in done)/n,
                  **{k: sum(r[k] for r in done) for k in ('generated_tokens', 'retokenization_conflicts', 'decisions_during_generation')})
    if scorer is not None: result['mean_readable_at_prompt_end'] = sum(r['readable_at_prompt_end'] for r in done)/n
    atomic_json(final, result)
    return result


def main(argv=None):
    """One Gemma 4 RULER task: gemma_transfer --mode baseline|transfer --gemma M --gemma-revision R --tests <tests.json>
    --index <0-25> --output-dir D [--scorer P --scorer-sha S --scorer-step N]."""
    import argparse, json, os
    from pathlib import Path
    from transformers import AutoTokenizer, GenerationConfig
    from .data import file_hash
    from .launch import configure_kernel_cache
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument('--mode', choices=['baseline', 'transfer'], required=True)
    for name in ('--gemma', '--gemma-revision', '--tests', '--output-dir'): p.add_argument(name, required=True)
    p.add_argument('--index', type=int, required=True); p.add_argument('--scorer'); p.add_argument('--scorer-sha'); p.add_argument('--scorer-step', type=int)
    a = p.parse_args(argv); configure_kernel_cache(); cache = os.environ.get('QWEN_CACHE_DIR')
    tests = json.loads(Path(a.tests).read_text())['tests']; labels = sorted(tests)
    if len(labels) != 26 or not 0 <= a.index < 26: raise ValueError('Expected the 26 prepared RULER test sets and an index among them')
    label = labels[a.index]; out = Path(a.output_dir)/label
    if Path(str(out) + '.json').exists(): print('already done:', label); return
    from .data import ExampleCorpus
    reader, full = load_reader(a.gemma, a.gemma_revision, 'cuda')
    gemma_tok = AutoTokenizer.from_pretrained(a.gemma, revision=a.gemma_revision, cache_dir=cache)
    qwen_identity = ExampleCorpus(tests[labels[0]]['path']).manifest['provenance']['tokenizer']        # the prepared sets' tokenizer
    qwen_tok = AutoTokenizer.from_pretrained(qwen_identity['name'], revision=qwen_identity['revision'], cache_dir=cache)
    del full
    stop = GenerationConfig.from_pretrained(a.gemma, revision=a.gemma_revision, cache_dir=cache).eos_token_id
    extra = dict(mode=a.mode, label=label, gemma=a.gemma, gemma_revision=a.gemma_revision, reader_precision='bfloat16')
    scorer = None
    if a.mode == 'transfer':
        from transformers import AutoModelForCausalLM
        from .qwen_retrofit import KEY
        if file_hash(a.scorer) != a.scorer_sha: raise ValueError('Scorer checkpoint differs from its pinned hash')
        ck = torch.load(a.scorer, map_location='cpu', weights_only=False); mark = ck['config']['protocol'][KEY]
        if ck['step'] != a.scorer_step: raise ValueError('Scorer checkpoint is not at the expected update')
        base = AutoModelForCausalLM.from_pretrained(mark['model'], revision=mark['revision'], dtype=torch.float32, cache_dir=cache)
        scorer = Scorer(ck, base.get_input_embeddings().weight.detach(), 'cuda'); del base
        if (mark['model'], mark['revision']) != (qwen_identity['name'], qwen_identity['revision']): raise ValueError('The scorer and the test sets use different Qwen tokenizers')
        extra.update(scorer=a.scorer, scorer_sha256=a.scorer_sha, scorer_step=a.scorer_step, layout=[scorer.cfg.mem_chunks, scorer.cfg.window_chunks, scorer.cfg.chunk_size])
    result = score_set(tests[label], out, reader, gemma_tok, [stop] if isinstance(stop, int) else list(stop), qwen_tok, scorer, extra)
    print(json.dumps({k: result.get(k) for k in ('label', 'mode', 'score_percent', 'examples', 'mean_readable_at_prompt_end', 'retokenization_conflicts')}), flush=True)


if __name__ == '__main__':
    main()
