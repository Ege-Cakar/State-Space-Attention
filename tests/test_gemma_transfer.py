"""Cross-tokenizer scorer transfer. Mask tests need only torch; the Gemma tests need transformers with Gemma 4 (the
Gemma environment, configs/400m/inputs/gemma-requirements.txt) and skip without it: Gemma's forward with a causal
global mask and transformers' own local mask is its plain forward, cached decoding equals recomputation,
full-attention generation equals transformers' greedy generation, and with a memory that never fills the transferred
scorer changes nothing."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm import gemma_transfer as gt


def expected_same_tokenization(residents, w, C, n, t):
    """SSA's read for reader token t (token 0 = <bos>, token i >= 1 = scorer token i - 1) when both tokenize alike."""
    j = (t - 1)//C
    chunks = {int(k) for k in residents[j] if k >= 0} | set(range(max(0, j - w), j))
    return {0} | {i for i in range(1, n + 1) if (i - 1)//C in chunks or ((i - 1)//C == j and i <= t)}


@pytest.mark.parametrize('n', [7, 8, 23])
def test_same_tokenization_is_the_ssa_read(n):
    C, w, M = 2, 1, 3
    spans = [(3*i, 3*i + 3) for i in range(n)]
    starts = gt.regions(spans, n, C); R = len(starts)
    g = torch.Generator().manual_seed(n)
    residents = torch.stack([torch.where(torch.rand(M, generator=g) < .8, torch.randint(0, max(1, j - w), (M,), generator=g), -1) if j > w else torch.full((M,), -1) for j in range(R)])
    a, e = [0] + [s for s, _ in spans], [0] + [t for _, t in spans]
    mask = gt.readable(starts, residents, w, a, e, range(n + 1))
    for t in range(1, n + 1):
        assert set(mask[t].nonzero().flatten().tolist()) == expected_same_tokenization(residents, w, C, n, t)
    assert mask[0].tolist() == [True] + [False]*n


def test_regions_cover_complete_partial_and_empty_current_chunks():
    spans = [(0, 2), (2, 5), (5, 6), (6, 9)]
    assert gt.regions(spans, 0, 2).tolist() == [0]
    assert gt.regions(spans, 3, 2).tolist() == [0, 5]                       # chunk 0 complete, chunk 1 partial
    assert gt.regions(spans, 4, 2).tolist() == [0, 5, 9]                    # both complete, the current one empty


def test_a_reader_token_is_read_when_any_chunk_it_covers_is_read():
    C, w = 2, 1
    spans = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12)]           # scorer chunks [0,4) [4,8) [8,...)
    starts = gt.regions(spans, 6, C)                                         # [0, 4, 8, 12]
    residents = torch.tensor([[-1], [-1], [-1], [0]])                        # region 3 holds chunk 0 in memory
    a, e = [0, 0, 3, 5, 7, 9, 12], [0, 3, 5, 7, 9, 12, 13]                   # reader tokens straddle chunk boundaries
    row = gt.readable(starts, residents, w, a, e, [6])[0].tolist()
    assert row == [True, True, True, False, True, True, True]               # memory chunk 0 -> tokens 1, 2 (2 covers [3,5)), window chunk 2 -> 4, 5; itself
    assert gt.readable(starts, residents, 0, a, e, [6])[0].tolist() == [True, True, True, False, False, False, True]


def test_finer_reader_tokens_give_about_r_tokens():
    C, w, M, n = 4, 1, 2, 40
    spans = [(4*i, 4*i + 4) for i in range(n)]; starts = gt.regions(spans, n, C)
    residents = torch.tensor([[-1, -1]]*3 + [[0, 1]]*(len(starts) - 3))
    a = [0] + list(range(0, 160, 2)); e = [0] + list(range(2, 162, 2))      # two reader tokens per scorer token
    row = gt.readable(starts, residents, w, a, e, [len(a) - 1])[0]
    assert int(row.sum()) == 1 + 2*C*(M + w) + 2*C        # <bos>, 8 reader tokens per memory or window chunk, and the current chunk's 8


def tiny_gemma(seed=0):
    pytest.importorskip('transformers.models.gemma4')
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=1,
                           head_dim=8, global_head_dim=16, sliding_window=6, layer_types=['sliding_attention']*2 + ['full_attention'] + ['sliding_attention']*2 + ['full_attention'],
                           num_kv_shared_layers=2, hidden_size_per_layer_input=4, vocab_size_per_layer_input=64, max_position_embeddings=256,
                           final_logit_softcapping=30., pad_token_id=0, bos_token_id=2, eos_token_id=1, tie_word_embeddings=True)
    cfg._attn_implementation = 'sdpa'
    model = Gemma4ForCausalLM(cfg).eval()
    for p in model.parameters(): torch.nn.init.normal_(p, 0., .3)
    return model


def test_causal_masks_give_gemmas_own_forward_and_cached_decoding_equals_recomputation():
    from transformers import DynamicCache
    model = tiny_gemma(); reader = gt.Reader(model.model, model.lm_head)
    ids = torch.randint(3, 64, (1, 21))
    with torch.no_grad():
        native = model(ids).logits.float()
        full = reader(ids, torch.arange(21)[None], torch.ones(21, 21, dtype=torch.bool).tril(), DynamicCache(config=model.config))
        torch.testing.assert_close(full, native, rtol=1e-5, atol=1e-5)
        for keep in (1, 5):                                                 # the last positions only, as in generation
            last = reader(ids, torch.arange(21)[None], torch.ones(21, 21, dtype=torch.bool).tril(), DynamicCache(config=model.config), keep=keep)
            torch.testing.assert_close(last, native[:, -keep:], rtol=1e-5, atol=1e-5)
        cache = DynamicCache(config=model.config); reader(ids[:, :15], torch.arange(15)[None], torch.ones(15, 15, dtype=torch.bool).tril(), cache)
        for t in range(15, 21):
            step = reader(ids[:, t:t + 1], torch.tensor([[t]]), torch.ones(1, t + 1, dtype=torch.bool), cache)
            torch.testing.assert_close(step[0, -1], native[0, t], rtol=1e-5, atol=1e-5)


class Characters:
    """One token per character (ids 3..), offsets included; <bos> = 2, <eos> = 1."""
    bos_token_id = 2

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return dict(input_ids=[3 + ord(c) % 61 for c in text], offset_mapping=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(97 + (i - 3) % 26) for i in ids if i > 2)


class Pairs(Characters):
    """One token per two characters."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return dict(input_ids=[3 + sum(map(ord, text[i:i + 2])) % 61 for i in range(0, len(text), 2)],
                    offset_mapping=[(i, min(i + 2, len(text))) for i in range(0, len(text), 2)])


def test_full_attention_generation_equals_transformers_greedy():
    model = tiny_gemma(1); reader = gt.Reader(model.model, model.lm_head); tok = Characters()
    prompt = 'the quick brown fox jumps'
    ids = torch.tensor([[2] + tok(prompt)['input_ids']])
    native = model.generate(ids, max_new_tokens=9, do_sample=False, eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
    assert gt.generate(reader, tok, prompt, 9, stop_tokens=[])[0] == native


@pytest.mark.parametrize('M,w', [(64, 1), (2, 1)])
def test_scorer_with_a_memory_that_never_fills_changes_nothing(M, w):
    from needle_task.ssa import SSAConfig
    from needle_task.ssa_parallel import TokenScorer
    model = tiny_gemma(2); reader = gt.Reader(model.model, model.lm_head)
    cfg = SSAConfig(vocab_size=64, max_seq_len=256, n_layers=1, d_model=16, n_heads=2, d_ff=16, dropout=0., chunk_size=2, mem_chunks=M, window_chunks=w, seg_bias=False)
    torch.manual_seed(0); scorer = TokenScorer(cfg, dim=8, layers=1, age_gain=0., pos_feats=False)
    ck = dict(config=dict(model=dict(reader=vars(cfg) | {}, scorer=dict(dim=8, layers=1, age_gain=0., pos_feats=False)), precision='float32'),
              model={'scorer.' + k: v for k, v in scorer.state_dict().items()})
    s = gt.Scorer(ck, torch.randn(64, 16), 'cpu')
    prompt = 'pack my box with five dozen liquor jugs'
    plain, _ = gt.generate(reader, Pairs(), prompt, 12, stop_tokens=[])
    out, stats = gt.generate(reader, Pairs(), prompt, 12, stop_tokens=[], scorer=s, qwen_tok=Characters())
    if M == 64: assert out == plain and stats['readable_at_prompt_end'] == stats['prompt_tokens']
    else: assert stats['readable_at_prompt_end'] < stats['prompt_tokens'] and len(out) == 12
    assert stats['retokenization_conflicts'] == 0 and stats['decisions_during_generation'] >= 4


class Bytes:
    """A lossless tokenizer: one token per character code."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        return dict(input_ids=[ord(c) for c in text], offset_mapping=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return ''.join(map(chr, ids))


def test_prompt_text_round_trips_or_refuses():
    tokens = [ord(c) for c in 'needle in a haystack']
    assert gt.prompt_text(Bytes(), tokens) == 'needle in a haystack'
    lossy = type('Lower', (Bytes,), dict(decode=lambda self, ids, **kw: ''.join(map(chr, ids)).lower()))()
    with pytest.raises(ValueError, match='round-trip'): gt.prompt_text(lossy, [ord(c) for c in 'Needle'])
