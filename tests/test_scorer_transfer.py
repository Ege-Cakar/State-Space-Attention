"""Scorer transfer with a shared tokenizer: a scorer that reads the reader's own table is the native SSA; with another
table it decides from that table while the reader reads its own embeddings; generation equals one full-prefix forward
per token; the 400M and Qwen loaders put the right weights in the right places; a 400M cell and a Qwen RULER set are
scored as the native evaluators would score them."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm import evaluate as E, scorer_retrofit as sr, scorer_transfer as st
from needle_task.slm.data import ExampleCorpus
from needle_task.slm.models import LocalLM
from needle_task.slm.qwen_retrofit_eval import greedy
from needle_task.ssa_parallel import forward_parallel, sweep_decisions
from test_slm_models import tiny

V = 32


def ssa(seed=0):
    torch.manual_seed(seed)
    model = LocalLM(tiny('ssa')).eval()
    for p in model.parameters(): torch.nn.init.normal_(p, 0., .5)                 # sharp scores, so tables decide differently
    return model


def table(seed):
    return st.embedding(torch.randn(V, 16, generator=torch.Generator().manual_seed(seed)))


def test_the_reader_table_gives_the_native_ssa():
    m = ssa(); t = st.TransferLM(m.reader, m.scorer, st.embedding(m.reader.tok.weight))
    ids = torch.randint(1, V, (2, 23))
    with torch.no_grad():
        (logits, mem), native = t(ids, return_aux=True), m(ids, return_aux=True)
        assert torch.equal(mem.decisions, native[1].decisions) and torch.equal(mem.residents, native[1].residents)
        torch.testing.assert_close(logits, native[0], rtol=1e-4, atol=1e-5)    # the native read goes through the STE weights (value 1)


def test_the_scorer_decides_from_its_own_table_and_the_reader_reads_its_own():
    m = ssa(); t = st.TransferLM(m.reader, m.scorer, table(3)); ids = torch.randint(1, V, (2, 24))
    with torch.no_grad():
        logits, mem = t(ids, return_aux=True)
        expected = sweep_decisions(m.scorer, t.scorer_tok(ids).view(2, 12, 2, 16), 12, m.reader.cfg)
        native = sweep_decisions(m.scorer, m.reader.tok(ids).view(2, 12, 2, 16), 12, m.reader.cfg)
        assert torch.equal(mem.decisions, expected.decisions) and not torch.equal(mem.decisions, native.decisions)
        torch.testing.assert_close(logits, forward_parallel(m.reader, ids, expected, embeddings=m.reader.tok(ids)), rtol=0, atol=0)


@pytest.mark.parametrize('length', [2, 5, 9, 23])
@pytest.mark.parametrize('seed', [None, 3])
def test_generation_equals_one_full_prefix_forward_per_token(length, seed):
    m = ssa(); t = st.TransferLM(m.reader, m.scorer, st.embedding(m.reader.tok.weight) if seed is None else table(seed))
    prompt = torch.randint(1, V, (1, length), generator=torch.Generator().manual_seed(length))
    native = E.greedy_generate(t, prompt, max_new_tokens=9, context_limit=64, device='cpu')['sequences'][0, length:].tolist()
    assert greedy(t, prompt, max_new_tokens=9)[0] == native
    assert st.checked_generate(t, prompt, max_new_tokens=9, context_limit=64, device='cpu')['sequences'][0, length:].tolist() == native
    with pytest.raises(ValueError, match='exceeds context_limit'): st.checked_generate(t, prompt, max_new_tokens=9, context_limit=length + 8, device='cpu')


def checkpoints(tmp_path, ssa_reader=None):
    m, tx = ssa(1), LocalLM(tiny('transformer'))
    cfg = tiny('ssa'); cfg['reader'].update(ssa_reader or {})
    torch.save(dict(config=dict(model=cfg, context=16), model=m.state_dict()), tmp_path/'ssa.pt')
    torch.save(dict(config=dict(model=tiny('transformer'), context=16), model=tx.state_dict()), tmp_path/'tx.pt')
    return m, tx


@pytest.mark.parametrize('embeddings', ['source', 'reader'])
def test_400m_loader_puts_each_weight_in_its_place(tmp_path, embeddings):
    m, tx = checkpoints(tmp_path)
    t, info = st.load_400m(tmp_path/'ssa.pt', tmp_path/'tx.pt', embeddings, 32, 'cpu')
    converted = sr.convert_state(tx.state_dict())
    assert all(torch.equal(t.reader.state_dict()[k[len('reader.'):]], v) for k, v in converted.items())
    assert all(torch.equal(v, m.state_dict()['scorer.' + k]) for k, v in t.scorer.state_dict().items())
    assert torch.equal(t.scorer_tok.weight, (m.reader.tok.weight if embeddings == 'source' else tx.reader.tok_emb.weight))
    assert info['layout'] == [2, 1, 2] and t.reader.cfg.max_seq_len == 32 and t.evaluation_precision == 'bfloat16' and not t.reader.cfg.seg_bias
    with pytest.raises(ValueError, match='source or reader'): st.load_400m(tmp_path/'ssa.pt', tmp_path/'tx.pt', 'both', 32, 'cpu')
    checkpoints(tmp_path, dict(position_mode='reindex'))
    with pytest.raises(ValueError, match='plain learned-memory SSA'): st.load_400m(tmp_path/'ssa.pt', tmp_path/'tx.pt', embeddings, 32, 'cpu')


def test_a_400m_cell_is_scored_as_full_prefix_recomputation_and_restarts_on_a_new_identity(tmp_path):
    from test_scorer_retrofit import corpus
    m = ssa(); t = st.TransferLM(m.reader, m.scorer, table(3))
    data = corpus(tmp_path/'eval', 'test', ['mkvt']*6, 20)
    ev = dict(spec=dict(kind='task', protocol={'task': 'mkvt', 'load': 'fixture'}, data=data, metric='mkvt_answer_exact', max_new_tokens=2,
                        context_limit=16, skip_special_tokens=False, generation_length='reference_length'), identity=ExampleCorpus(data).identity)
    result = st.score_cell(t, ev, tmp_path/'out/000.json', dict(run='a'), device='cpu')
    reference = E.evaluate_prepared(t, data, metric='mkvt_answer_exact', max_new_tokens=2, context_limit=16, device='cpu', skip_special_tokens=False,
                                    generation_length='reference_length', generation_strategy='full_prefix_recompute', include_predictions=True)
    rows = [json.loads(l)['payload'] for l in (tmp_path/'out/000.json.journal.jsonl').read_text().splitlines()[1:]]
    assert result['score'] == reference['score'] and [r['prediction'] for r in rows] == [r['prediction'] for r in reference['predictions']]
    assert json.loads((tmp_path/'out/000.json').read_text())['transfer']['run'] == 'a' and result['generation_implementation'] == 'checked_drafts'
    with pytest.raises(ValueError, match='data differs'): st.score_cell(t, dict(ev, identity='0'*64), tmp_path/'out/001.json', {}, device='cpu')
    (tmp_path/'out/000.json').unlink()
    again = st.score_cell(t, ev, tmp_path/'out/000.json', dict(run='b'), device='cpu')                # another identity: starts over
    assert again['score'] == result['score'] and list((tmp_path/'out').glob('000.json.journal.jsonl.restarted'))


@pytest.fixture(scope='module')
def qwen(tmp_path_factory):
    """A tiny base Qwen3 (the scorer's source), a finished 6-update retrofit on it, and a second tiny Qwen3 with the
    same shape and other weights (the new reader)."""
    pytest.importorskip('transformers')
    from test_qwen_retrofit import run_config
    from test_qwen_ssa import tiny_qwen
    from needle_task.slm.train import train
    root = tmp_path_factory.mktemp('qwen'); tiny_qwen(4).save_pretrained(root/'base'); tiny_qwen(9).save_pretrained(root/'reader')
    train(run_config(root, str(root/'base'), 2, 1), root/'run', device='cpu')
    return root


def test_qwen_loader_and_scoring(qwen, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM
    from needle_task.slm import qwen_retrofit as qr
    from test_qwen_retrofit_eval import STOP, Numbers, write_set
    from test_qwen_ssa import tiny_qwen
    t, ck = st.load_qwen(qwen/'run/latest.pt', str(qwen/'reader'), None, 'cpu')
    base, reader = (AutoModelForCausalLM.from_pretrained(qwen/n, torch_dtype=torch.float32) for n in ('base', 'reader'))
    assert torch.equal(t.scorer_tok.weight, base.get_input_embeddings().weight) and not torch.equal(t.reader.tok.weight, base.get_input_embeddings().weight)
    assert torch.equal(t.reader.blocks[0].attn.qkv.q_proj.weight, reader.model.layers[0].self_attn.q_proj.weight)
    assert all(torch.equal(v, ck['model']['scorer.' + k]) for k, v in t.scorer.state_dict().items()) and ck['step'] == 6
    corpus, predictions, outputs = write_set(tmp_path/'set', t)
    test = dict(path=str(tmp_path/'set'), identity=corpus.identity, metric='ruler_string_match_all', max_new_tokens=6, source_context_limit=8192)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Numbers())
    result = st.score_qwen(t, str(qwen/'reader'), None, test, 'vt-c8192-test', tmp_path/'out', dict(run='q'))
    assert result['stop_tokens'] == [STOP] and result['run'] == 'q' and result['examples'] == 5
    assert [json.loads(l)['prediction'] for l in (tmp_path/'out/vt-c8192-test.jsonl').read_text().splitlines()] == predictions
    tiny_qwen(9, intermediate_size=40).save_pretrained(tmp_path/'other')
    with pytest.raises(ValueError, match='differs from the one'): st.load_qwen(qwen/'run/latest.pt', str(tmp_path/'other'), None, 'cpu')


def test_qwen_loader_ignores_only_pad_id_and_max_seq_len(qwen, tmp_path):
    """Qwen3-1.7B differs from its Base in eos_token_id (so pad_id) and max_position_embeddings; any other field fails."""
    from test_qwen_ssa import tiny_qwen
    tiny_qwen(9, pad_token_id=3, max_position_embeddings=256).save_pretrained(tmp_path/'post')
    t, _ = st.load_qwen(qwen/'run/latest.pt', str(tmp_path/'post'), None, 'cpu')
    assert (t.reader.cfg.pad_id, t.reader.cfg.max_seq_len) == (3, 256)
    tiny_qwen(9, rope_theta=2000.).save_pretrained(tmp_path/'rope')
    with pytest.raises(ValueError, match='differs from the one'): st.load_qwen(qwen/'run/latest.pt', str(tmp_path/'rope'), None, 'cpu')


def test_the_pad_id_changes_nothing_at_real_positions(qwen, tmp_path, monkeypatch):
    """The pad id fills only the tail of the last partial chunk: no logit at a real position and no greedy prediction
    depends on it (why the loader may ignore it)."""
    from test_qwen_retrofit_eval import Numbers, write_set
    t, _ = st.load_qwen(qwen/'run/latest.pt', str(qwen/'reader'), None, 'cpu'); t.eval()
    C, pads, g = t.reader.cfg.chunk_size, (t.reader.cfg.pad_id, 1, 7), torch.Generator().manual_seed(0)
    def padded_with(p): object.__setattr__(t.reader.cfg, 'pad_id', p); return t
    for L in (C * 5 + 1, C * 7 - 1, C * 9 + C // 2):
        ids = torch.randint(0, t.reader.cfg.vocab_size, (2, L), generator=g)
        with torch.no_grad(): out = [padded_with(p)(ids)[:, :L] for p in pads]
        assert all(torch.equal(out[0], o) for o in out[1:])
    corpus, predictions, _ = write_set(tmp_path/'set', padded_with(pads[0]))
    test = dict(path=str(tmp_path/'set'), identity=corpus.identity, metric='ruler_string_match_all', max_new_tokens=6, source_context_limit=8192)
    monkeypatch.setattr('transformers.AutoTokenizer.from_pretrained', lambda *a, **k: Numbers())
    for p in pads:
        st.score_qwen(padded_with(p), str(qwen/'reader'), None, test, 'vt-c8192-test', tmp_path/f'out{p}', dict(run='q'))
        assert [json.loads(l)['prediction'] for l in (tmp_path/f'out{p}/vt-c8192-test.jsonl').read_text().splitlines()] == predictions


def test_a_400m_loss_cell_is_the_held_out_nll(tmp_path):
    from needle_task.slm.data import TokenCorpus, write_corpus
    m = ssa(); t = st.TransferLM(m.reader, m.scorer, table(3))
    write_corpus(tmp_path/'lm', [list(range(1, V))*3], vocab_size=V, provenance={'split': 'test'})
    corpus = TokenCorpus(tmp_path/'lm', verify=True)
    ev = dict(spec=dict(kind='loss', corpus=str(tmp_path/'lm'), batch_rows=1, context=16, protocol={'source': 'fixture'}), identity=corpus.identity)
    result = st.score_cell(t, ev, tmp_path/'out/000.json', dict(run='a'), device='cpu')
    reference = E.heldout_nll(t, corpus, batch_rows=1, context=16, device='cpu')
    assert {k: result[k] for k in reference} == reference and result['transfer']['protocol'] == dict(batch_rows=1, context=16)


def test_baseline_generation_is_transformers_greedy_with_its_stop(qwen):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(qwen/'reader', torch_dtype=torch.float32).eval()
    prompt = torch.randint(3, 50, (1, 11), generator=torch.Generator().manual_seed(0)); ids, manual = prompt, []
    with torch.no_grad():
        for _ in range(8):
            manual.append(int(model(ids).logits[0, -1].argmax())); ids = torch.cat([ids, ids.new_tensor([[manual[-1]]])], 1)
    tokens, stats = st.hf_greedy(model, prompt, max_new_tokens=8, stop_tokens=[999])
    assert tokens == manual and stats == dict(generated_tokens=8, native_prefill_calls=0, native_verification_calls=0, draft_mismatches=0)
    assert st.hf_greedy(model, prompt, max_new_tokens=8, stop_tokens=[manual[2]])[0] == manual[:manual.index(manual[2]) + 1]
