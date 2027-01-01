"""Evaluation of Qwen retrofit checkpoints, on the tiny random Qwen3 of test_qwen_ssa.py: generation by checked drafts
equals one native forward per token, stops after the stop token, survives wrong drafts and reads prompts longer than
the training rows; a scorer-only checkpoint loads onto its frozen reader; and a test set is scored, journaled and
resumed."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('transformers')
from needle_task.slm import qwen_retrofit as qr, qwen_retrofit_eval as qe
from needle_task.slm.data import ExampleCorpus
from needle_task.slm.evaluate import greedy_generate, score_predictions
from needle_task.slm.models import LocalLM
from needle_task.slm.prepare import _write_supervised
from needle_task.slm.train import train
from test_qwen_retrofit import C, LAYOUTS, LENGTH, built, run_config, weights  # noqa: F401 (weights is a fixture)
from test_qwen_ssa import V
from test_slm_models import tiny

STOP = 2


def random_prompt(length, seed=0):
    return torch.randint(3, V, (1, length), generator=torch.Generator().manual_seed(seed))


def native(model, prompt, count):
    """One ordinary forward over the whole prefix per token (evaluate.greedy_generate)."""
    return greedy_generate(model, prompt, max_new_tokens=count, context_limit=128, device='cpu')['sequences'][0, prompt.shape[1]:].tolist()


@pytest.mark.parametrize('M,w', LAYOUTS)
@pytest.mark.parametrize('length', [2, C, 2*C + 1, LENGTH, LENGTH + 3, 70])   # in a chunk, on boundaries, evicting, past the training rows
def test_generation_equals_one_native_forward_per_token(weights, M, w, length):
    model = built(weights, M, w).eval(); prompt = random_prompt(length, length)
    tokens, stats = qe.greedy(model, prompt, max_new_tokens=11)
    assert tokens == native(model, prompt, 11) and stats['generated_tokens'] == 11
    blocks = 1 + -(-(11 - ((-length) % C + 1)) // C)              # drafts end at chunk boundaries
    assert stats['draft_mismatches'] > 0 or (stats['native_verification_calls'], stats['native_prefill_calls']) == (blocks, blocks + 1)
    assert qe.greedy(model, prompt, max_new_tokens=1)[0] == tokens[:1]


def test_generation_ends_with_the_first_stop_token(weights):
    model = built(weights, 2, 1).eval(); prompt = random_prompt(21); full = native(model, prompt, 12)
    for k in (0, 5, 11):                                           # a stop at the first token, inside a draft, at the last token
        first = full.index(full[k])
        tokens, stats = qe.greedy(model, prompt, max_new_tokens=12, stop_tokens=[full[k]])
        assert tokens == full[:first + 1] and stats['generated_tokens'] == first + 1
    absent = next(t for t in range(V) if t not in full)
    assert qe.greedy(model, prompt, max_new_tokens=12, stop_tokens=[absent])[0] == full


def test_wrong_drafts_are_replaced_by_the_native_token(weights, monkeypatch):
    model = built(weights, 1, 3).eval(); prompt = random_prompt(27, 1); full = native(model, prompt, 13)
    step, calls = qe.QwenCachedDecoder.step, []

    def broken(self, token):
        calls.append(1); logits = step(self, token)
        return -logits if len(calls) % 2 else logits                 # every other cached step proposes the least likely token
    monkeypatch.setattr(qe.QwenCachedDecoder, 'step', broken)
    tokens, stats = qe.greedy(model, prompt, max_new_tokens=13)
    assert tokens == full and stats['draft_mismatches'] > 0 and stats['native_prefill_calls'] > stats['native_verification_calls'] + 1


def test_only_a_qwen_retrofit_model_in_evaluation_mode_is_decoded(weights):
    with pytest.raises(ValueError, match='Expected a Qwen retrofit model'):
        qe.QwenCachedDecoder(LocalLM(tiny('ssa')))
    model = built(weights, 2, 1)                                     # the scorer is still in training mode
    with pytest.raises(ValueError, match='requires model.eval'):
        qe.greedy(model, random_prompt(9), max_new_tokens=2)
    for prompt, count in ((random_prompt(9)[0], 2), (random_prompt(9).repeat(2, 1), 2), (random_prompt(9), 0)):
        with pytest.raises(ValueError, match='Expected one nonempty prompt'):
            qe.greedy(model.eval(), prompt, max_new_tokens=count)


@pytest.fixture(scope='module')
def trained(weights, tmp_path_factory):
    """A finished 6-update retrofit run with layout (2, 1): its config, final checkpoint and checkpoint path."""
    root = tmp_path_factory.mktemp('run'); cfg = run_config(root, weights, 2, 1)
    return cfg, train(cfg, root/'full', device='cpu'), root/'full/latest.pt'


def test_load_puts_the_trained_scorer_on_the_frozen_reader(weights, trained, tmp_path):
    _, out, path = trained
    model, ck = qe.load(path, device='cpu')
    assert ck['step'] == 6 and model.evaluation_precision == 'float32' and not any(m.training for m in model.modules())
    fresh = built(weights, 2, 1)
    assert all(torch.equal(v, out['model'][k]) for k, v in qr.scorer_state(model).items())
    assert any(not torch.equal(v, qr.scorer_state(fresh)[k]) for k, v in qr.scorer_state(model).items())
    assert all(torch.equal(v, fresh.reader.state_dict()[k]) for k, v in model.reader.state_dict().items())
    for change, message in ((lambda ck: ck[qr.KEY].update(reader_sha256='0'*64), 'different Qwen reader'),
                            (lambda ck: ck['config'].update(precision='bfloat16'), 'requires CUDA'),
                            (lambda ck: ck['config'].update(soft_fraction=.4), 'Qwen scorer retrofit requires')):
        bad = torch.load(path, weights_only=False); change(bad); torch.save(bad, tmp_path/'bad.pt')
        with pytest.raises(ValueError, match=message): qe.load(tmp_path/'bad.pt', device='cpu')


class Numbers:
    """Decodes ids to their decimal numbers; STOP is the only special token."""

    def decode(self, ids, skip_special_tokens):
        return ' '.join(str(i) for i in ids if not (skip_special_tokens and i == STOP))


def write_set(root, model, metric='ruler_string_match_all', rows=5, count=6):
    """A prepared test set whose prompts are longer than the 36-token training rows. Even rows are answered by
    the model's own second token, odd rows by a string it cannot produce. Returns (corpus, native predictions)."""
    prompts = [[(11*i + 5*j) % (V - 3) + 3 for j in range(41 + 3*i)] for i in range(rows)]
    full = [native(model, torch.tensor(p)[None], count) for p in prompts]
    cut = [t[:t.index(STOP) + 1] if STOP in t else t for t in full]
    outputs = [[str(t[1 % len(t)])] if i % 2 == 0 else ['x'] for i, t in enumerate(cut)]
    rows = ((dict(input_ids=p + [3, 4], labels=[-100]*len(p) + [3, 4]), dict(task='vt', prompt_length=len(p), outputs=o))
            for p, o in zip(prompts, outputs))
    _write_supervised(root, rows, vocab_size=V, provenance=dict(format='retokenized-supervised', split='test', ruler_metric=metric,
                                                                tokenizer=dict(name='fixture', revision='v1', vocab_size=V)))
    return ExampleCorpus(root, verify=True), [Numbers().decode(t, True) for t in cut], outputs


def test_a_test_set_is_scored_journaled_and_resumed(weights, trained, tmp_path, monkeypatch):
    model, _ = qe.load(trained[2], device='cpu')
    corpus, predictions, outputs = write_set(tmp_path/'set', model)
    kw = dict(metric='ruler_string_match_all', max_new_tokens=6, stop_tokens=[STOP], expected_identity=corpus.identity, device='cpu')
    result = qe.evaluate_set(model, Numbers(), tmp_path/'set', tmp_path/'out/first', extra=dict(arm='a'), **kw)
    rows = [json.loads(line) for line in (tmp_path/'out/first.jsonl').read_text().splitlines()]
    assert [r['prediction'] for r in rows] == predictions and [r['reference'] for r in rows] == outputs
    assert [r['index'] for r in rows] == list(range(5)) and [r['qwen_prompt_tokens'] for r in rows] == [41 + 3*i for i in range(5)]
    assert result == json.loads((tmp_path/'out/first.json').read_text()) and result['arm'] == 'a' and result['examples'] == 5
    assert result['score_percent'] == score_predictions('ruler_string_match_all', predictions, outputs) == 60.
    assert result['longest_row_tokens'] == max(r['qwen_prompt_tokens'] + r['generated_tokens'] for r in rows) > LENGTH
    assert result['generated_tokens'] == sum(r['generated_tokens'] for r in rows) and result['stop_tokens'] == [STOP]
    lines = (tmp_path/'out/first.jsonl').read_text().splitlines(keepends=True)
    (tmp_path/'out/cut.jsonl').write_text(''.join(lines[:2]) + lines[2][:17])     # killed while writing the third row
    generated, greedy = [], qe.greedy
    monkeypatch.setattr(qe, 'greedy', lambda *a, **k: generated.append(1) or greedy(*a, **k))
    resumed = qe.evaluate_set(model, Numbers(), tmp_path/'set', tmp_path/'out/cut', extra=dict(arm='a'), **kw)
    assert resumed == result and len(generated) == 3 and (tmp_path/'out/cut.jsonl').read_text() == ''.join(lines)
    for change in (dict(expected_identity='0'*64), dict(metric='ruler_string_match_part'), dict(metric='mkvt_answer_exact')):
        with pytest.raises(ValueError, match='Test set or its official RULER metric'):
            qe.evaluate_set(model, Numbers(), tmp_path/'set', tmp_path/'out/bad', **{**kw, **change})
    (tmp_path/'out/order.jsonl').write_text(lines[1] + lines[0])
    with pytest.raises(ValueError, match='out of order'):
        qe.evaluate_set(model, Numbers(), tmp_path/'set', tmp_path/'out/order', **kw)
