"""Capped streaming decoder for DCP / DMS: with a cap it never reaches it equals the model's
own full-sequence hard rule; feeding token by token equals feeding blocks; with a small cap no query reads more than
the cap, and the cap removes the tokens the method ranks lowest; the evaluator records the policy and statistics."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from needle_task.slm import kv_learned_eviction as kle
from needle_task.slm.kv_learned_eviction import LearnedEvictionDecoder, learned_forward
from needle_task.slm.models import make_model
from test_learned_eviction import learned


def model(method, **changes):
    torch.manual_seed(7)
    m = make_model(learned(method, **changes)).eval()
    with torch.no_grad():
        for block in m.reader.blocks:
            if method == 'dcp':
                block.eviction.interaction_bias.fill_(1.5)       # some interactions positive, some not
            else:
                torch.nn.init.normal_(block.eviction.proj.weight, std=.03)
    return m


@pytest.mark.parametrize('method', ['dcp', 'dms'])
@pytest.mark.parametrize('length', [1, 5, 16, 37])
def test_unreachable_cap_equals_the_full_sequence_rule(method, length):
    m = model(method); ids = torch.randint(0, 32, (1, length))
    with torch.no_grad():
        full = m(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool))
        streamed = LearnedEvictionDecoder(m, cap=1000, block=4).run(ids, all_logits=True)
    assert torch.allclose(streamed, full, atol=1e-5)
    rule = LearnedEvictionDecoder(m, cap=1000, block=4); rule.run(ids)
    r, k = rule.counts()
    assert torch.equal(r, k) and rule.removals == 0


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_token_by_token_equals_blocks(method):
    m = model(method); ids = torch.randint(0, 32, (1, 41))
    with torch.no_grad():
        blocks = LearnedEvictionDecoder(m, cap=12, block=4).run(ids, all_logits=True)
        one = LearnedEvictionDecoder(m, cap=12, block=4)
        tokens = torch.cat([one.run(ids[:, i:i+1], all_logits=True) for i in range(41)], 1)
    assert torch.allclose(blocks, tokens, atol=1e-5)


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_cap_holds_at_every_query_and_removes_the_lowest_ranked(method, monkeypatch):
    m = model(method, **({'window': 2} if method == 'dms' else {}))
    if method == 'dcp':
        with torch.no_grad():
            for block in m.reader.blocks:
                block.eviction.interaction_bias.fill_(50.)       # the rule keeps everything: only the cap removes
    readable, original = [], LearnedEvictionDecoder._visible
    def record(self, *args):
        mask = original(self, *args); readable.append(int(mask.sum(-1).max())); return mask
    monkeypatch.setattr(LearnedEvictionDecoder, '_visible', record)
    enforce, chosen = LearnedEvictionDecoder._enforce, []
    def check(self):
        before = [r.clone() for r in self.removed]
        scores = [s.clone() for s in self.score]
        enforce(self)
        for i, (b, s) in enumerate(zip(before, scores)):
            new = self.removed[i] & ~b
            if new.any():
                chosen.append((i, new, b, s, self.length))
    monkeypatch.setattr(LearnedEvictionDecoder, '_enforce', check)
    d = LearnedEvictionDecoder(m, cap=12, block=4)
    with torch.no_grad():
        d.run(torch.randint(0, 32, (1, 45)))
    assert max(readable) <= 12 and d.removals > 0 and chosen
    for i, new, before, score, length in chosen:
        if method == 'dcp':      # every removed token ranked no higher than every survivor
            alive = (score > 0) & ~before & ~new
            assert score[new].max() <= score[alive].min()
        else:
            nxt = torch.nn.functional.pad(score[:, 1:], (0, 1), value=-float('inf'))
            far = length - torch.arange(length) > 2
            for h in range(score.size(0)):
                if new[h].any():
                    alive = ~before[h] & ~new[h] & far & ~(nxt[h] > 0)
                    assert not (new[h] & ~far).any()
                    if alive.any():
                        assert nxt[h][new[h]].min() >= nxt[h][alive].max()
    stats = d.stats()
    assert stats['kept_max'] <= 12 - 4 + 45 % 4 and stats['cap_removals']    # tokens since the last boundary == d.removals and stats['rule_peak'] >= stats['rule_max']


def test_decoder_rejects_plain_transformers():
    from needle_task.slm.models import LocalLM
    from test_slm_models import tiny
    with pytest.raises(ValueError, match='DCP or DMS'):
        LearnedEvictionDecoder(LocalLM(tiny()))


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_evaluator_and_heldout_loss_record_policy_and_statistics(method, tmp_path, monkeypatch):
    from needle_task.slm import evaluate
    from needle_task.slm.data import TokenCorpus, write_corpus
    from needle_task.slm.prepare import prepare_supervised_jsonl
    monkeypatch.setattr(kle, 'CAP', dict(tokens=12, block=4))
    original = LearnedEvictionDecoder.__init__
    monkeypatch.setattr(LearnedEvictionDecoder, '__init__', lambda self, m, cap=12, block=4: original(self, m, cap=cap, block=block))
    m = model(method, **({'window': 2} if method == 'dms' else {}))
    g = torch.Generator().manual_seed(0)
    rows = []
    for i in range(3):
        ids = torch.randint(1, 32, (30,), generator=g).tolist()
        rows.append(dict(id=f'k{i}', task='khop', input_ids=ids, labels=[-100]*24 + ids[24:]))
    (tmp_path/'khop.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    prepare_supervised_jsonl(tmp_path/'khop.jsonl', tmp_path/'khop', format='tokens', tokenizer_name='symbols',
                             tokenizer_revision='v1', split='test', vocab_size=32)
    result = evaluate.evaluate_prepared(m, tmp_path/'khop', metric='khop_whole_sequence_exact', max_new_tokens=6,
                                        context_limit=64, device='cpu', generation_length='reference_length',
                                        kv_eviction='learned_cap576', include_predictions=True)
    assert result['kv_eviction']['policy'] == 'learned_cap576' and result['cache']['prompt']['rows'] == 3
    assert result['cache']['prompt']['kept_max'] <= 8
    write_corpus(tmp_path/'lm', [list(range(1, 31))*3], vocab_size=32, provenance={})
    corpus = TokenCorpus(tmp_path/'lm', verify=True)
    loss = evaluate.heldout_nll(m, corpus, batch_rows=2, context=20, device='cpu', kv_eviction='learned_cap576')
    expected, offset = 0., 0
    while offset < len(corpus.tokens):           # every row decoded alone under the cap, padding without targets
        count = min(40, len(corpus.tokens) - offset)
        ids, labels, mask = corpus.batch(offset, 2, 20, count)
        for i in range(2):
            n = int(mask[i].sum())
            if n:
                logits = learned_forward(m, ids[i:i+1, :n])[0][0]
                expected += float(torch.nn.functional.cross_entropy(logits[:-1], labels[i, 1:n], ignore_index=-100,
                                                                    reduction='sum'))
        offset += count
    assert abs(loss['nll'] - expected) < 1e-4 and loss['cache']['rows'] == 5 and loss['kv_eviction'] == 'learned_cap576'
