"""The DCP/DMS chain through the real trainer on CPU. Tiny model and data; the stage references are monkeypatched to
tiny configs of the same kinds (plain fine-tune pilot, fresh-AdamW refinement, preserved-AdamW k-hop tranche) so the
pinning and dispatch run as in production. Checks: the gates start fresh on the pretrained Transformer, later stages
load the previous stage exactly, the k-hop tranche preserves AdamW, schedules use the cumulative update, the loss
carries the eviction term, lineage pins are removed, and a stopped stage resumes exactly."""
import copy

import pytest
import torch

from needle_task.learned_eviction import dcp_alpha, dms_target
from needle_task.slm import learned_eviction_stages as learned
from needle_task.slm.data import write_corpus, write_examples
from needle_task.slm.matched_continuation import HIGHER
from needle_task.slm.staged_refinement import INITIALIZATION
from needle_task.slm.train import train
from test_learned_eviction import DEFAULTS, learned as learned_model
from test_slm_train import run_config

REFINE = dict(freeze_reader_steps=0, reader_lr_scale=1., scorer_lr_scale=1.)


def references(tmp_path):
    base = run_config(tmp_path)
    base.update(stage='finetune', family='mkvt', data=str(tmp_path/'tasks'), total_tokens=None, retain_checkpoints=True)
    pilot = dict(copy.deepcopy(base), max_steps=5)       # soft/hard splits must be exact
    mixed = dict(copy.deepcopy(base), max_steps=10, soft_fraction=.1)
    mixed['protocol'] = dict(initialization=INITIALIZATION, optimizer_initialization='fresh_adamw', refinement=REFINE,
                             lr_history_match={'pins': 'the Transformer chain'}, reader_sha256='0'*64)
    original = dict(copy.deepcopy(base), max_steps=2, soft_fraction=0.)
    original['optimizer'].update(lr=3e-4, warmup_steps=1, min_lr_ratio=1.)
    original['protocol'] = dict(initialization=INITIALIZATION, recipe=HIGHER, optimizer_initialization='preserved_adamw',
                                refinement=REFINE, soft_updates=0, reader_sha256='0'*64)
    return dict(pilot=pilot, mixed=mixed, original=original)


@pytest.fixture
def chain(tmp_path, monkeypatch):
    refs = references(tmp_path)
    monkeypatch.setattr(learned, 'STAGES', tuple(refs))
    monkeypatch.setattr(learned, 'STEPS', {k: v['max_steps'] for k, v in refs.items()})
    monkeypatch.setattr(learned, 'PRIOR', dict(pilot=0, mixed=5, original=15))
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    train(run_config(tmp_path), tmp_path/'pretrain', device='cpu')
    write_examples(tmp_path/'tasks', [dict(input_ids=[2, 4, 6, 8, 3, 5], labels=[-100, -100, 6, 8, 3, 5])]*12,
                   vocab_size=32, provenance={})
    return refs


def stage(refs, method, name):
    return learned.make_config(refs[name], method, learned_model(method)['eviction'], name, None)


@pytest.mark.parametrize('method', ['dcp', 'dms'])
def test_chain_loads_preserves_schedules_and_resumes(chain, tmp_path, method):
    cfgs = {name: stage(chain, method, name) for name in chain}
    assert all(k not in cfgs['mixed']['protocol'] for k in learned.LINEAGE)
    pretrained = torch.load(tmp_path/'pretrain/latest.pt', weights_only=False)
    pilot = train(cfgs['pilot'], tmp_path/'pilot', device='cpu', init_checkpoint=tmp_path/'pretrain/latest.pt')
    start = torch.load(tmp_path/'pilot/step-00000000.pt', weights_only=False)['model']
    assert all(torch.equal(start[k], v) for k, v in pretrained['model'].items())
    gates = {k: v for k, v in start.items() if '.eviction.' in k}
    assert gates and set(start) == set(pretrained['model']) | set(gates)
    if method == 'dcp':
        assert all(float(v) == 2. for k, v in gates.items() if k.endswith('interaction_bias'))
    else:
        assert all(not v.any() for k, v in gates.items() if k.endswith('proj.weight'))
    mixed = train(cfgs['mixed'], tmp_path/'mixed', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
    first = torch.load(tmp_path/'mixed/step-00000000.pt', weights_only=False)
    assert all(torch.equal(first['model'][k], v) for k, v in pilot['model'].items())
    original = train(cfgs['original'], tmp_path/'original', device='cpu', init_checkpoint=tmp_path/'mixed/latest.pt')
    kept = torch.load(tmp_path/'original/step-00000000.pt', weights_only=False)['optimizer']['state']
    assert all(torch.equal(kept[i][f], v) for i, s in mixed['optimizer']['state'].items() for f, v in s.items())
    rows = [r for ck in (pilot, mixed, original) for r in ck['history']]
    assert [r['eviction_update'] for r in rows] == list(range(17))
    e = DEFAULTS[method]
    for r in rows:
        assert r['eviction_loss'] >= 0 and 0 <= r['eviction_fraction'] <= 1
        if method == 'dcp':
            assert r['eviction_alpha'] == dcp_alpha(e, r['eviction_update']) and r['eviction_loss'] > 0
        else:
            assert r['eviction_target_evicted'] == dms_target(e, r['eviction_update'])
    cut = train(cfgs['mixed'], tmp_path/'cut', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt', stop_after=1)
    assert cut['step'] == 1
    resumed = train(cfgs['mixed'], tmp_path/'cut', device='cpu', resume=True)
    assert resumed['history'] == mixed['history']
    assert all(torch.equal(resumed['model'][k], v) for k, v in mixed['model'].items())


def test_stages_reject_the_wrong_parent_or_a_changed_config(chain, tmp_path):
    cfgs = {name: stage(chain, 'dcp', name) for name in chain}
    train(cfgs['pilot'], tmp_path/'pilot', device='cpu', init_checkpoint=tmp_path/'pretrain/latest.pt')
    with pytest.raises(ValueError, match='completed mixed'):
        train(cfgs['original'], tmp_path/'skip', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
    other = stage(chain, 'dms', 'mixed')
    with pytest.raises(ValueError, match='completed pilot'):
        train(other, tmp_path/'other', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
    changed = copy.deepcopy(cfgs['mixed']); changed['optimizer']['lr'] *= 2
    with pytest.raises(ValueError, match='beyond the declared changes'):
        train(changed, tmp_path/'changed', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
    with pytest.raises(ValueError, match='pretrained Transformer'):
        train(cfgs['pilot'], tmp_path/'twice', device='cpu', init_checkpoint=tmp_path/'pilot/latest.pt')
