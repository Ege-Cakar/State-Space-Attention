"""Operational cadence must not change training or confuse live and recoverable metrics."""
import copy
import json

import pytest
import torch

from needle_task.slm.config import fingerprint
from needle_task.slm.data import write_corpus
from needle_task.slm.train import source_identity, train
from test_slm_train import run_config, ssa_policy


def policy(tmp_path, cfg, output, **changes):
    value=dict(checkpoint_every=3, metrics_every=2, retain_every=6,
               output=str(output.resolve()), config_identity=fingerprint(cfg),
               source_sha256=fingerprint(source_identity()), previous_source=None)
    value.update(changes)
    path=tmp_path/'io-policy.json';path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize('architecture', ['transformer', 'ssa'])
def test_io_cadence_preserves_training_and_resume(tmp_path, architecture):
    write_corpus(tmp_path/'data', [list(range(32))*8], vocab_size=32, provenance={})
    cfg=run_config(tmp_path,architecture);cfg.update(total_tokens=160,checkpoint_every=50,retain_checkpoints=True)
    if architecture=='ssa':cfg['ssa_training']=ssa_policy()
    expected=train(cfg,tmp_path/'baseline',device='cpu')
    output=tmp_path/'changed';settings=policy(tmp_path,cfg,output)
    cut=train(cfg,output,device='cpu',stop_after=7,io_policy=settings)
    assert cut['step']==7
    assert sorted(p.name for p in output.glob('step-*.pt'))==['step-00000000.pt','step-00000004.pt','step-00000006.pt']
    rows=json.loads((output/'tracking/observations.json').read_text())
    assert [r['live/step'] for r in rows if 'live/step' in r]==[2,4,6]
    assert [r['step'] for r in rows if 'step' in r]==list(range(1,8))
    resumed=train(cfg,output,device='cpu',resume=True,io_policy=settings)
    assert resumed['identity']==expected['identity']
    assert resumed['history']==expected['history']
    for key,value in expected['model'].items():
        torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0)
    assert resumed['provenance']['io_policy']['checkpoint_every']==3
    assert resumed['config']==cfg


def test_crash_after_live_metric_resumes_durable_state(tmp_path, monkeypatch):
    import needle_task.slm.train as module
    write_corpus(tmp_path/'data', [list(range(32))*8], vocab_size=32, provenance={})
    cfg=run_config(tmp_path);cfg.update(total_tokens=160,checkpoint_every=50)
    expected=train(cfg,tmp_path/'baseline',device='cpu')
    output=tmp_path/'crash';settings=policy(tmp_path,cfg,output)
    calls=0;original=module.sum_gradients
    def fail_on_third(parameters):
        nonlocal calls
        calls+=1
        if calls==3:raise RuntimeError('simulated abrupt failure')
        return original(parameters)
    with monkeypatch.context() as patch:
        patch.setattr(module,'sum_gradients',fail_on_third)
        with pytest.raises(RuntimeError,match='simulated'):
            train(cfg,output,device='cpu',io_policy=settings)
    assert torch.load(output/'latest.pt',weights_only=False)['step']==1
    resumed=train(cfg,output,device='cpu',resume=True,io_policy=settings)
    assert resumed['history']==expected['history']
    events=json.loads((output/'tracking/observations.json').read_text())
    assert len([row for row in events if row.get('live/step')==2])==2
    assert len([row for row in events if row.get('step')==2])==1


def test_archives_are_saved_between_resume_boundaries(tmp_path):
    write_corpus(tmp_path/'data', [list(range(32))*8], vocab_size=32, provenance={})
    cfg=run_config(tmp_path);cfg.update(total_tokens=160,checkpoint_every=50,retain_checkpoints=True)
    output=tmp_path/'run';settings=policy(tmp_path,cfg,output,retain_every=5)
    train(cfg,output,device='cpu',io_policy=settings)
    assert (output/'step-00000005.pt').exists()


def test_live_metrics_survive_rollback_without_becoming_checkpoint_metrics(tmp_path):
    from needle_task.slm.io_policy import Observations
    journal=Observations(tmp_path,[{'step':1,'nll':4.}])
    journal.observe({'step':2,'nll':3.},checkpoint_step=1)
    again=Observations(tmp_path,[{'step':1,'nll':4.}])
    again.observe({'step':2,'nll':3.1},checkpoint_step=1)
    again.commit([{'step':1,'nll':4.},{'step':2,'nll':3.1}])
    rows=json.loads((tmp_path/'tracking/observations.json').read_text())
    assert [row['nll'] for row in rows if 'step' in row]==[4.,3.1]
    live=[row for row in rows if 'live/step' in row]
    assert [row['live/nll'] for row in live]==[3.,3.1]
    assert live[0]['live/attempt']!=live[1]['live/attempt']
    with pytest.raises(ValueError,match='checkpoint'):
        Observations(tmp_path,[{'step':1,'nll':4.}])


def test_source_migration_is_exact_and_rejects_scientific_changes(tmp_path):
    from needle_task.slm.io_policy import resolve_policy
    cfg=run_config(tmp_path);output=tmp_path/'run';new=source_identity()
    old=copy.deepcopy(new);old['files']['needle_task/slm/train.py']='old-training-hash'
    ck={'provenance':{'source':old}}
    settings=policy(tmp_path,cfg,output,previous_source=old)
    _, identity_source=resolve_policy(settings,cfg,output,new,ck)
    assert identity_source==old
    tampered=copy.deepcopy(new);tampered['files']['needle_task/ssa.py']='different-scientific-code'
    with pytest.raises(ValueError,match='source'):
        resolve_policy(settings,cfg,output,tampered,ck)
    malicious_old=copy.deepcopy(old);malicious_old['files']['needle_task/ssa.py']='old-different-science'
    settings=policy(tmp_path,cfg,output,previous_source=malicious_old)
    with pytest.raises(ValueError,match='operational'):
        resolve_policy(settings,cfg,output,new,{'provenance':{'source':malicious_old}})
