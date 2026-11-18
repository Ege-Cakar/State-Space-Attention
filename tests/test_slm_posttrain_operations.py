import json
from pathlib import Path
import pytest

from needle_task.slm.posttrain_operations import make_config, evaluation_argv, verify_phase_counts

INPUTS = Path(__file__).resolve().parents[1]/'configs/400m/inputs'
POLICY = str(INPUTS/'ssa_task_recovery.policy.json')


def recipe(**parents):
    """The post-training data recipe (configs/400m/inputs), with the operations fields make_config reads."""
    r = json.loads((INPUTS/'posttrain_v1_recipe.json').read_text())
    return dict(r, parents=parents, operations=dict(wandb=dict(project=None, entity=None, mode='offline')))


def test_one_seed_config_keeps_scientific_recipe(tmp_path):
    r=recipe(transformer=dict(ssa_policy=None))
    cfg=make_config(r,'transformer',tmp_path)
    assert cfg['seed']==100 and cfg['max_steps']==1560 and cfg['ssa_training'] is None
    assert cfg['global_batch_tokens']//cfg['context']==64
    assert cfg['wandb']['name']=='ptv1-transformer-joint-s100'
    assert cfg['data']==str(tmp_path/'data/joint-s100')


def test_phase_audit_rejects_imbalanced_actual_exposure():
    import pytest
    r=recipe(); weights=r['joint']['task_examples']
    exposure={phase:{'examples':{task:int(n*f) for task,n in weights.items()}}
              for phase,f in [('soft',.4),('hard',.6)]}
    verify_phase_counts(exposure,r)
    exposure['soft']['examples']['mkvt']-=1
    with pytest.raises(ValueError,match='phase'): verify_phase_counts(exposure,r)


def test_equal_family_recipe_reuses_data_with_distinct_run_identity(tmp_path):
    from needle_task.slm.config import fingerprint
    old=recipe(ssa_recovery_on=dict(ssa_policy=POLICY))
    new=dict(old, joint=dict(old['joint'], config=json.loads((INPUTS/'pilot_recipe.json').read_text())), run_prefix='pilot')
    a=make_config(old,'ssa_recovery_on',tmp_path)
    b=make_config(new,'ssa_recovery_on',tmp_path)
    assert a['ssa_training']==b['ssa_training']==json.loads(Path(POLICY).read_text())
    assert a['data']==b['data']
    assert a['global_batch_tokens']==b['global_batch_tokens'] and a['optimizer']==b['optimizer']
    assert b['protocol']['loss_reduction']=='global_example_mean'
    assert fingerprint(a)!=fingerprint(b) and a['wandb']['name']!=b['wandb']['name']
    counts=new['joint']['task_examples']
    assert sum(counts.values())==99840
    assert counts['mkvt']==counts['mqar']==counts['khop']==sum(n for t,n in counts.items() if t not in ('mkvt','mqar','khop'))
    assert {n for t,n in counts.items() if t not in ('mkvt','mqar','khop')}=={1920}


def test_baseline_and_final_evaluation_guards_are_distinct(tmp_path):
    ev={'spec':{'kind':'task','protocol':{'task':'qa_1'},'data':'data',
        'skip_special_tokens':False},'identity':'held'}
    entry={'parent':{'path':'parent.pt','sha256':'parenthash','identity':'parentrun','config_identity':'parentcfg','step':12},
           'output':str(tmp_path),'config_identity':'childcfg','training_data':{'identity':'training'}}
    baseline=evaluation_argv(entry,ev,'parent',1560,tmp_path/'a.json')
    final=evaluation_argv(entry,ev,'final',1560,tmp_path/'b.json')
    assert '--no-skip-special-tokens' in baseline
    assert baseline[baseline.index('--expected-step')+1]=='12'
    assert '--expected-parent-sha256' not in baseline
    assert final[final.index('--expected-parent-sha256')+1]=='parenthash'
    assert final[final.index('--expected-step')+1]=='1560'


@pytest.mark.parametrize('nproc', [2, 4])
def test_preflight_real_train_resume_contract(tmp_path,monkeypatch,nproc):
    import copy
    from types import SimpleNamespace
    import torch
    import needle_task.slm.posttrain_operations as ops
    from needle_task.slm.config import fingerprint
    from needle_task.slm.data import file_hash,write_corpus,write_examples
    from needle_task.slm.train import train
    from test_slm_train import run_config
    write_corpus(tmp_path/'data',[list(range(32))*2],vocab_size=32,provenance={})
    parent_cfg=run_config(tmp_path)
    train(parent_cfg,tmp_path/'parent',device='cpu')
    parent=tmp_path/'parent/latest.pt'
    write_examples(tmp_path/'task',[{'input_ids':[1,2,3,4], 'labels':[-100,-100,3,4]}]*100,vocab_size=32,provenance={})
    cfg=copy.deepcopy(parent_cfg); cfg.update(stage='finetune',family='mkvt',data=str(tmp_path/'task'),
        max_steps=1560,total_tokens=None,retain_checkpoints=True)
    path=tmp_path/'production.json';path.write_text(json.dumps(cfg))
    from needle_task.slm.data import ExampleCorpus
    entry={'config':str(path),'config_identity':fingerprint(cfg),
        'parent':{'path':str(parent),'sha256':file_hash(parent)},
        'training_data':{'identity':ExampleCorpus(tmp_path/'task').identity}}
    def execute(command,check=False):
        assert f'--nproc-per-node={nproc}' in command
        args=command[command.index('--module')+2:]
        arg=lambda flag:args[args.index(flag)+1]
        ck=train(json.loads(Path(arg('--config')).read_text()),arg('--output'),device='cpu',
            resume='--resume' in args,init_checkpoint=arg('--init-checkpoint') if '--init-checkpoint' in args else None,
            stop_after=int(arg('--stop-after')) if '--stop-after' in args else None,
            expected_parent_sha256=arg('--expected-parent-sha256'))
        return SimpleNamespace(returncode=0 if ck['step']==5 else 1)
    monkeypatch.setattr(ops,'subprocess',SimpleNamespace(run=execute))
    ops.preflight(entry,tmp_path,'fixture',nproc=nproc)
    report=json.loads((tmp_path/'preflight/fixture/passed.json').read_text())
    assert report['steps']==5 and [row['phase'] for row in report['metrics']]==['soft']*2+['hard']*3
    assert report['world_size']==nproc
    ops.preflight(entry,tmp_path,'fixture',nproc=nproc)
    with pytest.raises(ValueError,match='identity'):
        ops.preflight(entry,tmp_path,'fixture',nproc=6-nproc)
    monkeypatch.setattr(ops,'source_identity',lambda:{'changed':True})
    with pytest.raises(ValueError,match='identity'): ops.preflight(entry,tmp_path,'fixture',nproc=nproc)
