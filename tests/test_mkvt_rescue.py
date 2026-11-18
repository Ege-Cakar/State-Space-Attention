"""MKVT curriculum and paired optimization controls, including exact resume."""
import shlex
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from test_training_compatibility import ROOT, exact, run, scientific_state
from test_transformer_cosine import PREFIX, task
from test_wandb_journal import trainer
from needle_task.config import DataConfig
from needle_task.train import Curriculum, validate_mkvt_curriculum_resume


def test_final_target_evaluation_does_not_change_training(tmp_path):
    data = task(tmp_path)
    extra = '--dropout .1 --grad-checkpoint'
    plain = run(ROOT, PREFIX, data, extra, tmp_path/'plain', stop=4)
    observed = run(ROOT, PREFIX, data, extra+' --eval-final-task', tmp_path/'observed', stop=4)
    exact(scientific_state(plain), scientific_state(observed))
    run(ROOT, PREFIX, data, extra+' --eval-final-task', tmp_path/'resumed', stop=2)
    resumed = run(ROOT, PREFIX, data, extra+' --eval-final-task', tmp_path/'resumed', stop=4)
    exact(scientific_state(observed), scientific_state(resumed))


@pytest.mark.parametrize('trainer', ['tx'], indirect=True)
def test_final_target_metrics_are_checkpointed_before_publication(trainer, tmp_path):
    _, launch, cloud, dest = trainer
    flags = shlex.split(task(tmp_path)+' --eval-final-task')
    with pytest.raises(SystemExit) as exc:
        launch(*flags,'--exit-after-epoch','2')
    assert exc.value.code==75
    launch(*flags)
    epochs=[r for r in cloud.rows if 'epoch' in r]
    assert [r['epoch'] for r in epochs]==[1,2,3,4]
    assert all({'val_target/loss','val_target/token_acc','val_target/exact'} <= r.keys() for r in epochs)
    ck=torch.load(dest/'check.resume.pt',weights_only=False)
    assert ck['done'] and cloud.rows==ck['wandb_history']['rows']


def short_task(tmp_path):
    return task(tmp_path)+(' --context-length 1024 --max-seq-len 2048 --num-pairs 16 --num-triggered 4'
        ' --mkvt-short-curriculum --eval-final-task --epochs 11 --stage-tail 2'
        ' --stage-gate 1 --train-examples 2 --val-examples 2 --batch-size 2')


def test_short_curriculum_exact_resume_across_transitions(tmp_path):
    data=short_task(tmp_path)
    extra='--dropout .1 --grad-checkpoint --lr-decay cosine --lr-min-frac .1'
    full=run(ROOT,PREFIX,data,extra,tmp_path/'full',stop=11)
    first=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=5)
    assert first['loop']['cur'][:2]==(4,0)  # First retrieval stage completed its two-epoch cap.
    middle=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=9)
    assert middle['loop']['cur'][:2]==(6,0)  # Final-task loader is checkpointed before its first epoch.
    resumed=run(ROOT,PREFIX,data,extra,tmp_path/'resume',stop=11)
    exact(scientific_state(full),scientific_state(resumed))


@pytest.mark.parametrize('trainer',['tx'],indirect=True)
@pytest.mark.parametrize('early',[False,True])
def test_gated_early_progress_and_durable_stage_diagnostics(trainer,tmp_path,early):
    _,launch,cloud,dest=trainer
    flags=shlex.split(short_task(tmp_path)+(' --stage-gate 0' if early else ''))
    with pytest.raises(SystemExit):
        launch(*flags,'--exit-after-epoch','9')
    launch(*flags)
    history=[r for r in cloud.rows if 'epoch' in r]
    expected=list(range(7))+[6]*4 if early else [0,1,2,3,3,4,4,5,5,6,6]
    assert [r['train/stage'] for r in history]==expected
    assert [r['train/stage_context'] for r in history[:4]]==[256,512,1024,128]
    assert all('val_target/exact' in r for r in history)
    assert len(history)==11 and torch.load(dest/'check.resume.pt',weights_only=False)['done']


def test_short_curriculum_validation_and_resume_guards():
    cfg=DataConfig(task='lm_vt',context_length=1024,num_pairs=16,num_triggered=4,
                   chain_length=1,key_length=3,value_length=2,alias_query='name')
    for bad in (replace(cfg,context_length=128),replace(cfg,num_triggered=1),replace(cfg,key_length=2)):
        with pytest.raises(ValueError): Curriculum.for_mkvt_short(bad,150,5,50,.9)
    with pytest.raises(ValueError): Curriculum.for_mkvt_short(cfg,20,5,50,.9)
    with pytest.raises(ValueError): Curriculum.for_mkvt_short(cfg,150,0,50,.9)
    args=SimpleNamespace(mkvt_short_curriculum=True,epochs=150,language_stage_epochs=5,
        stage_tail=50,stage_gate=.9,stage_schedule='gated',context_length='1024',num_pairs='16',
        num_triggered='4',seed=0,stop_at_exact=0,query_predictability=1,trigger_token='a',
        fresh_data=True,train_examples=8192,lm_min_doc_chars=1024,lm_split_docs=True,
        text_path='fixture.txt',eval_final_task=True)
    validate_mkvt_curriculum_resume(args,{'args':vars(args).copy()})
    for key,value in [('mkvt_short_curriculum',False),('epochs',151),('stage_tail',40),
                      ('stage_gate',.8),('language_stage_epochs',4),('num_pairs','24')]:
        with pytest.raises(ValueError,match='resume checkpoint'):
            validate_mkvt_curriculum_resume(args,{'args':{**vars(args),key:value}})
