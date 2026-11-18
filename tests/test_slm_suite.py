import copy
import json

import pytest

from needle_task.slm.suite import matched_models, build_suite, validate_evaluations
from needle_task.slm.models import parameter_count, state_budget
from needle_task.slm.prepare import RULER_TASKS, RULER_METRICS
from test_slm_train import run_config, ssa_policy


def settings():
    return dict(transformer_dropout=0., ssa_reader=dict(dropout=0., chunk_size=8,
        window_chunks=1, ste_temp=1., score_norm=False, rope_theta=10000.),
        ssa_scorer=dict(dim=640, layers=2, age_gain=0., pos_feats=False))


def evaluations():
    return [dict(kind='task', protocol={'task':task,'load':'explicit fixture'}, data='eval/'+task,
                 metric=RULER_METRICS[task], max_new_tokens=10, context_limit=4096,
                 skip_special_tokens=True, generation_length='fixed') for task in RULER_TASKS]


def test_matching_respects_both_actual_parameters_and_minimal_state():
    models = matched_models(settings())
    target = state_budget(models['hola'],context=2048)['bytes']
    for name,cfg in models.items():
        assert abs(parameter_count(cfg)['total']-400_000_000) < 300_000
        if name!='transformer':
            assert abs(state_budget(cfg,context=2048)['bytes']/target-1) < .003
    assert models['ssa']['reader']['mem_chunks']==71


def test_missing_grids_and_partial_ruler_are_rejected():
    with pytest.raises(ValueError,match='grid'):
        validate_evaluations([])
    with pytest.raises(ValueError,match='13'):
        validate_evaluations(evaluations()[:-1],full_ruler=True)
    rows=evaluations(); rows[0]['protocol']['load']=None
    with pytest.raises(ValueError,match='unresolved'):
        validate_evaluations(rows)
    rows=evaluations(); rows[0]['metric']='mkvt_answer_exact'
    with pytest.raises(ValueError,match='generation'):
        validate_evaluations(rows)


def test_full_suite_has_four_pretrains_and_independent_family_initializations(tmp_path):
    models=matched_models(settings()); pre=run_config(tmp_path)
    del pre['model']; pre.update(context=2048,total_tokens=15_000_000_000,
                                 global_batch_tokens=524288,ssa_training=ssa_policy())
    families={}
    for family,metric in [('mkvt','mkvt_answer_exact'),('mqar','mqar_query_accuracy'),
                          ('khop','khop_whole_sequence_exact'),('ruler',None)]:
        cfg=copy.deepcopy(pre); cfg.update(total_tokens=None,max_steps=10,context=4096,
                                           data='train/'+family,protocol={'load':4})
        ev=evaluations() if family=='ruler' else [dict(evaluations()[0],metric=metric,
            protocol={'load':4},generation_length='reference_length' if family!='mqar' else 'fixed')]
        families[family]=[dict(name='load4_ctx4096',config=cfg,evaluations=ev)]
    pre_evals=evaluations()+[dict(kind='loss',protocol={'split':'validation'},corpus='val',batch_rows=2,context=2048)]
    pre_evals += [families[k][0]['evaluations'][0] for k in ('mkvt','mqar','khop')]
    spec=dict(models=models,pretrain=pre,pretrain_evaluations=pre_evals,finetune_seed=19,
              finetune_families=families,output_root=str(tmp_path/'runs'),nproc_per_node=2,device='cuda')
    rows=build_suite(spec,tmp_path/'generated')
    assert len(rows)==20
    assert sum(row['init_checkpoint'] is None for row in rows)==4
    for row in rows:
        cfg=json.loads(open(row['config']).read())
        if row['init_checkpoint']:
            assert cfg['seed']==19 and cfg['total_tokens'] is None and cfg['max_steps']==10
            assert row['init_checkpoint'].endswith(cfg['model']['architecture']+'/latest.pt')
    assert (tmp_path/'generated/manifest.json').exists()
    assert not (tmp_path/'runs').exists()  # preparing never starts training
