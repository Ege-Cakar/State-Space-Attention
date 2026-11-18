"""Actual grouped benchmark updates, hard evaluation, and complete resume state."""
import copy

import pytest
import torch

from experiments.slm.thesis_train import prepare
from needle_task import train


def specification(path, name, membership='layer'):
    return dict(schema_version=1,precision='fp32_native_bf16',benchmark_args=[
        '--task','copy','--context-length','16','--needle-length','2','--max-seq-len','32',
        '--train-examples','8','--val-examples','2','--batch-size','4','--epochs','2',
        '--n-layers','2','--d-model','16','--n-heads','2','--d-ff','24','--dropout','0',
        '--chunk-size','2','--mem-chunks','2','--window-chunks','1','--no-curriculum-evict',
        '--device','cpu','--noise-every','0','--no-progress','--generation-examples','1',
        '--save-dir',str(path),'--wandb-name',name,'--ckpt-every','1'],
        model=dict(kind='grouped_ssa',membership=membership,backbone=None,
            scorer=dict(dim=8,layers=1,age_gain=0.,position_features=False,score_norm=False,score_ema=0.)),
        training=dict(group_schedule='rotate_flush',distillation_reduction='mean',preserve_soft_bias=False,
            ssa_options=['--scorer-mode','semi','--no-cuda-graphs','--recovery-defer','1',
                '--recovery-warmup','0','--search-rows','2','--recovery-max','1','--accept-alpha','0',
                '--anneal-frac','0.5','--anneal-distill-weight','1','--anneal-soft-eval',
                '--ste-centered','--trigger-mode','rank','--evict-sample-temp','0.5']))


def run(spec):
    args,factory,training = prepare(spec)
    train.main(args=args,factory=factory,training=training)


@pytest.mark.parametrize('membership',['layer','head'])
@pytest.mark.parametrize('tiled',[False,True])
def test_grouped_full_runner_soft_recovery_and_resume(tmp_path,membership,tiled):
    full = specification(tmp_path,'full',membership)
    if tiled:
        full['execution'] = dict(replay_tile_rows=3,reader_query_tile=3,checkpoint_tiles=True)
    run(full)
    split = specification(tmp_path,'split',membership)
    if tiled:
        split['execution'] = full['execution'].copy()
    split['benchmark_args'] += ['--exit-after-epoch','1']
    with pytest.raises(SystemExit) as error:
        run(split)
    assert error.value.code == 75
    stopped = torch.load(tmp_path/'split.resume.pt',weights_only=False)
    assert 'training_state' in stopped
    run(split)
    a,b = [torch.load(tmp_path/f'{name}.pt',weights_only=False) for name in ('full','split')]
    for key,value in a['model_state_dict'].items():
        if isinstance(value,torch.Tensor):
            torch.testing.assert_close(value,b['model_state_dict'][key],atol=0,rtol=0)
        else:
            assert value == b['model_state_dict'][key]
    if tiled:
        assert a['model_state_dict']['_extra_state']['execution'] == full['execution']
        assert a['training_state']['configuration']['execution'] == full['execution']


def test_driver_rejects_conflicting_or_unselected_contracts(tmp_path):
    spec = specification(tmp_path,'bad')
    for key,value in [('precision','float32'),('schema_version',2)]:
        bad = copy.deepcopy(spec); bad[key] = value
        with pytest.raises(ValueError):
            prepare(bad)
    spec['training']['ssa_options'] += ['--lr','1']
    with pytest.raises(ValueError,match='common/model'):
        prepare(spec)


@pytest.mark.parametrize('kind,equal_length',[('grouped_ssa',True),('lalte',False)])
def test_driver_enforces_selected_lalte_only_batching(tmp_path,kind,equal_length):
    spec = specification(tmp_path,'bad-batching')
    spec['model']['kind'] = kind
    if equal_length:
        spec['benchmark_args'].append('--equal-length-batches')
    with pytest.raises(ValueError,match='laLTE only'):
        prepare(spec)


@pytest.mark.parametrize('execution',[
    {},dict(replay_tile_rows=0,reader_query_tile=3,checkpoint_tiles=True),
    dict(replay_tile_rows=None,reader_query_tile=3,checkpoint_tiles=True),
    dict(replay_tile_rows=3,reader_query_tile=True,checkpoint_tiles=True),
    dict(replay_tile_rows=3,reader_query_tile=3,checkpoint_tiles='yes')])
def test_driver_rejects_invalid_execution_limits(tmp_path,execution):
    spec = specification(tmp_path,'invalid-execution')
    spec['execution'] = execution
    with pytest.raises(ValueError):
        prepare(spec)


def test_execution_limits_are_grouped_only(tmp_path):
    spec = specification(tmp_path,'unsupported-execution')
    spec['model'] = dict(kind='attention',policy='full',capacity=None,window=0,sinks=0,tie_break='oldest')
    spec['training'] = {}
    spec['execution'] = dict(replay_tile_rows=3,reader_query_tile=3,checkpoint_tiles=True)
    with pytest.raises(ValueError,match='grouped_ssa'):
        prepare(spec)
