"""Post-training plans must preserve parents, splits, and explicit run settings."""
import copy
import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from needle_task.slm.data import ExampleCorpus, file_hash, write_corpus
from needle_task.slm.prepare import prepare_supervised_jsonl
from needle_task.slm.train import train
from test_slm_train import run_config


def corpus(path, split, tasks, start):
    source = path.with_suffix('.jsonl')
    source.write_text(''.join(json.dumps(dict(task=task, input_ids=[start+i, 2, 3],
        labels=[-100, -100, 3]))+'\n' for i,task in enumerate(tasks)))
    prepare_supervised_jsonl(source, path, format='tokens', tokenizer_name='fixture',
        tokenizer_revision='v1', split=split, vocab_size=32)
    return str(path)


@pytest.fixture
def spec(tmp_path):
    identity = dict(name='fixture', revision='v1', vocab_size=32)
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32,
                 provenance={'tokenizer': identity})
    cfg = run_config(tmp_path)
    train(cfg, tmp_path/'parent', device='cpu')
    parent = tmp_path/'parent/latest.pt'
    ft = copy.deepcopy(cfg)
    del ft['model']; del ft['stage']
    ft.update(family='multitask', total_tokens=None, max_steps=5,
              data=corpus(tmp_path/'mixed', 'train', ['mkvt','khop'], 4),
              protocol={'tasks':['mkvt','khop']})
    evaluations = [dict(kind='task', protocol={'task':task, 'load':'fixture'},
        data=corpus(tmp_path/('eval-'+task), 'test', [task], start),
        metric=metric, max_new_tokens=1, context_limit=8,
        skip_special_tokens=False, generation_length='reference_length')
        for task,metric,start in [('mkvt','mkvt_answer_exact',10),
                                 ('khop','khop_whole_sequence_exact',11)]]
    return dict(parents={'tx8k':dict(path=str(parent),sha256=file_hash(parent))},
        runs=[dict(name='joint-tx8k',parent='tx8k',config=ft,evaluations=evaluations)],
        output_root=str(tmp_path/'outputs'), nproc_per_node=1, device='cpu')


def test_completed_finetune_parent_requires_explicit_continuation(spec, tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    first = build_posttraining(spec, tmp_path/'pilot-plan')[0]
    cfg = json.loads(Path(first['config']).read_text())
    train(cfg, first['output'], device='cpu', init_checkpoint=first['parent']['path'])
    parent = Path(first['output'])/'latest.pt'
    spec['parents']['tx8k'] = dict(path=str(parent), sha256=file_hash(parent), stage='finetune')
    spec['output_root'] = str(tmp_path/'continuations')
    cfg = spec['runs'][0]['config']
    cfg['soft_fraction'] = 0
    cfg['protocol']['initialization'] = 'completed_finetune_continuation_v1'
    row = build_posttraining(spec, tmp_path/'continuation-plan')[0]
    assert row['parent']['stage'] == 'finetune'
    assert not any(row['training_data']['soft']['examples'].values())
    assert row['training_data']['hard']['examples'] == {'mkvt':5, 'khop':5}
    cfg['soft_fraction'] = .4
    del cfg['protocol']['initialization']
    with pytest.raises(ValueError, match='[Cc]ontinuation'):
        build_posttraining(spec, tmp_path/'rejected-plan')


@pytest.mark.parametrize('reduction', ['global_supervised_token_mean', 'global_example_mean'])
def test_plan_initializes_existing_parent_without_emitting_pretraining(spec, tmp_path, reduction):
    from needle_task.slm.posttrain import build_posttraining, verify_plan
    spec['runs'][0]['config']['protocol']['loss_reduction'] = reduction
    rows = build_posttraining(spec, tmp_path/'plan')
    assert len(rows)==1 and not (tmp_path/'outputs').exists()
    row = rows[0]
    cfg = json.loads(Path(row['config']).read_text())
    assert cfg['stage']=='finetune' and cfg['family']=='multitask'
    assert row['parent']['sha256']==spec['parents']['tx8k']['sha256']
    assert row['training_data']['tasks']=={'mkvt':1,'khop':1}
    assert row['training_data']['scheduled_examples']==10
    assert row['training_data']['loss_weighting']==reduction
    assert len(row['evaluation_commands'])==2
    assert all('--output' in shlex.split(cmd) for cmd in row['evaluation_commands'])
    verify_plan(tmp_path/'plan/manifest.json')
    # Run the generated entrypoint, not a mocked command builder.
    command = shlex.split(row['train_command'])
    command[:command.index('-m')] = [sys.executable]
    subprocess.run(command, check=True, capture_output=True, text=True)
    saved = torch.load(tmp_path/'outputs/joint-tx8k/latest.pt', weights_only=False)
    assert saved['step']==5 and saved['provenance']['parent']['sha256']==row['parent']['sha256']
    assert saved['config']['model']==cfg['model']
    for command in row['evaluation_commands']:
        args = shlex.split(command); args[0]=sys.executable
        subprocess.run(args, check=True, capture_output=True, text=True)
    results=[json.loads(Path(ev['output']).read_text()) for ev in row['evaluations']]
    assert {r['metric'] for r in results}=={'mkvt_answer_exact','khop_whole_sequence_exact'}
    assert all(r['checkpoint']['step']==5 for r in results)


@pytest.mark.parametrize('problem', ['hash','unfinished','split','overlap','coverage','tokenizer'])
def test_invalid_experiments_fail_before_writing_plan(spec, tmp_path, problem):
    from needle_task.slm.posttrain import build_posttraining
    run = spec['runs'][0]
    if problem=='hash':
        spec['parents']['tx8k']['sha256']='0'*64
    elif problem=='unfinished':
        path=Path(spec['parents']['tx8k']['path'])
        ck=torch.load(path, weights_only=False); ck['step']-=1
        torch.save(ck,path); spec['parents']['tx8k']['sha256']=file_hash(path)
    elif problem=='split':
        run['evaluations'][0]['data']=run['config']['data']
    elif problem=='overlap':
        run['evaluations'][0]['data']=corpus(tmp_path/'leaked', 'test', ['mkvt'],4)
    elif problem=='coverage':
        run['evaluations'].pop()
    else:
        path=Path(run['config']['data'])/'manifest.json'
        data=json.loads(path.read_text()); data['provenance']['tokenizer']['revision']='v2'
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        build_posttraining(spec,tmp_path/'plan')
    assert not (tmp_path/'plan').exists()


def test_verify_rejects_changed_parent_or_config(spec, tmp_path):
    from needle_task.slm.posttrain import build_posttraining, verify_plan
    rows=build_posttraining(spec,tmp_path/'plan')
    path=Path(rows[0]['config']); cfg=json.loads(path.read_text()); cfg['seed']+=1
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='config'):
        verify_plan(tmp_path/'plan/manifest.json')
    path.write_text(json.dumps(dict(cfg,seed=cfg['seed']-1)))
    with Path(spec['parents']['tx8k']['path']).open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='hash'):
        verify_plan(tmp_path/'plan/manifest.json')


def test_joint_and_specialist_are_independent_children(spec, tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    specialist=copy.deepcopy(spec['runs'][0]); specialist.update(name='mkvt-tx8k')
    specialist['config'].update(family='mkvt', protocol={'load':'fixture'},
        data=corpus(tmp_path/'specialist','train',['mkvt'],6))
    specialist['evaluations']=specialist['evaluations'][:1]
    spec['runs'].append(specialist)
    rows=build_posttraining(spec,tmp_path/'plan')
    assert {r['name'] for r in rows}=={'joint-tx8k','mkvt-tx8k'}
    assert rows[0]['parent']==rows[1]['parent']
    assert rows[0]['output']!=rows[1]['output']
    assert rows[0]['training_data']['soft']=={
        'examples':{'mkvt':2,'khop':2}, 'supervised_tokens':{'mkvt':2,'khop':2}}
    assert rows[0]['training_data']['hard']=={
        'examples':{'mkvt':3,'khop':3}, 'supervised_tokens':{'mkvt':3,'khop':3}}


def test_budget_must_visit_all_joint_tasks(spec,tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    spec['runs'][0]['config']['data']=corpus(tmp_path/'too-long','train',['mkvt']*10+['khop'],4)
    with pytest.raises(ValueError,match='never visits'):
        build_posttraining(spec,tmp_path/'plan')


@pytest.mark.parametrize('problem',['metric','length','family'])
def test_protocol_failures_are_caught_before_training(spec,tmp_path,problem):
    from needle_task.slm.posttrain import build_posttraining
    run=spec['runs'][0]
    if problem=='metric':
        run['evaluations'][0].update(metric='mqar_query_accuracy',generation_length='fixed')
    elif problem=='length':
        run['evaluations'][0]['context_limit']=1
    else:
        run['config']['family']='mkvt'
    with pytest.raises(ValueError):
        build_posttraining(spec,tmp_path/'plan')


def test_generated_entrypoint_refuses_changed_config(spec,tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    row=build_posttraining(spec,tmp_path/'plan')[0]
    path=Path(row['config']);cfg=json.loads(path.read_text());cfg['seed']+=1
    path.write_text(json.dumps(cfg))
    cmd=shlex.split(row['train_command']);cmd[:cmd.index('-m')]=[sys.executable]
    result=subprocess.run(cmd,capture_output=True,text=True)
    assert result.returncode!=0 and 'config changed' in result.stderr
    assert not Path(row['output']).exists()


def test_native_mqar_can_share_a_parent_with_text_tasks(spec,tmp_path):
    from needle_task.slm.mix import merge_examples
    from needle_task.slm.posttrain import build_posttraining
    embedding=dict(name='fixture',revision='v1',vocab_size=32)
    wrapped=[]
    for split,start in [('train',20),('test',21)]:
        native=tmp_path/('native-'+split); source=native.with_suffix('.jsonl')
        source.write_text(json.dumps(dict(task='mqar',input_ids=[start,2,3],
            labels=[-100,-100,3],query_indices=[2]))+'\n')
        prepare_supervised_jsonl(source,native,format='tokens',tokenizer_name='atomic-symbols',
            tokenizer_revision='native-v1',split=split,vocab_size=32)
        out=tmp_path/('wrapped-'+split)
        sources=[spec['runs'][0]['config']['data'],str(native)] if split=='train' else [str(native)]
        merge_examples(sources,out,shuffle=False,seed=7,embedding_tokenizer=embedding,
            native_id_sources={str(native):ExampleCorpus(native).identity})
        wrapped.append(str(out))
    run=spec['runs'][0];run['config']['data']=wrapped[0]
    run['config']['protocol']['tasks'].append('mqar')
    ev=copy.deepcopy(run['evaluations'][0]);ev.update(data=wrapped[1],metric='mqar_query_accuracy',
        generation_length='fixed',protocol={'task':'mqar','load':'fixture'})
    run['evaluations'].append(ev)
    row=build_posttraining(spec,tmp_path/'plan')[0]
    cmd=shlex.split(row['train_command']);cmd[:cmd.index('-m')]=[sys.executable]
    subprocess.run(cmd,check=True,capture_output=True,text=True)
    args=shlex.split(row['evaluation_commands'][-1]);args[0]=sys.executable
    subprocess.run(args,check=True,capture_output=True,text=True)
    result=json.loads(Path(row['evaluations'][-1]['output']).read_text())
    assert result['metric']=='mqar_query_accuracy' and result['checkpoint']['step']==5


def test_full_sixteen_task_plan_requires_every_heldout_task(spec,tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    from needle_task.slm.suite import FAMILY_METRICS, RULER_METRICS
    metrics={k:FAMILY_METRICS[k] for k in ('mkvt','mqar','khop')} | RULER_METRICS;tasks=list(metrics)
    def prepare(path,split,tasks,start):
        source=path.with_suffix('.jsonl')
        source.write_text(''.join(json.dumps(dict(task=task,input_ids=[start+i,2,3],
            labels=[-100,-100,3],query_indices=[2],outputs=['fixture']))+'\n'
            for i,task in enumerate(tasks)))
        prepare_supervised_jsonl(source,path,format='tokens',tokenizer_name='fixture',
            tokenizer_revision='v1',split=split,vocab_size=32)
        return str(path)
    run=spec['runs'][0];run['config'].update(max_steps=10,
        data=prepare(tmp_path/'all','train',tasks,4),protocol={'tasks':tasks})
    run['evaluations']=[dict(kind='task',protocol={'task':task,'load':'fixture'},
        data=prepare(tmp_path/('heldout-'+task),'test',[task],25),metric=metric,
        max_new_tokens=1,context_limit=8,skip_special_tokens=False,
        generation_length='reference_length' if task in ('mkvt','khop') else 'fixed')
        for task,metric in metrics.items()]
    row=build_posttraining(spec,tmp_path/'plan')[0]
    assert len(row['training_data']['tasks'])==16 and len(row['evaluations'])==16
    run['evaluations'].pop()
    with pytest.raises(ValueError,match='Every trained task'):
        build_posttraining(spec,tmp_path/'incomplete')

    # A task specialist is independent, including an individual RULER task.
    run['config'].update(family='ruler',protocol={'tasks':['qa_2'],'load':'fixture'},
        data=prepare(tmp_path/'qa-train','train',['qa_2'],20))
    run['evaluations']=[row['evaluations'][-1]['spec']]
    specialist=build_posttraining(spec,tmp_path/'qa-specialist')[0]
    assert specialist['training_data']['tasks']=={'qa_2':1}
    assert len(specialist['evaluations'])==1


def test_generated_eval_rejects_replaced_corpus_before_loading_checkpoint(spec,tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    row=build_posttraining(spec,tmp_path/'plan')[0]
    path=Path(spec['runs'][0]['evaluations'][0]['data'])/'manifest.json'
    manifest=json.loads(path.read_text());manifest['provenance']['split']='validation'
    path.write_text(json.dumps(manifest))
    args=shlex.split(row['evaluation_commands'][0]);args[0]=sys.executable
    result=subprocess.run(args,capture_output=True,text=True)
    assert result.returncode!=0 and 'Evaluation corpus changed' in result.stderr
    assert not Path(row['evaluations'][0]['output']).exists()


def test_generated_training_refuses_duplicate_writer(spec,tmp_path):
    import fcntl
    from needle_task.slm.posttrain import build_posttraining
    row=build_posttraining(spec,tmp_path/'plan')[0]
    output=Path(row['output']);operations=output.parent/'operations'/output.name
    operations.mkdir(parents=True)
    cmd=shlex.split(row['train_command']);cmd[:cmd.index('-m')]=[sys.executable]
    with (operations/'allocation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=subprocess.run(cmd,capture_output=True,text=True)
    assert result.returncode!=0 and 'Another allocation' in result.stderr
    assert not output.exists()


@pytest.mark.parametrize('fault',[None,'source_weights','budget_weights'])
def test_declared_example_weights_match_prepared_and_scheduled_examples(spec,tmp_path,fault):
    from needle_task.slm.posttrain import build_posttraining
    cfg=spec['runs'][0]['config']
    cfg['protocol']['task_example_weights']={'mkvt':1,'khop':1}
    if fault=='source_weights':
        cfg['protocol']['task_example_weights']['mkvt']=2
    elif fault=='budget_weights':
        cfg['global_batch_tokens']=8  # Five draws cannot split equally into two tasks.
    if fault:
        with pytest.raises(ValueError,match='example weights'):
            build_posttraining(spec,tmp_path/'plan')
        assert not (tmp_path/'plan').exists()
    else:
        row=build_posttraining(spec,tmp_path/'plan')[0]
        assert row['training_data']['task_example_weights']=={'mkvt':1,'khop':1}


def test_two_process_generated_training_uses_one_allocation_lock(spec,tmp_path):
    from needle_task.slm.posttrain import build_posttraining
    spec['nproc_per_node']=2
    row=build_posttraining(spec,tmp_path/'plan')[0]
    # Rendezvous on loopback: the machine's network hostname need not accept local connections.
    cmd=shlex.split(row['train_command']);cmd[:1]=[sys.executable,'-m','torch.distributed.run','--local-addr=127.0.0.1']
    subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=40)
    saved=torch.load(Path(row['output'])/'latest.pt',weights_only=False)
    assert saved['step']==5 and len(saved['rank_states'])==2
    assert saved['provenance']['parent']['sha256']==row['parent']['sha256']


@pytest.mark.parametrize('changed', ['loss', 'data_recipe', 'world_size'])
def test_operations_rejects_cached_plan_for_a_different_recipe(spec, tmp_path, changed):
    from needle_task.slm import posttrain_operations as ops
    from needle_task.slm.posttrain import build_posttraining
    root=tmp_path/'operations'; (root/'data').mkdir(parents=True)
    (root/'data/joint-s100').symlink_to(spec['runs'][0]['config']['data'],target_is_directory=True)
    (root/'data/data_manifest.json').write_text(json.dumps({'recipe_sha256':'fixture'}))
    recipe=dict(parents={'tx8k':{'ssa_policy':None}},data_recipe_sha256='fixture',
        joint=dict(config=spec['runs'][0]['config'],task_examples={'mkvt':5,'khop':5}),
        operations={'nproc_per_node':spec['nproc_per_node'],
                    'wandb':dict(project='test',entity='test',mode='offline')})
    recipe['joint']['config']['protocol']['loss_reduction']='global_supervised_token_mean'
    spec['runs'][0].update(name='ptv1-tx8k-joint-s100',config=ops.make_config(recipe,'tx8k',root))
    entry=build_posttraining(spec,root/'plans/tx8k')[0]
    assert ops.build(root,tmp_path,'tx8k',recipe)['config_identity']==entry['config_identity']
    revised=copy.deepcopy(recipe)
    if changed=='loss': revised['joint']['config']['protocol']['loss_reduction']='global_example_mean'
    elif changed=='data_recipe': revised['data_recipe_sha256']='different'
    else: revised['operations']['nproc_per_node']=2
    with pytest.raises(ValueError,match='recipe|config'):
        ops.build(root,tmp_path,'tx8k',revised)
