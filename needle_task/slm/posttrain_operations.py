"""One-seed operations: completed parents, real CUDA preflight, fixed final scoring."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch

from .config import fingerprint
from .data import atomic_json, file_hash
from .launch import configure_kernel_cache, supervise
from .posttrain import build_posttraining, verify_plan
from .train import source_identity
from .suite import evaluation_options


def make_config(recipe, parent, root):
    root=Path(root); cfg=copy.deepcopy(recipe['joint']['config'])
    cfg.update(seed=100,data=str(root/'data/joint-s100'),ssa_training=None,
        wandb=dict(recipe['operations']['wandb'],name=f'{recipe.get("run_prefix", "ptv1")}-{parent}-joint-s100'))
    policy=recipe['parents'][parent]['ssa_policy']
    if policy:
        cfg['ssa_training']=json.loads(Path(policy).read_text())
    return cfg


def verify_phase_counts(exposure, recipe):
    for phase,fraction in [('soft',.4),('hard',.6)]:
        expected={task:round(n*fraction) for task,n in recipe['joint']['task_examples'].items()}
        if exposure[phase]['examples']!=expected:
            raise ValueError(f'Actual {phase} phase counts differ from the recipe')


def build(root, parent_root, parent, recipe):
    plan=root/'plans'/parent
    data=json.loads((root/'data/data_manifest.json').read_text())
    if data['recipe_sha256']!=recipe['data_recipe_sha256']:
        raise ValueError('Prepared data recipe changed')
    config=make_config(recipe,parent,root)
    name=f'{recipe.get("run_prefix", "ptv1")}-{parent}-joint-s100'
    if (plan/'manifest.json').exists():
        manifest=verify_plan(plan/'manifest.json')
        if manifest['spec']['nproc_per_node']!=recipe['operations']['nproc_per_node']:
            raise ValueError('Cached plan world size differs from the selected recipe')
        entry=manifest['runs'][0]
        saved=json.loads(Path(entry['config']).read_text())
        if entry['name']!=name or any(saved.get(key)!=value for key,value in config.items()):
            raise ValueError('Cached plan config differs from the selected recipe')
        verify_phase_counts(entry['training_data'],recipe)
        return entry
    checkpoint=parent_root/'runs'/parent/'latest.pt'
    # Each completed pretraining checkpoint is pinned before the plan is published.
    parent_spec=dict(path=str(checkpoint),sha256=file_hash(checkpoint))
    evaluations=[dict(kind='loss',protocol=dict(split='test',source='reserved-SlimPajama'),
        corpus=str(root/'language-test'),batch_rows=1,context=context) for context in (2048,8192)]
    evaluations.extend(ev for ev in data['evaluations'] if ev['protocol']['split']=='test')
    spec=dict(parents={parent:parent_spec},runs=[dict(name=name,parent=parent,
        config=config,evaluations=evaluations)],
        output_root=str(root/'runs'),nproc_per_node=recipe['operations']['nproc_per_node'],device='cuda')
    entry=build_posttraining(spec,plan)[0]
    verify_phase_counts(entry['training_data'],recipe)
    return entry


def evaluation_argv(entry, ev, checkpoint_kind, final_step, output):
    parent=checkpoint_kind=='parent'
    checkpoint=entry['parent']['path'] if parent else str(Path(entry['output'])/'latest.pt')
    cmd=[sys.executable,'-m','needle_task.slm.evaluate',ev['spec']['kind'],
        '--checkpoint',checkpoint,'--device','cuda','--output',str(output),
        '--expected-config-identity',entry['parent']['config_identity'] if parent else entry['config_identity'],
        '--expected-step',str(entry['parent']['step'] if parent else final_step),
        '--expected-data-identity',ev['identity']]
    for key,value in evaluation_options(ev['spec']).items():
        flag='--'+key.replace('_','-')
        cmd+=([flag if value else '--no-'+key.replace('_','-')] if isinstance(value,bool) else [flag,str(value)])
    if not parent: cmd+=['--expected-parent-sha256',entry['parent']['sha256'],
                        '--expected-training-corpus-identity',entry['training_data']['identity']]
    return cmd


def torchrun(module, args, nproc=4):
    return [sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
            f'--nproc-per-node={nproc}','--max-restarts=0','--module',module,*args]


def preflight(entry, root, parent, nproc=4):
    output=root/'preflight'/parent; output.mkdir(parents=True,exist_ok=True)
    report=output/'passed.json'
    if report.exists():
        saved=json.loads(report.read_text())
        if (saved['world_size']!=nproc or saved['production_config_identity']!=entry['config_identity'] or saved['parent_sha256']!=entry['parent']['sha256']
                or saved['source']!=source_identity() or saved['checkpoint_sha256']!=file_hash(output/'latest.pt')):
            raise ValueError('Preflight identity changed')
        return
    cfg=json.loads(Path(entry['config']).read_text())
    cfg.update(max_steps=5,checkpoint_every=1,wandb=None)
    cfg['optimizer']['warmup_steps']=1
    config=output.parent/f'{parent}.json'; atomic_json(config,cfg)
    checkpoint=output/'latest.pt'
    common=['--config',str(config),'--output',str(output),'--device','cuda',
            '--expected-config-identity',fingerprint(cfg),'--expected-parent-sha256',entry['parent']['sha256'],
            '--expected-corpus-identity',entry['training_data']['identity']]
    # Three steps cross the 2-soft/3-hard boundary before a durable resume.
    if not checkpoint.exists():
        status=subprocess.run(torchrun('needle_task.slm.train',common+['--init-checkpoint',entry['parent']['path'],
            '--stop-after','3'],nproc)).returncode
        if status==0 or not checkpoint.exists(): raise RuntimeError('Preflight did not stop at its resume boundary')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if ck['step']!=3: raise RuntimeError('Preflight interrupted before the intended resume boundary')
        del ck
    subprocess.run(torchrun('needle_task.slm.train',common+['--resume'],nproc),check=True)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if ck['step']!=5 or fingerprint(ck['config'])!=fingerprint(cfg): raise ValueError('Preflight endpoint mismatch')
    if any(not torch.isfinite(value).all() for value in ck['model'].values() if torch.is_tensor(value)):
        raise ValueError('Nonfinite preflight model')
    history=json.loads((output/'metrics.json').read_text())
    if len(history)!=5 or any(not math.isfinite(row['nll']) for row in history):
        raise ValueError('Preflight loss history is incomplete or nonfinite')
    atomic_json(report,dict(production_config_identity=entry['config_identity'],parent_sha256=entry['parent']['sha256'],
        checkpoint_sha256=file_hash(checkpoint),source=source_identity(),steps=5,resume_after_step=3,world_size=nproc,metrics=history))


def train_job(root, parent_root, parent, recipe):
    nproc=recipe['operations']['nproc_per_node']
    if type(nproc) is not int or nproc<1:
        raise ValueError('Positive integer world size required')
    if 'SLURM_GPUS_ON_NODE' in os.environ and int(os.environ['SLURM_GPUS_ON_NODE'])!=nproc:
        raise ValueError('Allocated GPUs differ from the selected world size')
    entry=build(root,parent_root,parent,recipe)
    preflight(entry,root,parent,nproc)
    output=Path(entry['output']); operations=root/'operations'/parent; operations.mkdir(parents=True,exist_ok=True)
    stop=operations/'stop.json'; os.environ['SSA_STOP_FILE']=str(stop)
    args=['run','--manifest',str(root/'plans'/parent/'manifest.json'),'--name',entry['name']]
    if (output/'latest.pt').exists(): args+=['--resume']
    status=supervise(torchrun('needle_task.slm.posttrain',args,nproc),output/'progress',stop,idle=3600,grace=1200)
    atomic_json(operations/'last_exit.json',dict(status=status,job_id=os.environ.get('SLURM_JOB_ID')))
    # Only planned wall-time stops may requeue; numerical failures are terminal.
    if (status and stop.exists() and json.loads(stop.read_text())['reason']=='SIGUSR1' and (output/'latest.pt').exists()
            and 'SLURM_JOB_ID' in os.environ):
        subprocess.run(['scontrol','requeue',os.environ['SLURM_JOB_ID']],check=True)
    if status: raise SystemExit(status)
    ck=torch.load(output/'latest.pt',map_location='cpu',weights_only=False)
    if ck['step']!=recipe['joint']['config']['max_steps']: raise ValueError('Production endpoint incomplete')
    atomic_json(operations/'completed.json',dict(step=ck['step'],run_identity=ck['identity'],config_identity=fingerprint(ck['config']),
        checkpoint_sha256=file_hash(output/'latest.pt')))


def validate_result(result, ev, checkpoint_sha256):
    spec=ev['spec']; key='corpus_identity' if spec['kind']=='loss' else 'data_identity'
    protocol_keys=('batch_rows','context') if spec['kind']=='loss' else (
        'max_new_tokens','context_limit','generation_length','skip_special_tokens')
    if (result['checkpoint']['sha256']!=checkpoint_sha256 or result[key]!=ev['identity']
            or any(result['protocol'][k]!=spec[k] for k in protocol_keys)
            or (spec['kind']=='task' and result['metric']!=spec['metric'])):
        raise ValueError('Evaluation checkpoint, corpus or protocol identity changed')
    if spec['kind']=='task':
        native = 'teacher_forced_next_token' if spec['metric']=='mqar_query_accuracy' else 'full_prefix_recompute'
        if 'generation_strategy' in spec or 'generation_policy' in result:
            policy = evaluation_options(spec)['generation_strategy']
            resolved = ({native} if spec['metric']=='mqar_query_accuracy' else
                        {native,'cached_verified'} if policy=='auto' else {policy})
            if result.get('generation_policy')!=policy or result.get('generation_strategy') not in resolved:
                raise ValueError('Evaluation generation strategy changed')
        elif result.get('generation_strategy',native)!=native:
            raise ValueError('Legacy evaluation requires the native generation strategy')



def evaluate_job(root, parent, recipe, kind, shard, shards):
    entry=verify_plan(root/'plans'/parent/'manifest.json')['runs'][0]
    if shards!=len(entry['evaluations']): raise ValueError('Require one evaluation cell per array task')
    expected=entry['parent']['sha256'] if kind=='parent' else json.loads((root/'operations'/parent/'completed.json').read_text())['checkpoint_sha256']
    checkpoint=Path(entry['parent']['path']) if kind=='parent' else Path(entry['output'])/'latest.pt'
    if file_hash(checkpoint)!=expected: raise ValueError('Evaluation checkpoint hash changed')
    output=root/'evaluations'/parent/kind; output.mkdir(parents=True,exist_ok=True)
    for index,ev in enumerate(entry['evaluations']):
        if index%shards!=shard: continue
        result=output/f'{index:03d}.json'
        if result.exists():
            saved=json.loads(result.read_text())
            validate_result(saved,ev,expected)
            continue
        log=output/f'{index:03d}.log'
        with log.open('w') as handle:
            subprocess.run(evaluation_argv(entry,ev,kind,recipe['joint']['config']['max_steps'],result),
                check=True,stdout=handle,stderr=subprocess.STDOUT)
        validate_result(json.loads(result.read_text()),ev,expected)
        print(json.dumps(dict(evaluated=index,kind=kind,protocol=ev['spec']['protocol'])),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','evaluate']); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--parent-root',type=Path,required=True); p.add_argument('--parent',required=True)
    p.add_argument('--kind',choices=['parent','final']); p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=4)
    p.add_argument('--recipe',type=Path,required=True)
    a=p.parse_args(); configure_kernel_cache()
    recipe=json.loads(a.recipe.read_text())
    if a.parent not in recipe['parents']: raise ValueError('Unknown parent')
    if a.mode=='train': train_job(a.root,a.parent_root,a.parent,recipe)
    else:
        if a.kind is None or not 0<=a.shard<a.shards: raise ValueError('Explicit evaluation kind and valid shard required')
        evaluate_job(a.root,a.parent,recipe,a.kind,a.shard,a.shards)


if __name__=='__main__': main()
