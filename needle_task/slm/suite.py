"""Prepare reviewed configurations and commands; never submits or starts a run."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import re
import shlex

from .config import fingerprint
from .data import atomic_json
from .models import official_config, parameter_count, solve_ff, state_budget, validate_model
from .prepare import RULER_TASKS, RULER_METRICS
from .evaluate import METRICS, EXACT_METRICS
from .train import validate_run, RUN_FIELDS
from ..ssa import SSAConfig
from ..transformer import TransformerConfig


ARCHITECTURES = ('ssa', 'transformer', 'gdn_state_matched', 'hola')
FAMILIES = ('mkvt', 'mqar', 'khop', 'ruler')
FAMILY_METRICS = dict(mkvt='mkvt_answer_exact', mqar='mqar_query_accuracy', khop='khop_whole_sequence_exact', cued_recall='cued_recall_exact', selective_memory='selective_memory_exact')


def matched_models(settings):
    """Fix 24x1024 readers, solve FF counts, and choose closest minimal SSA cache.

    Eight-wide FF alignment keeps counts close while using aligned matrix widths.
    Every local dropout/scorer/policy setting is supplied by the caller.
    """
    required = {'transformer_dropout', 'ssa_reader', 'ssa_scorer'}
    if set(settings) != required:
        raise ValueError(f'Model settings require {sorted(required)}')
    extra = settings['ssa_reader']
    keys = {'dropout','chunk_size','window_chunks','ste_temp','score_norm','rope_theta'}
    if not isinstance(extra, dict) or set(extra)!=keys or any(v is None for v in extra.values()):
        raise ValueError(f'Explicit SSA reader settings required: {sorted(keys)}')
    if settings['transformer_dropout'] is None:
        raise ValueError('Transformer dropout must be explicit')
    common = dict(vocab_size=32000, d_model=1024, n_layers=24, n_heads=4, max_seq_len=2048)
    transformer = dict(architecture='transformer', reader=asdict(TransformerConfig(
        **common, dropout=settings['transformer_dropout'], rope_theta=extra['rope_theta'])))
    ssa = dict(architecture='ssa', reader=asdict(SSAConfig(**common, **extra)),
               scorer=settings['ssa_scorer'])
    hola, gdn = official_config('hola'), official_config('gdn_state_matched')
    target_state = state_budget(hola, context=2048)['bytes']
    choices = []
    for slots in range(1, 1025):
        ssa['reader']['mem_chunks'] = slots
        choices.append((abs(state_budget(ssa, context=2048)['bytes']-target_state), slots))
    ssa['reader']['mem_chunks'] = min(choices)[1]
    return {cfg['architecture']: solve_ff(cfg, 400_000_000, multiple=8)
            for cfg in (ssa, transformer, gdn, hola)}


def evaluation_options(spec):
    options = {k:v for k,v in spec.items() if k not in ('kind','protocol')}
    if spec['kind']=='task':
        # Specs without a strategy are the recorded runs, which used full-prefix recomputation.
        strategy = options.setdefault('generation_strategy','full_prefix_recompute')
        if strategy not in ('auto','full_prefix_recompute','cached_verified'):
            raise ValueError('Unknown or unverified generation strategy')
    elif 'generation_strategy' in options:
        raise ValueError('Generation strategy applies only to task evaluation')
    return options


def validate_evaluations(rows, *, full_ruler=False):
    if not isinstance(rows, list) or not rows:
        raise ValueError('An explicit evaluation load/context grid is required')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('protocol'), dict) or not row['protocol']:
            raise ValueError('Every evaluation cell needs explicit protocol/load metadata')
        def unresolved(value):
            return value is None or (isinstance(value,dict) and any(unresolved(v) for v in value.values())) or (
                isinstance(value,list) and any(unresolved(v) for v in value))
        if unresolved(row['protocol']):
            raise ValueError('Evaluation protocol/load contains unresolved settings')
        if row.get('kind')=='loss':
            required = {'kind','protocol','corpus','batch_rows','context'}
        elif row.get('kind')=='task':
            required = {'kind','protocol','data','metric','max_new_tokens','context_limit',
                        'skip_special_tokens','generation_length'}
            if row.get('metric') not in METRICS:
                raise ValueError('Unknown evaluation metric')
            length = 'reference_length' if row['metric'] in EXACT_METRICS else 'fixed'
            if row.get('generation_length')!=length or type(row.get('skip_special_tokens')) is not bool:
                raise ValueError('Explicit generation length and decoding policy must match the metric')
            if row['metric'].startswith('ruler_'):
                task = row['protocol'].get('task')
                if task not in RULER_TASKS or RULER_METRICS[task]!=row['metric']:
                    raise ValueError('RULER evaluation must name its official task and metric')
                seen.add(task)
        else:
            raise ValueError('Evaluation kind must be loss or task')
        evaluation_options(row)
        optional = {'generation_strategy'} if row['kind']=='task' else set()
        if not required <= set(row) <= required | optional or any(value is None for value in row.values()):
            raise ValueError(f'Evaluation fields must be resolved: {sorted(required)}')
        key = 'corpus' if row['kind']=='loss' else 'data'
        if not isinstance(row[key],str) or not row[key]:
            raise ValueError('Evaluation data path must be explicit')
        if any(not isinstance(row[k],int) or row[k]<1 for k in ('batch_rows','context','max_new_tokens','context_limit') if k in row):
            raise ValueError('Evaluation lengths/batches must be positive')
    if full_ruler and seen != set(RULER_TASKS):
        raise ValueError('Full RULER evaluation requires all 13 official tasks')


def build_suite(spec, destination):
    required = {'models','pretrain','pretrain_evaluations','finetune_seed',
                'finetune_families','output_root','nproc_per_node','device'}
    if set(spec)!=required:
        raise ValueError(f'Suite fields must be {sorted(required)}')
    if set(spec['models'])!=set(ARCHITECTURES):
        raise ValueError('All four architectures are required, with GDN explicitly state_matched')
    if not isinstance(spec['finetune_seed'],int) or not isinstance(spec['nproc_per_node'],int) or spec['nproc_per_node']<1:
        raise ValueError('One explicit fine-tuning seed and process count are required')
    if spec['device'] not in ('cpu','cuda') or not spec['output_root']:
        raise ValueError('Explicit device and output_root are required')
    if spec['pretrain']['total_tokens'] != 15_000_000_000 or spec['pretrain']['context'] != 2048:
        raise ValueError('This suite requires 15B input tokens at pretraining context 2048')
    if spec['pretrain']['stage']!='pretrain' or spec['pretrain']['family']!='language':
        raise ValueError('Invalid pretraining stage/family')
    validate_evaluations(spec['pretrain_evaluations'], full_ruler=True)
    if (not any(e['kind']=='loss' for e in spec['pretrain_evaluations']) or
            not {FAMILY_METRICS[k] for k in ('mkvt','mqar','khop')} <= {e.get('metric') for e in spec['pretrain_evaluations']}):
        raise ValueError('Pretrained evaluation requires held-out language loss and all four task families')
    if set(spec['finetune_families'])!=set(FAMILIES):
        raise ValueError('Explicit grids for MKVT, MQAR, k-hop, and full RULER are required')
    plans = []; root = Path(spec['output_root']).expanduser().resolve()
    target_state = state_budget(spec['models']['hola'],context=2048)['bytes']
    for name in ARCHITECTURES:
        model = spec['models'][name]; validate_model(model)
        if model['architecture']!=name or abs(parameter_count(model)['total']-400_000_000)>1_000_000:
            raise ValueError(f'{name} must be within 1M of 400M actual parameters')
        if name == 'ssa':
            difference = abs(state_budget(model, context=2048)['bytes']-target_state)
            for change in (-1, 1):
                alternative = copy.deepcopy(model)
                alternative['reader']['mem_chunks'] += change
                if alternative['reader']['mem_chunks'] > 0 and abs(state_budget(alternative, context=2048)['bytes']-target_state) < difference:
                    raise ValueError('SSA must use the nearest supported memory size to HOLA')
        elif name!='transformer' and abs(state_budget(model,context=2048)['bytes']/target_state-1)>.01:
            raise ValueError(f'{name} deployment-state payload differs from HOLA by more than 1%')
        pre = dict(copy.deepcopy(spec['pretrain']), model=copy.deepcopy(model))
        if name!='ssa':
            pre['ssa_training'] = None
        validate_run(pre)
        parent = root/'pretrain'/name/'latest.pt'
        plans.append((f'pretrain/{name}', pre, None, spec['pretrain_evaluations']))
        for family in FAMILIES:
            grid = spec['finetune_families'][family]
            if not isinstance(grid,list) or not grid:
                raise ValueError(f'{family} requires explicit fine-tuning budgets and load/context grids')
            names = set()
            for cell in grid:
                if set(cell)!={'name','config','evaluations'} or not re.fullmatch('[a-zA-Z0-9_-]+',cell['name']):
                    raise ValueError('Grid cell needs a safe name, complete config, and evaluations')
                if cell['name'] in names:
                    raise ValueError('Duplicate grid cell name')
                names.add(cell['name'])
                ft = copy.deepcopy(cell['config']); ft.update(model=copy.deepcopy(model),
                    seed=spec['finetune_seed'], stage='finetune', family=family)
                if name!='ssa':
                    ft['ssa_training'] = None
                key = 'max_seq_len' if 'max_seq_len' in ft['model']['reader'] else 'max_position_embeddings'
                ft['model']['reader'][key] = ft['context']
                validate_run(ft); validate_evaluations(cell['evaluations'], full_ruler=family=='ruler')
                metrics = {e.get('metric') for e in cell['evaluations'] if e['kind']=='task'}
                allowed = set(RULER_METRICS.values()) if family=='ruler' else {FAMILY_METRICS[family]}
                if not metrics or not metrics <= allowed:
                    raise ValueError('Fine-tuning evaluation metric does not match its task family')
                plans.append((f'finetune/{family}/{cell["name"]}/{name}', ft, str(parent), cell['evaluations']))
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Generated configuration directory must be empty')
    destination.mkdir(parents=True, exist_ok=True)
    entries = []; commands = []
    for name, cfg, parent, evaluations in plans:
        path = destination/f'{name}.json'; path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path,cfg)
        out = root/name
        train = ['torchrun', '--standalone', f'--nproc_per_node={spec["nproc_per_node"]}', '-m', 'needle_task.slm.train',
                 '--config',str(path),'--output',str(out),'--device',spec['device']]
        if parent:
            train += ['--init-checkpoint',parent]
        evals = []
        for i, ev in enumerate(evaluations):
            cmd = ['python','-m','needle_task.slm.evaluate',ev['kind'],'--checkpoint',str(out/'latest.pt'),
                   '--device',spec['device']]
            for key,value in evaluation_options(ev).items():
                flag = '--'+key.replace('_','-')
                cmd += [flag if value else '--no-'+key.replace('_','-')] if isinstance(value,bool) else [flag,str(value)]
            evals.append(shlex.join(cmd))
        entry = dict(name=name, config=str(path), output=str(out), init_checkpoint=parent,
                     train_command=shlex.join(train), evaluation_commands=evals,
                     evaluation_grid=evaluations, parameter_count=parameter_count(cfg['model']),
                     state=state_budget(cfg['model'],context=cfg['context']))
        entries.append(entry); commands.append(entry['train_command']); commands.extend(evals)
    atomic_json(destination/'manifest.json',dict(spec=spec, identity=fingerprint(spec), runs=entries))
    (destination/'commands.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n\n'+'\n'.join(commands)+'\n')
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='command',required=True)
    m = sub.add_parser('models'); m.add_argument('--settings',required=True); m.add_argument('--output',required=True)
    b = sub.add_parser('build'); b.add_argument('--spec',required=True); b.add_argument('--output',required=True)
    a = sub.add_parser('audit'); a.add_argument('--models',required=True); a.add_argument('--context',required=True,type=int)
    args = p.parse_args()
    if args.command=='models':
        atomic_json(args.output,matched_models(json.loads(Path(args.settings).read_text())))
    elif args.command=='build':
        entries=build_suite(json.loads(Path(args.spec).read_text()),args.output)
        print(json.dumps({'runs':len(entries),'manifest':str(Path(args.output)/'manifest.json')},indent=2))
    else:
        models=json.loads(Path(args.models).read_text())
        print(json.dumps({name:dict(parameters=parameter_count(cfg),state=state_budget(cfg,context=args.context))
                          for name,cfg in models.items()},indent=2))


if __name__=='__main__':
    main()
