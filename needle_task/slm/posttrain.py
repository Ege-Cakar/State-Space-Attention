"""Build explicit post-training runs from completed, hash-pinned pretrained parents."""
import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
from needle_task.slm.shared_locks import lock_path
from .window_transfer import PROFILE, transfer_window, normalize_transfer
import re
import shlex
import sys

import torch

from .config import fingerprint
from .continuation import is_continuation, validate_parent as validate_continuation_parent
from .staged_refinement import is_refinement
from .scorer_refinement import is_refinement as is_scorer_refinement  # Sep 25 frozen-reader runs
from . import scorer_retrofit
from .data import ExampleCorpus, TokenCorpus, atomic_json, file_hash
from .evaluate import _records
from .suite import FAMILY_METRICS, RULER_METRICS, RULER_TASKS, evaluation_options, validate_evaluations
from .train import validate_run


def _tokenizer(provenance):
    value = provenance.get('tokenizer')
    if 'embedding_tokenizer' in provenance:
        if provenance.get('encoding_contract') != 'native-id-identity-v1':
            raise ValueError('Unknown embedding encoding contract')
        value = provenance['embedding_tokenizer']
    if isinstance(value, str):
        value = {'name': value, 'revision': provenance.get('tokenizer_revision')}
    if not isinstance(value, dict) or not value.get('name') or not value.get('revision'):
        raise ValueError('Explicit tokenizer identity is required')
    return value['name'], value['revision']


def _parent(spec):
    if (set(spec) not in ({'path', 'sha256'}, {'path', 'sha256', 'stage'})
            or spec.get('stage', 'pretrain') not in ('pretrain', 'finetune')):
        raise ValueError('Parent requires path, expected sha256, and optional explicit stage')
    path = Path(spec['path']).expanduser().resolve()
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != spec['sha256']:
            raise ValueError(f'Parent hash mismatch: {path}')
        f.seek(0)
        ck = torch.load(f, map_location='cpu', weights_only=False)
    cfg = ck['config']
    stage = spec.get('stage', 'pretrain')
    if stage == 'finetune':
        validate_continuation_parent(ck)
    elif (cfg['stage'] != 'pretrain' or ck['step'] != ck['total_steps']
            or ck['tokens'] != cfg['total_tokens']):
        raise ValueError('Post-training requires a completed pretraining parent')
    return dict(path=str(path), sha256=digest, step=ck['step'], tokens=ck['tokens'],
                identity=ck['identity'], config_identity=fingerprint(cfg), model=cfg['model'], stage=stage, context=cfg['context'],
                tokenizer=_tokenizer(ck['provenance']['corpus_manifest']['provenance']),
                **({'attention_window_policy': PROFILE} if cfg.get('protocol', {}).get('attention_window_policy') == PROFILE else {}))


def run_config(config, parent):
    """A run's config: its settings plus the parent's model, adapted to the run's context and window."""
    cfg = dict(copy.deepcopy(config), stage='finetune')
    if 'learned_eviction' not in cfg['protocol']:  # that chain declares its model: the parent's reader plus eviction gates
        cfg['model'] = copy.deepcopy(parent['model'])
    if scorer_retrofit.is_retrofit(cfg):  # the SSA model that reads with the Transformer parent's weights
        cfg['model'] = scorer_retrofit.model_config(parent['model'], cfg['protocol'][scorer_retrofit.KEY], cfg['context'])
    if (is_continuation(cfg) or is_refinement(cfg) or is_scorer_refinement(cfg)
            or scorer_retrofit.is_retrofit(cfg)) != (parent['stage'] == 'finetune'):
        raise ValueError('Continuation protocol requires an explicitly declared fine-tune parent')
    reader = cfg['model']['reader']
    if cfg['protocol'].get('attention_window_policy') == PROFILE:
        reader['attention_window'] = transfer_window(parent)
    if cfg['protocol'].get('attention_window_policy') == 'match_pretraining_context':
        if cfg['model']['architecture'] != 'transformer':
            raise ValueError('Native attention-window controls require a Transformer')
        window = (parent['context'] if parent['stage'] == 'pretrain'
                  else reader.get('attention_window', 0))
        if (type(window) is not int or window <= 0
                or reader.get('attention_window', 0) not in (0, window)):
            raise ValueError('Parent attention window conflicts with its training context')
        reader['attention_window'] = window
    cap = 'max_seq_len' if 'max_seq_len' in reader else 'max_position_embeddings'
    reader[cap] = cfg['context']
    if 'slot_bias_ablation' in cfg['protocol']:
        if reader.get('seg_bias') is not True:raise ValueError('Bias-off replay requires a bias-on parent')
        reader['seg_bias']=False
    if 'rebuttal_ablation' in cfg['protocol']:
        from .rebuttal_ablation import apply_model
        apply_model(cfg)
    return cfg


def _splits(corpus):
    provenance = corpus.manifest['provenance']
    if provenance.get('format') != 'supervised-mixture':
        return {provenance.get('split')}
    splits = set()
    for source in provenance['sources']:
        child = ExampleCorpus(source['path'], verify=True)
        if child.identity != source['identity']:
            raise ValueError('Mixture source identity changed')
        splits.update(_splits(child))
    return splits


def _examples(corpus):
    return {hashlib.sha256(corpus.tokens[a:b].tobytes()).hexdigest()
            for a,b in zip(corpus.offsets[:-1],corpus.offsets[1:])}


def _exposure(corpus, cfg):
    from .matched_continuation import schedule_fraction
    records = _records(corpus)
    tasks = [row.get('task') for row in records]
    if any(not isinstance(task, str) or not task for task in tasks):
        raise ValueError('Post-training records require explicit task names')
    targets = [int((corpus.labels[a+1:b] != -100).sum())
               for a,b in zip(corpus.offsets[:-1],corpus.offsets[1:])]
    batch = cfg['global_batch_tokens']//cfg['context']
    total = batch*cfg['max_steps']; soft = batch*int(cfg['max_steps']*schedule_fraction(cfg))
    def counts(start, end):
        whole, extra = divmod(end-start, len(tasks))
        examples, labels = Counter(), Counter()
        for i in range(len(tasks)):
            j = (start+i)%len(tasks); n = whole+(i<extra)
            examples[tasks[j]] += n; labels[tasks[j]] += n*targets[j]
        return {'examples':dict(examples), 'supervised_tokens':dict(labels)}
    exposure = dict(identity=corpus.identity, tasks=dict(Counter(tasks)),
        scheduled_examples=total, soft=counts(0,soft), hard=counts(soft,total),
        loss_weighting=cfg['protocol'].get('loss_reduction', 'global_supervised_token_mean'), order='stored_cyclic')
    declared = (cfg['protocol']['tasks'] if cfg['family']=='multitask' else
                cfg['protocol'].get('tasks',RULER_TASKS) if cfg['family']=='ruler' else [cfg['family']])
    if set(tasks) != set(declared):
        raise ValueError('Training task coverage differs from the explicit protocol')
    if not set(tasks) <= (FAMILY_METRICS | RULER_METRICS).keys():
        raise ValueError('No supported evaluation metric for a declared task')
    if any(exposure['soft']['examples'].get(t,0)+exposure['hard']['examples'].get(t,0)==0 for t in declared):
        raise ValueError('Training budget never visits a declared task')
    weights = cfg['protocol'].get('task_example_weights')
    if weights is not None:
        if (not isinstance(weights,dict) or set(weights)!=set(declared)
                or any(type(w) is not int or w<1 for w in weights.values())):
            raise ValueError('Task example weights require a positive integer for every declared task')
        scheduled = {t:exposure['soft']['examples'][t]+exposure['hard']['examples'][t] for t in declared}
        for actual in (exposure['tasks'],scheduled):
            if any(actual[t]*sum(weights.values()) != weights[t]*sum(actual.values()) for t in declared):
                raise ValueError('Prepared or scheduled example weights differ from the declared mixture')
        exposure['task_example_weights'] = dict(weights)
    return exposure


def _evaluation(data, ev):
    task = ev['protocol'].get('task')
    if ev['metric'] != (FAMILY_METRICS | RULER_METRICS).get(task):
        raise ValueError('Evaluation metric does not match its declared task')
    records = _records(data)
    if {r.get('task') for r in records} != {task}:
        raise ValueError('Evaluation corpus must contain its declared task only')
    for row,a,b in zip(records,data.offsets[:-1],data.offsets[1:]):
        a,b = int(a),int(b); labels = data.labels[a:b].tolist()
        if task=='mqar':
            query = row.get('query_indices')
            if (not isinstance(query,list) or not query or any(type(i) is not int for i in query)
                    or len(set(query))!=len(query)
                    or any(not 0<i<len(labels) or labels[i]==-100 for i in query)):
                raise ValueError('MQAR requires valid supervised query_indices')
            length = b-a
        else:
            prompt = row.get('prompt_length')
            if type(prompt) is not int or not 0<prompt<len(labels):
                raise ValueError('Evaluation needs a valid prompt_length')
            if task in FAMILY_METRICS:
                targets = [i for i,label in enumerate(labels) if label!=-100]
                if targets!=list(range(prompt,len(labels))) or len(targets)>ev['max_new_tokens']:
                    raise ValueError('Exact generation requires a suffix fitting max_new_tokens')
                length = prompt+len(targets)
            else:
                answers = row.get('outputs')
                if not isinstance(answers,list) or not answers or any(not isinstance(s,str) or not s for s in answers):
                    raise ValueError('RULER requires nonempty output references')
                length = prompt+ev['max_new_tokens']
        if ev['context_limit']<2 or length>ev['context_limit']:
            raise ValueError('Evaluation exceeds context; truncation is forbidden')
    return task


def _plans(spec):
    if set(spec) != {'parents','runs','output_root','nproc_per_node','device'}:
        raise ValueError('Post-training spec requires parents, runs, output_root, nproc_per_node, device')
    if not spec['parents'] or not spec['runs'] or type(spec['nproc_per_node']) is not int or spec['nproc_per_node']<1:
        raise ValueError('Explicit parents, runs and positive process count are required')
    if spec['device'] not in ('cpu','cuda') or not spec['output_root']:
        raise ValueError('Explicit device and output root are required')
    parents = {name:_parent(parent) for name,parent in spec['parents'].items()}
    root = Path(spec['output_root']).expanduser().resolve()
    entries = []; names = set()
    for cell in spec['runs']:
        if set(cell) != {'name','parent','config','evaluations'}:
            raise ValueError('Each run requires name, parent, config and evaluations')
        name = cell['name']
        if not isinstance(name,str) or not re.fullmatch(r'[a-zA-Z0-9_-]+',name) or name in names:
            raise ValueError('Run names must be unique safe path components')
        names.add(name); parent = parents[cell['parent']]
        if ('model' in cell['config']) != ('learned_eviction' in cell['config']['protocol']) or 'stage' in cell['config']:
            raise ValueError('Model and stage are inherited from the pretrained parent')
        cfg = run_config(cell['config'], parent); reader = cfg['model']['reader']
        validate_run(cfg)
        if cfg['family'] not in (*FAMILY_METRICS,'ruler','multitask'):
            raise ValueError('Post-training requires a supervised task family')
        corpus = ExampleCorpus(cfg['data'], verify=True)
        if _splits(corpus) != {'train'}:
            raise ValueError('Post-training data must contain only explicitly declared train splits')
        if _tokenizer(corpus.manifest['provenance']) != parent['tokenizer']:
            raise ValueError('Training tokenizer differs from parent; atomic-ID remapping needs an explicit encoding contract')
        if corpus.manifest['vocab_size'] != reader['vocab_size']:
            raise ValueError('Training vocabulary differs from parent')
        if int((corpus.offsets[1:]-corpus.offsets[:-1]).max()) > cfg['context']:
            raise ValueError('Training examples exceed context; truncation is forbidden')
        training = _exposure(corpus,cfg); train_examples = _examples(corpus)
        validate_evaluations(cell['evaluations'], full_ruler=(cfg['family']=='ruler'
            and 'tasks' not in cfg['protocol']))
        seen = set(); evaluations = []
        for ev in cell['evaluations']:
            path = ev['corpus'] if ev['kind']=='loss' else ev['data']
            data = (TokenCorpus if ev['kind']=='loss' else ExampleCorpus)(path,verify=True)
            if not _splits(data) <= {'validation','test'}:
                raise ValueError('Evaluation requires an explicit validation or test split')
            if _tokenizer(data.manifest['provenance']) != parent['tokenizer']:
                raise ValueError('Evaluation tokenizer differs from parent')
            if data.manifest['vocab_size'] != reader['vocab_size']:
                raise ValueError('Evaluation vocabulary differs from parent')
            if ev['kind']=='task':
                task = _evaluation(data,ev)
                if train_examples & _examples(data):
                    raise ValueError('Exact encoded examples overlap between training and evaluation')
                seen.add(task)
            elif ev['context']<2:
                raise ValueError('Language evaluation requires context >= 2')
            evaluations.append(dict(spec=ev, identity=data.identity))
        if not set(training['tasks']) <= seen:
            raise ValueError('Every trained task requires a separate held-out evaluation')
        out = root/name
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'Post-training output is already populated: {out}')
        entries.append(dict(name=name, parent=parent, run_config=cfg, config_identity=fingerprint(cfg),
                            output=str(out), training_data=training, evaluations=evaluations))
    return entries


def verify_plan(path, name=None):
    manifest = json.loads(Path(path).read_text())
    if name is not None and name not in {r['name'] for r in manifest['runs']}:
        raise ValueError('Unknown post-training run')
    for entry in manifest['runs']:
        if name is not None and entry['name']!=name:
            continue
        cfg = json.loads(Path(entry['config']).read_text())
        if fingerprint(cfg) != entry['config_identity']:
            raise ValueError('Generated run config changed')
        if file_hash(entry['parent']['path']) != entry['parent']['sha256']:
            raise ValueError('Parent hash changed')
        if ExampleCorpus(cfg['data'],verify=True).identity != entry['training_data']['identity']:
            raise ValueError('Training corpus changed')
        for ev in entry['evaluations']:
            spec = ev['spec']; cls = TokenCorpus if spec['kind']=='loss' else ExampleCorpus
            if cls(spec.get('data',spec.get('corpus')),verify=True).identity != ev['identity']:
                raise ValueError('Evaluation corpus changed')
    return manifest


def build_posttraining(spec, destination):
    entries = _plans(spec)  # Validate every run before creating any output.
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Plan output must be empty')
    destination.mkdir(parents=True,exist_ok=True)
    commands = []; manifest = str(destination/'manifest.json')
    for entry in entries:
        config = destination/(entry['name']+'.json'); atomic_json(config,entry.pop('run_config'))
        entry['config'] = str(config)
        entry['train_command'] = shlex.join(['torchrun','--standalone',f'--nproc_per_node={spec["nproc_per_node"]}',
            '-m','needle_task.slm.posttrain','run','--manifest',manifest,'--name',entry['name']])
        evals = []
        for i,row in enumerate(entry['evaluations']):
            ev = row['spec']; result = str(Path(entry['output'])/f'evaluation-{i:03d}.json')
            cmd = ['python','-m','needle_task.slm.evaluate',ev['kind'],'--checkpoint',
                   str(Path(entry['output'])/'latest.pt'),'--device',spec['device'],'--output',result]
            for k,v in evaluation_options(ev).items():
                flag = '--'+k.replace('_','-')
                cmd += [flag if v else '--no-'+k.replace('_','-')] if isinstance(v,bool) else [flag,str(v)]
            row['output'] = result; row['argv'] = cmd[3:]
            evals.append(shlex.join(['python','-m','needle_task.slm.posttrain','evaluate',
                '--manifest',manifest,'--name',entry['name'],'--index',str(i),'--output',result]))
        entry['evaluation_commands'] = evals
        commands.extend([entry['train_command'],*evals])
    atomic_json(destination/'manifest.json',dict(spec=spec,identity=fingerprint(spec),runs=entries))
    (destination/'commands.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n\n'+'\n'.join(commands)+'\n')
    return entries


@contextmanager
def _run_lock(output):
    # Rank zero owns the allocation; torchrun terminates peers if it cannot enter.
    if int(os.environ.get('RANK','0')) != 0:
        yield
        return
    output = Path(output)
    operations = output.parent/'operations'/output.name
    operations.mkdir(parents=True,exist_ok=True)
    with lock_path(operations/'allocation.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another allocation already owns this run directory')
        yield


WRAPPERS = ('evaluate_with_hops', 'evaluate_with_hops_generate', 'evaluate_cued', 'evaluate_cued_generate',
            'evaluate_memory', 'evaluate_memory_generate')  # per-component sidecars around the same evaluation


def evaluation_output(entry, index, step='final'):
    """Final results keep the planned path and intermediate readouts sit beside them. Parent readouts go to a
    sibling directory: they can run before the stage trains, whose run directory must start empty."""
    planned = Path(entry['evaluations'][index]['output'])
    if step == 'final': return planned
    if step == 'parent': return planned.parent.with_name(planned.parent.name+'-parent')/(planned.stem+'-parent'+planned.suffix)
    return planned.with_name(planned.stem+f'-step{step:08d}'+planned.suffix)


def evaluation_argv(entry, index, output, step='final'):
    """The planned evaluation of one checkpoint: the parent, a retained step, or the final model."""
    cfg = json.loads(Path(entry['config']).read_text()); ev = entry['evaluations'][index]
    if step not in ('final', 'parent') and (type(step) is not int or not 0 < step <= cfg['max_steps']):
        raise ValueError('Evaluation step must be final, parent or a completed update count')
    if Path(output) != evaluation_output(entry, index, step):
        raise ValueError('Evaluation output differs from plan')
    # Recorded argv carry no strategy: they ran full-prefix recomputation, not the CLI default auto.
    argv = list(ev['argv']) if '--generation-strategy' in ev['argv'] or ev['argv'][0] == 'loss' else ev['argv']+[
        '--generation-strategy','full_prefix_recompute']
    checkpoint = (Path(entry['output'])/'latest.pt' if step == 'final' else Path(entry['parent']['path'])
                  if step == 'parent' else Path(entry['output'])/f'step-{step:08d}.pt')
    argv[argv.index('--checkpoint')+1] = str(checkpoint); argv[argv.index('--output')+1] = str(output)
    if step == 'parent':
        return argv+['--expected-config-identity',entry['parent']['config_identity'],
            '--expected-step',str(entry['parent']['step']),'--expected-data-identity',ev['identity']]
    return argv+['--expected-config-identity',entry['config_identity'],
        '--expected-step',str(cfg['max_steps'] if step == 'final' else step),'--expected-data-identity',ev['identity'],
        '--expected-parent-sha256',entry['parent']['sha256'],
        '--expected-training-corpus-identity',entry['training_data']['identity']]


def retention_policy(entry, retain_every):
    """I/O-only checkpoint retention (train.py --io-policy); written for this source at launch."""
    from .train import source_identity
    cfg = json.loads(Path(entry['config']).read_text())
    path = Path(entry['output']).parent/'operations'/entry['name']/'io-policy.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, dict(checkpoint_every=cfg['checkpoint_every'], metrics_every=5, retain_every=retain_every,
        output=entry['output'], config_identity=entry['config_identity'],
        source_sha256=fingerprint(source_identity()), previous_source=None))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    build = sub.add_parser('build'); build.add_argument('--spec',required=True); build.add_argument('--output',required=True)
    verify = sub.add_parser('verify'); verify.add_argument('--manifest',required=True)
    run = sub.add_parser('run'); run.add_argument('--manifest',required=True); run.add_argument('--name',required=True)
    run.add_argument('--resume',action='store_true')
    run.add_argument('--retain-every',type=int,help='Keep step checkpoints only at multiples of N (and the end)')
    run.add_argument('--stop-after',type=int,help='Stop after this update, a success (the schedules stay those of the full run)')
    evaluate = sub.add_parser('evaluate'); evaluate.add_argument('--manifest',required=True); evaluate.add_argument('--name',required=True)
    evaluate.add_argument('--index',type=int,required=True); evaluate.add_argument('--output',required=True)
    evaluate.add_argument('--step',default='final',type=lambda v: v if v in ('final','parent') else int(v),
                          help='final (default), parent, or a retained update count')
    evaluate.add_argument('--wrapper',choices=WRAPPERS,help='Also write a per-component sidecar')
    evaluate.add_argument('--sidecar'); evaluate.add_argument('--null-id',type=int)
    args = parser.parse_args()
    if args.command=='build':
        result = build_posttraining(json.loads(Path(args.spec).read_text()),args.output)
        print(json.dumps({'runs':len(result),'manifest':str(Path(args.output)/'manifest.json')}))
    elif args.command=='verify':
        print(json.dumps({'verified_runs':len(verify_plan(args.manifest)['runs'])}))
    else:
        manifest = verify_plan(args.manifest,args.name)
        entry = next(r for r in manifest['runs'] if r['name']==args.name)
        if args.command=='run':
            from .train import main as train_main
            cmd = ['--config',entry['config'],'--output',entry['output'],'--device',manifest['spec']['device'],
                   '--expected-config-identity',entry['config_identity'],
                   '--expected-corpus-identity',entry['training_data']['identity'],
                   '--expected-parent-sha256',entry['parent']['sha256']]
            cmd += ['--resume'] if args.resume else ['--init-checkpoint',entry['parent']['path']]
            if args.retain_every is not None:
                # Rank zero writes before joining the process group, so peers read a complete policy.
                policy = Path(entry['output']).parent/'operations'/entry['name']/'io-policy.json'
                if int(os.environ.get('RANK','0')) == 0:
                    retention_policy(entry, args.retain_every)
                cmd += ['--io-policy',str(policy)]
            if args.stop_after is not None: cmd += ['--stop-after',str(args.stop_after)]
            with _run_lock(entry['output']):
                try:
                    train_main(cmd)
                except SystemExit as stopped:  # the trainer exits 75 when it stops early; a planned stop is a success
                    step = torch.load(Path(entry['output'])/'latest.pt',map_location='cpu',weights_only=False,mmap=True)['step']
                    if stopped.code != 75 or args.stop_after is None or step != args.stop_after:
                        raise
        else:
            from .evaluate import main as evaluate_main
            if not 0<=args.index<len(entry['evaluations']):
                raise ValueError('Invalid evaluation index')
            argv = evaluation_argv(entry,args.index,args.output,args.step)
            if args.wrapper is None:
                return evaluate_main(argv)
            spec = entry['evaluations'][args.index]['spec']
            if args.sidecar is None or spec['kind'] != 'task':
                raise ValueError('A sidecar wrapper needs --sidecar and a task evaluation')
            sys.argv = [args.wrapper,'--sidecar',args.sidecar,*(['--null-id',str(args.null_id)] if args.null_id is not None else []),
                        '--data',spec['data'],'--',*argv]
            importlib.import_module('needle_task.slm.'+args.wrapper).main()


if __name__=='__main__':
    main()
