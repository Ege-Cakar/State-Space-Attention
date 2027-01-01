"""Run a 400M paper experiment (data, pretraining, post-training, evaluation) from configs/400m/.

python experiments/config_400m.py list
python experiments/config_400m.py show ID
python experiments/config_400m.py run ID --data-dir D --output-dir O [--wandb-mode online --wandb-project P
    --wandb-entity E] [--gpus N] [--micro-batch M] [--ruler-root R] [--hola-root H] [--tokenizer T]
    [--accept-data-mismatch] [--dry-run]
python experiments/config_400m.py run-chain ID|all --data-dir D --output-dir O [the options of run]
python experiments/config_400m.py verify-data DATA_ID --data-dir D

Data product data/NAME is written to D/NAME/. Training config ID writes O/ID/: pretraining O/ID/run/,
post-training O/ID/plan/ (manifest) and O/ID/runs/NAME/ (checkpoints), a Hugging Face reader's scorer (hf_train)
O/ID/config.json, O/ID/plan.json and O/ID/run/. A post-training config is derived at run time from its parent's
final checkpoint, O/<parent id>/..., with the library builder its config names; every pin (parent hash, reader hash,
corpus identities) is computed from those files.
run-chain runs a config after every config it depends on (see configs/400m/README.md), skipping complete ones.
SIGUSR1, SIGTERM or Ctrl-C stops run and run-chain after the running step (a trainer checkpoints first): exit 75, rerun to resume.
"""
import argparse
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the library, when run as experiments/config_400m.py
CONFIGS = ROOT/'configs'/'400m'
HEX = re.compile(r'[0-9a-f]{64}')
WANDB_KEYS = ('wandb', 'wandb_name_json', 'reference_wandb')  # logging labels, never scientific settings
EMBEDDED = ('parent_config_json', 'reference_config_json', 'reference_values')
EMBEDDED += ('start_config_json', 'stage_config_json')  # the haystack stages' starting configs


@functools.cache
def _configs():
    return {str(p.relative_to(CONFIGS).with_suffix('')): json.loads(p.read_text())
            for p in sorted(CONFIGS.rglob('*.json')) if p.parts[len(CONFIGS.parts)] not in ('suites', 'inputs')}


def ids():
    return list(_configs())


def load(id):
    return copy.deepcopy(_configs()[id])


def _input(name):
    return json.loads((CONFIGS/'inputs'/name).read_text())


def _suite(name):
    return json.loads((CONFIGS/'suites'/f'{name}.json').read_text())


def suite(name, data_dir):
    return resolve(_suite(name), data_dir)


def resolve(value, data_dir):
    """Replace every '@data:NAME/...' reference by the absolute path under the data directory."""
    if isinstance(value, dict): return {k: resolve(v, data_dir) for k, v in value.items()}
    if isinstance(value, list): return [resolve(v, data_dir) for v in value]
    if isinstance(value, str) and value.startswith('@data:'): return str(Path(data_dir).resolve()/value[6:])
    return value


def mask(value, data_dir):
    """Path-free, pin-free form: data paths -> '@data:...', sha256 pins -> '<sha256>', W&B -> '<wandb>'."""
    if isinstance(value, dict):
        return {k: '<wandb>' if k in WANDB_KEYS else mask(json.loads(v), data_dir) if k in EMBEDDED else mask(v, data_dir)
                for k, v in value.items()}
    if isinstance(value, list): return [mask(v, data_dir) for v in value]
    if isinstance(value, str) and HEX.fullmatch(value): return '<sha256>'
    if isinstance(value, str) and value.startswith('/'):
        relative = Path(value).relative_to(Path(data_dir).resolve())  # raises for a path outside the data
        return '@data:'+relative.as_posix()
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


FILLED = {'pretrain/ssa-recovery-on': ('attention_control', 'kv_dtype', 'stage_gate_source')}  # added to a recorded snapshot
SCRUBBED = ('wandb_project', 'wandb_name', 'save_dir', 'text_path')  # trainer defaults in every recovery snapshot
DROPPED = ('ssa_reference_recipe',)  # protocol entries the release removed: pointers to pruned files, read by no code
STOP_SIGNALS = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)  # ask the running step to stop (see execute)
EXIT_STOPPED = 75  # a requested stop: rerun to resume (EXIT_PREEMPTED of needle_task/resume.py)
# torchrun forwards to its workers only the signals its --signals-to-handle names (env PET_SIGNALS_TO_HANDLE): its defaults
TORCHRUN_SIGNALS = 'SIGTERM,SIGINT,SIGHUP,SIGQUIT,SIGUSR1'  # plus SIGUSR1, so one sent to torchrun reaches the trainer


def comparable(expect, id, label=None):
    """An expect snapshot in the form compared with its recorded run: the release's own edits masked.

    Masked: the study-treatment label (protocol.recipe; label() names the release's), the logging and
    path arguments of every recovery snapshot (SCRUBBED), the trainer arguments added to one recorded
    snapshot (FILLED) and removed protocol entries (DROPPED). Everything else must equal the recorded run config.
    """
    if label is None: from needle_task.slm.study_treatment import label
    scrub = lambda snapshot: snapshot.update({k: '<scrubbed>' for k in SCRUBBED if k in snapshot})
    def walk(v, key=None):
        if isinstance(v, list): return [walk(x) for x in v]
        if not isinstance(v, dict): return v
        v = {k: walk(x, k) for k, x in v.items()}
        if key == 'recovery': scrub(v)
        if key == 'reference_values': [scrub(x) for x in v['values'] if isinstance(x, dict)]  # the snapshot an ablation arm removed
        if 'study_treatment' in v and v.get('recipe') == label(v['study_treatment']): v['recipe'] = '<study-label>'
        return v
    value = walk(expect)
    for key in FILLED.get(id, ()): value['ssa_training']['recovery'].pop(key, None)
    for key in DROPPED: value['protocol'].pop(key, None)
    return value


def run_name(id):
    return id.split('/', 1)[1].replace('/', '-')


# ---- configuration derivation (pure: no checkpoints are read here) ----

def _set(cfg, dotted, value):
    *path, key = dotted.split('.')
    for part in path: cfg = cfg[part]
    cfg[key] = value


def derive(c, parent, pins, *, data_dir, wandb, reference=None):
    """The run config of post-training config c from its parent's run config (the checkpoint's config).

    pins: reader (parent reader hash), parent_corpus (parent's training corpus identity) and
    corpus(ref) (identity of a prepared corpus); reference(id): the run config of another config.
    """
    from needle_task.slm import (fresh_continuation as fresh, khop_extra_controls_20261016 as controls,
        khop_extra_frozen_20261015 as frozen, khop_frozen_replay_20261016 as replay, lr_history_match as history,
        matched_continuation as matched, reader_lr_ablation, refinement_recipe)
    from needle_task.slm.config import fingerprint
    from needle_task.slm.posttrain import run_config
    from needle_task.slm.window_transfer import PROFILE
    b, a = c['builder'], c.get('args', {})
    name = run_name(c['id']) if b == 'pilot' or parent.get('wandb') else None  # W&B display name only
    data = lambda ref: resolve(ref, data_dir)
    def tranche(ref, examples):
        return dict(kind='higher', data=data(ref), examples=examples, tasks=['khop'], task_counts={'khop': examples},
                    corpus_identity=pins['corpus'](ref))
    if b == 'pilot':
        from needle_task.slm.lm_correction_operations import corrected
        from needle_task.slm.posttrain_operations import make_config
        policy = CONFIGS/'inputs'/'ssa_task_recovery.policy.json' if a['ssa_policy'] else None
        recipe = dict(joint=dict(config=_input('pilot_recipe.json')), run_prefix='pilot', operations=dict(wandb=wandb),
                      parents={a['arm']: dict(ssa_policy=policy and str(policy))})
        cfg = corrected(make_config(recipe, a['arm'], data('@data:posttrain-v1')))
    elif b == 'refine':
        cfg = refinement_recipe.make_config(parent, data('@data:refine-allfresh'), a['arm'], baseline_lr=a['baseline_lr'],
            data_mode=a['data_mode'], reader_sha256=pins['reader'], treatment=a['treatment'])
    elif b == 'lr_history':
        stage = a['stage']; origin = parent if stage == 'mixed' else json.loads(
            parent['protocol']['lr_history_match']['reference_config_json'])
        if stage == 'mixed':
            ref = refinement_recipe.make_config(parent, data('@data:refine-allfresh'), a['arm'], baseline_lr=1e-4,
                                                data_mode='all-fresh')
        elif stage == 'original':
            ref = matched.make_higher(origin, data('@data:khop-n256'), a['arm'], pins['reader'])
        else:
            ref = fresh._config(origin, tranche('@data:khop-fresh/data/train', 28160), pins['reader'], pins['parent_corpus'])
            if name: ref['wandb']['name'] = name+'-reference'
        spec = dict(version=history.VERSION, stage=stage, source_identity=history.source_identity(),
            reference_config_json=json.dumps(ref, sort_keys=True), reference_config_identity=fingerprint(ref),
            reference_parent_config_identity=fingerprint(origin), parent_config_identity=fingerprint(parent),
            wandb_name_json=json.dumps(name))
        cfg = history._expected(ref, spec, pins['reader'])
    elif b == 'higher':
        cfg = reader_lr_ablation.make_ablation(matched.make_higher(parent, data('@data:khop-n256'), a['arm'], pins['reader']),
                                               a['reader_lr_scale'], wandb_name=name)
    elif b == 'fresh':
        cfg = fresh._config(parent, tranche('@data:khop-fresh/data/train', 28160), pins['reader'], pins['parent_corpus'])
        if name: cfg['wandb']['name'] = name
    elif b in ('extra_controls', 'extra_frozen'):
        cfg = (controls if b == 'extra_controls' else frozen)._expected(parent, tranche('@data:khop-extra880/data/train', 56320),
                                                                       pins['reader'], pins['parent_corpus'], name)
    elif b == 'frozen_replay':
        cfg = replay._expected(parent, reference(a['reference']), a['stage'], pins['reader'], pins['parent_corpus'], name)
    elif b == 'learned_eviction':  # the Transformer stage a['reference'] with eviction gates added to its model
        from needle_task.slm.learned_eviction_stages import make_config
        return make_config(reference(a['reference']), a['method'], a['eviction'], a['stage'], name)
    elif b == 'haystack':  # k-hop inside 8K inputs: the reference's recipe from the mixed-task or k-hop checkpoint, or continued
        from needle_task.slm import khop_haystack as hay
        corpus = (data(a['data']), pins['corpus'](a['data']))
        cfg = (hay._continued(parent, *corpus, name, pins['reader']) if a['start'] == 'continue' else
               hay._expected(reference(a['reference']), *corpus, name, *((parent, pins['reader']) if a['start'] == 'khop' else ())))
        hay.validate_config(cfg)
    elif b == 'scorer_retrofit':  # a fresh scorer on the frozen Transformer parent, with the recipe of a pilot derived here
        from needle_task.slm.scorer_retrofit import pilot_config
        cfg = pilot_config(chain(a['recipe'], data_dir, wandb), parent['model'], pins['reader'], a['layout'])
        cfg['wandb'] = parent['wandb'] and dict(parent['wandb'], name=name)
    elif b == 'scorer_retrofit_continue':
        from needle_task.slm.scorer_retrofit import continuation_config
        cfg = continuation_config(parent, data(a['data']))
        if name: cfg['wandb']['name'] = name
    else:
        raise ValueError('Unknown builder '+b)
    for key, value in c.get('overrides', {}).items(): _set(cfg, key, value)
    cfg['micro_batch_size'] = c['resources']['micro_batch_size']
    stage = 'pretrain' if parent['stage'] == 'pretrain' else 'finetune'
    info = dict(model=parent['model'], context=parent['context'], stage=stage,
                **({'attention_window_policy': PROFILE} if parent['protocol'].get('attention_window_policy') == PROFILE else {}))
    build = lambda cfg: run_config({k: v for k, v in cfg.items() if k not in ('model', 'stage')}, info)
    if 'ablation' not in a: return build(cfg)
    from needle_task.slm.rebuttal_ablation import make_ablation  # that config with one declared change, pinned to it
    return build(make_ablation(build(cfg), a['ablation'], name))


def pretrain_config(c, *, data_dir, wandb):
    return dict(c['config'], data=resolve(c['data'], data_dir), micro_batch_size=c['resources']['micro_batch_size'],
                wandb=dict(wandb, name=run_name(c['id'])))


def hf_config(c, *, data_dir, wandb, parent=None):
    """The run config of hf_train config c: the first stage from the recipe of a pilot derived here and the recorded
    reader settings (inputs/), the second from its parent's run config. W&B: wandb for a first stage, else the parent's."""
    from needle_task.slm import qwen_retrofit as qr
    a, name = c['args'], run_name(c['id'])
    if c['builder'] == 'qwen_retrofit':
        reader = dict(_input(a['reader']), mem_chunks=a['layout'][0], window_chunks=a['layout'][1])
        cfg = qr.pilot_config(chain(a['recipe'], data_dir), reader, a['scorer'], resolve(a['data'], data_dir), a['context'])
        cfg['wandb'] = wandb and dict(wandb, name=name)
    elif c['builder'] == 'qwen_retrofit_continue':
        cfg = qr.continuation_config(parent, resolve(a['data'], data_dir))
        cfg['wandb'] = parent['wandb'] and dict(parent['wandb'], name=name)
    else:
        raise ValueError('Unknown builder '+c['builder'])
    cfg['micro_batch_size'] = c['resources']['micro_batch_size']
    return cfg


def chain(id, data_dir, wandb=None, memo=None):
    """Derive a config from the stored pretraining configs down the DAG, with placeholder pins (tests)."""
    from needle_task.slm.config import fingerprint
    memo = {} if memo is None else memo
    if id in memo: return memo[id]
    c, wandb = load(id), wandb or dict(project=None, entity=None, mode='offline')
    if c['kind'] == 'pretrain':
        memo[id] = pretrain_config(c, data_dir=data_dir, wandb=wandb); return memo[id]
    if c['kind'] == 'hf_train':
        memo[id] = hf_config(c, data_dir=data_dir, wandb=wandb, parent=c.get('parent') and chain(c['parent'], data_dir, wandb, memo))
        return memo[id]
    parent = chain(c['parent'], data_dir, wandb, memo)
    pins = dict(reader=fingerprint(['reader', c['parent']]), parent_corpus=fingerprint(['corpus', parent['data']]),
                corpus=lambda ref: fingerprint(['corpus', resolve(ref, data_dir)]))
    memo[id] = derive(c, parent, pins, data_dir=data_dir, wandb=wandb, reference=lambda r: chain(r, data_dir, wandb, memo))
    return memo[id]


# ---- steps ----

def _checkpoint(id, output_dir):
    """The final checkpoint of training config id."""
    out = Path(output_dir).resolve()/id
    return out/'run'/'latest.pt' if load(id)['kind'] in ('pretrain', 'hf_train') else out/'runs'/run_name(id)/'latest.pt'


def _warn(c, gpus, micro_batch):
    r = c.get('resources', {})
    for label, value, recorded in (('GPU count', gpus, r.get('nproc_per_node')), ('micro-batch', micro_batch, r.get('micro_batch_size'))):
        if value is not None and value != recorded:
            print(f'WARNING: {c["id"]}: {label} {value} differs from the recorded {recorded}; '
                  'results may differ (reduction order and per-rank random streams change).', file=sys.stderr)


def _wandb(mode, project, entity):
    if mode not in ('offline', 'online', 'disabled'): raise ValueError('wandb_mode must be offline, online or disabled')
    return dict(project=project, entity=entity, mode=mode)


def plan(id, *, data_dir, output_dir, wandb_mode='offline', wandb_project=None, wandb_entity=None, gpus=None,
         micro_batch=None, ruler_root=None, hola_root=None, tokenizer=None, accept_data_mismatch=False):
    """Steps [{argv, env, cwd, writes}] for config id; writes maps a path to the text written before argv runs."""
    c, data, out = load(id), Path(data_dir).resolve(), Path(output_dir).resolve()
    env = dict(PYTHONPATH=os.pathsep.join(map(str, [ROOT, *([Path(hola_root).resolve()] if hola_root else [])])),
               WANDB_MODE=wandb_mode, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    py = [sys.executable]; need = lambda value, flag: value if value is not None else _missing(id, flag)
    step = lambda argv, writes=None, **extra: dict(argv=[str(a) for a in argv], env=dict(env, **extra), cwd=str(ROOT),
                                                  writes=writes or {})
    if c['kind'] == 'data':
        check = [step(py+[ROOT/'experiments'/'config_400m.py', 'verify-data', id, '--data-dir', data,
                          *(['--accept-data-mismatch'] if accept_data_mismatch else [])])] if 'content_digests' in c else []
        return _data_steps(c, data, step, py, ruler_root, tokenizer, need)+check
    if c['kind'] == 'eval' and 'tests' in c:
        return _decoded_eval_steps(c, data, out, step, py, tokenizer, need)
    if c['kind'] == 'eval' and 'transfer' in c:
        return [step(py+[ROOT/'experiments'/'config_400m.py', 'evaluate-transfer', id, '--index', i, '--output-dir', out], **c.get('env', {}))
                for i, result in _transfer_results(c, out) if not _transfer_written(c, out, result)]
    if c['kind'] == 'eval':
        return _eval_steps(c, data, out, step, py, tokenizer, need)
    if c['kind'] == 'hf_eval':  # in the config's Python environment (python), when it names one
        return [step(c.get('python', py)+[ROOT/'experiments'/'config_400m.py', 'evaluate-hf', id, '--index', i, '--data-dir', data,
                                          '--output-dir', out], **c.get('env', {}))
                for i, result in _hf_results(c, out) if not _hf_written(c, out, result)]
    if c['kind'] == 'diagnostic':
        return _diagnostic_steps(c, data, out, step, py, tokenizer, need)
    _warn(c, gpus, micro_batch)
    nproc = gpus or c['resources']['nproc_per_node']
    torchrun = py+['-m', 'torch.distributed.run', '--standalone', f'--nproc-per-node={nproc}', '-m']
    if c['kind'] == 'pretrain':
        cfg = pretrain_config(c, data_dir=data, wandb=_wandb(wandb_mode, wandb_project, wandb_entity))
        if micro_batch is not None: cfg['micro_batch_size'] = micro_batch
        config = out/id/'config.json'
        return [step(py+['-m', 'needle_task.slm.launch', 'supervise', '--config', config, '--output', out/id/'run',
                         '--nproc-per-node', nproc], {str(config): json.dumps(cfg, indent=2, sort_keys=True)+'\n'},
                     PET_SIGNALS_TO_HANDLE=TORCHRUN_SIGNALS)]  # supervise stops its trainer through its own stop file
    if c['kind'] == 'posttrain':
        flags = ['--data-dir', data, '--output-dir', out, '--wandb-mode', wandb_mode, '--gpus', nproc,
                 *(['--micro-batch', micro_batch] if micro_batch else []),
                 *(['--wandb-project', wandb_project] if wandb_project else []), *(['--wandb-entity', wandb_entity] if wandb_entity else [])]
        manifest, run = out/id/'plan'/'manifest.json', out/id/'runs'/run_name(id)
        retain, stop = c['resources'].get('retain_every'), c['resources'].get('stop_after')
        build = step(py+[ROOT/'experiments'/'config_400m.py', 'build', id, *flags])
        if stop and not _unfinished(id, out): return [build]  # a run that stops early would otherwise train on when resumed
        return [build,
                step(torchrun+['needle_task.slm.posttrain', 'run', '--manifest', manifest, '--name', run_name(id),
                               *(['--resume'] if (run/'latest.pt').exists() else []),
                               *(['--retain-every', retain] if retain else []), *(['--stop-after', stop] if stop else [])],
                     # the runner stops this trainer through the file (see execute), never through torchrun
                     SSA_STOP_FILE=str(out/id/'runs'/'operations'/run_name(id)/'stop.json'), PET_SIGNALS_TO_HANDLE=TORCHRUN_SIGNALS)]
    if c['kind'] == 'hf_train':
        flags = ['--data-dir', data, '--output-dir', out, '--wandb-mode', wandb_mode, *(['--micro-batch', micro_batch] if micro_batch else []),
                 *(['--wandb-project', wandb_project] if wandb_project else []), *(['--wandb-entity', wandb_entity] if wandb_entity else [])]
        train = py+['-m', 'torch.distributed.run', '--standalone', f'--nproc-per-node={nproc}', ROOT/'experiments'/'config_400m.py']
        return [step(py+[ROOT/'experiments'/'config_400m.py', 'build-hf', id, *flags]),
                step(train+['train-hf', id, '--output-dir', out, *(['--resume'] if (out/id/'run'/'latest.pt').exists() else [])],
                     SSA_STOP_FILE=str(out/id/'operations'/'stop.json'), PET_SIGNALS_TO_HANDLE=TORCHRUN_SIGNALS, **c.get('env', {}))]
    raise ValueError('Unknown config kind')


def _missing(id, flag):
    raise ValueError(f'{id} needs {flag}')


def _eval_steps(c, data, out, step, py, tokenizer, need):
    todo = [r for r in _eval_results(c, out) if not _written(c, out, *r)]  # rerunning writes only the missing results
    if 'kv_eviction' in c:  # the stage's planned evaluations under a training-free KV eviction policy (evaluate_evicted)
        return [step(py+[ROOT/'experiments'/'config_400m.py', 'evaluate-evicted', c['id'], '--index', i, '--output-dir', out,
                         *(['--null-id', _null_id(need(tokenizer, '--tokenizer'))] if sidecar else [])]) for i, _, sidecar in todo]
    if load(c['train'])['kind'] == 'pretrain':  # direct held-out loss of a pretrained model (not post-trained)
        evaluations = resolve(c['evaluations'], data)
        check = step(py+[ROOT/'experiments'/'config_400m.py', 'check-checkpoint', c['train'], '--output-dir', out])
        return ([check] if todo else [])+[
            step(py+['-m', 'needle_task.slm.evaluate', 'loss', '--checkpoint', _checkpoint(c['train'], out),
                     '--corpus', evaluations[i]['corpus'], '--batch-rows', evaluations[i]['batch_rows'],
                     '--context', evaluations[i]['context'], '--device', 'cuda', '--output', output]) for i, output, _ in todo]
    manifest, name, steps = out/c['train']/'plan'/'manifest.json', run_name(c['train']), []
    for i, output, sidecar in todo:
        argv = ['-m', 'needle_task.slm.posttrain', 'evaluate', '--manifest', manifest, '--name', name, '--index', i,
                '--output', output, '--step', c['step']]
        if sidecar:
            argv += ['--wrapper', c['sidecars'][str(i)], '--sidecar', sidecar, '--null-id', _null_id(need(tokenizer, '--tokenizer'))]
        steps.append(step(py+argv))
    return steps


def _null_id(tokenizer):
    """The token id of the k-hop null symbol '~' under the tokenizer at this path."""
    from transformers import AutoTokenizer
    from needle_task.slm.khop_data import symbol_proof
    return symbol_proof(AutoTokenizer.from_pretrained(tokenizer, local_files_only=True))['mapping']['~']


def _diagnostic_steps(c, data, out, step, py, tokenizer, need):
    """One script run on finished checkpoints: python <entry> --<flag> <path>... <args> --output O/<id>/.

    checkpoints maps a flag to a training config (its final checkpoint) or a list of them, data maps a flag to one '@data:' reference
    or a list of them, and tokenizer names the flag that takes --tokenizer. The config is complete when every file of outputs exists.
    """
    argv = [ROOT/c['entry']]
    for flag, ids in c.get('checkpoints', {}).items():  # a list repeats the flag
        argv += [x for id in (ids if isinstance(ids, list) else [ids]) for x in ('--'+flag, _checkpoint(id, out))]
    for flag, ref in c.get('data', {}).items():  # a list repeats the flag
        argv += [x for path in resolve(ref if isinstance(ref, list) else [ref], data) for x in ('--'+flag, path)]
    for flag, id in c.get('evaluations', {}).items(): argv += ['--'+flag, out/id]  # an evaluation config's result directory
    if 'tokenizer' in c: argv += ['--'+c['tokenizer'], need(tokenizer, '--tokenizer')]
    return [step(py+argv+c.get('args', [])+['--output', out/c['id']])]


def _decoded_results(c, out):
    """(test, result, per-hop sidecar) of an evaluation that decodes its own test sets (eval config with 'tests')."""
    return [(t, out/c['id']/f'{t}.json', out/c['id']/f'{t}-per-hop.json') for t in c['tests']]


def _decoded_written(c, out, test, result, sidecar):
    """Whether a result exists; SystemExit when it records another checkpoint or its sidecar scores another result."""
    if not result.exists(): return False
    from needle_task.slm.data import file_hash
    expected = dict(path=str(_checkpoint(c['train'], out).resolve()), step=load(c['train'])['expect']['max_steps'])
    found = {k: json.loads(result.read_text())['checkpoint'][k] for k in expected}
    if found != expected: raise SystemExit(f'{result} records checkpoint {found}, its config names {expected}: move it aside to rerun')
    if not (sidecar.exists() and json.loads(sidecar.read_text())['official_result_sha256'] == file_hash(result)):
        raise SystemExit(f'{sidecar} is missing or scores another result than {result}: move both aside to rerun')
    return True


def _decoded_eval_steps(c, data, out, step, py, tokenizer, need):
    """The final checkpoint of c['train'] on each test set, decoded by needle_task.slm.evaluate with c['options'] inside
    the per-hop wrapper c['wrapper'] (k-hop inside 8K inputs: each model's own decoder, as recorded)."""
    todo = [r for r in _decoded_results(c, out) if not _decoded_written(c, out, *r)]
    if not todo: return []
    from transformers import AutoTokenizer
    from needle_task.slm.khop_data import symbol_proof
    null = symbol_proof(AutoTokenizer.from_pretrained(need(tokenizer, '--tokenizer'), local_files_only=True))['mapping']['~']
    steps, final = [], load(c['train'])['expect']['max_steps']
    for test, result, sidecar in todo:
        path = resolve(c['tests'][test], data)
        steps.append(step(py+['-m', 'needle_task.slm.'+c['wrapper'], '--sidecar', sidecar, '--null-id', null, '--data', path, '--',
                              'task', '--checkpoint', _checkpoint(c['train'], out), '--data', path, '--device', 'cuda',
                              '--output', result, *c['options'], '--expected-step', final]))
    return steps


def _eval_results(c, out):
    """(index, result, sidecar or None) of every result eval config c writes."""
    if 'kv_eviction' in c:
        return [(i, out/c['id']/f'evaluation-{i:03d}.json', out/c['id']/f'evaluation-{i:03d}-per-hop.json' if str(i) in c.get('sidecars', {})
                 else None) for i in c['indices']]
    if load(c['train'])['kind'] == 'pretrain':
        return [(i, out/c['id']/f'evaluation-{i:03d}.json', None) for i in range(len(c['evaluations']))]
    from needle_task.slm.posttrain import evaluation_output
    runs = out/c['train']/'runs'/run_name(c['train'])
    planned = dict(evaluations=[dict(output=str(runs/f'evaluation-{i:03d}.json')) for i in range(max(c['indices'])+1)])
    results = [(i, evaluation_output(planned, i, c['step'])) for i in c['indices']]
    return [(i, r, r.with_name(r.stem+'-per-hop.json') if str(i) in c.get('sidecars', {}) else None) for i, r in results]


def _written(c, out, index, result, sidecar):
    """Whether a result exists; SystemExit when it records another checkpoint than its plan names."""
    if not result.exists(): return False
    from needle_task.slm.data import file_hash
    if 'kv_eviction' in c:
        _evicted_written(c, out, index, result)
        if sidecar and not (sidecar.exists() and json.loads(sidecar.read_text())['official_result_sha256'] == file_hash(result)):
            raise SystemExit(f'{sidecar} is missing or scores another result than {result}: move both aside to rerun')
        return True
    train = load(c['train'])
    if train['kind'] == 'pretrain':
        expected = dict(path=str(_checkpoint(c['train'], out).resolve()), tokens=train['config']['total_tokens'])
    else:
        from needle_task.slm.posttrain import evaluation_argv
        manifest = json.loads((out/c['train']/'plan'/'manifest.json').read_text())
        argv = evaluation_argv(next(r for r in manifest['runs'] if r['name'] == run_name(c['train'])), index, result, c['step'])
        expected = dict(path=str(Path(argv[argv.index('--checkpoint')+1]).resolve()), step=int(argv[argv.index('--expected-step')+1]))
    found = {k: json.loads(result.read_text())['checkpoint'][k] for k in expected}
    if found != expected: raise SystemExit(f'{result} records checkpoint {found}, its plan names {expected}: move it aside to rerun')
    if sidecar and not (sidecar.exists() and json.loads(sidecar.read_text())['official_result_sha256'] == file_hash(result)):
        raise SystemExit(f'{sidecar} is missing or scores another result than {result}: move both aside to rerun')
    return True


def _evicted_argv(c, out, index, manifest=None):
    """needle_task.slm.evaluate argv of eviction config c at suite cell index: the stage's planned evaluation at
    c['step'] (posttrain.evaluation_argv), written to O/<id>/ and decoded under c['kv_eviction']; the cells in
    c['predictions'] also keep per-row predictions."""
    from needle_task.slm.posttrain import evaluation_argv, evaluation_output
    manifest = manifest or json.loads((out/c['train']/'plan'/'manifest.json').read_text())
    entry = next(r for r in manifest['runs'] if r['name'] == run_name(c['train']))
    argv = evaluation_argv(entry, index, evaluation_output(entry, index, c['step']), c['step'])
    argv[argv.index('--output')+1] = str(out/c['id']/f'evaluation-{index:03d}.json')
    return argv+['--kv-eviction', c['kv_eviction'], *(['--include-predictions'] if index in c.get('predictions', []) else [])]


def _evicted_written(c, out, index, result):
    """An eviction result counts when it records the planned checkpoint, step and eviction settings."""
    from needle_task.slm.kv_evict import eviction_settings
    argv, found = _evicted_argv(c, out, index), json.loads(result.read_text())
    expected = dict(path=str(Path(argv[argv.index('--checkpoint')+1]).resolve()), step=int(argv[argv.index('--expected-step')+1]),
                    kv_eviction=eviction_settings(c['kv_eviction']))
    policy = found.get('kv_eviction')  # a held-out loss records the policy's name, a task evaluation its settings
    found = dict(path=found['checkpoint']['path'], step=found['checkpoint']['step'],
                 kv_eviction=eviction_settings(policy) if isinstance(policy, str) else policy)
    if found != expected: raise SystemExit(f'{result} records {found}, its plan names {expected}: move it aside to rerun')
    return True


def evaluate_evicted(id, index, output_dir, null_id=None):
    """Run one cell of eviction config id: verify the stage's plan as posttrain evaluate does, then evaluate.

    A cell named in the config's sidecars runs under that wrapper, which also writes its per-hop scores."""
    import importlib
    from needle_task.slm.evaluate import main as evaluate
    from needle_task.slm.posttrain import verify_plan
    c, out = load(id), Path(output_dir).resolve()
    argv = _evicted_argv(c, out, index, verify_plan(out/c['train']/'plan'/'manifest.json', run_name(c['train'])))
    (out/id).mkdir(parents=True, exist_ok=True)
    print('$ python -m needle_task.slm.evaluate', ' '.join(argv), flush=True)
    wrapper = c.get('sidecars', {}).get(str(index))
    if wrapper is None: return evaluate(argv)
    sys.argv = [wrapper, '--sidecar', str(out/id/f'evaluation-{index:03d}-per-hop.json'), '--null-id', str(null_id),
                '--data', argv[argv.index('--data')+1], '--', *argv]
    importlib.import_module('needle_task.slm.'+wrapper).main()


def _ruler_specs(suite):
    """The RULER test sets of an evaluation suite."""
    return [s for s in _suite(suite) if s['kind'] == 'task' and s['metric'].startswith('ruler_')]


def _transfer_results(c, out):
    """(index, result) of every cell a transfer evaluation (eval config with 'transfer') writes."""
    return [(i, out/c['id']/f'{i:03d}.json') for i in c['indices']]


def _transfer_written(c, out, result):
    """Whether a transfer result exists; SystemExit when it records other checkpoints or embeddings than its config."""
    if not result.exists(): return False
    expected = dict(scorer_source=str(_checkpoint(c['train'], out)), reader=str(_checkpoint(c['transfer']['reader'], out)),
                    embeddings=c['transfer']['embeddings'])
    found = {k: json.loads(result.read_text())['transfer'][k] for k in expected}
    if found != expected: raise SystemExit(f'{result} records {found}, its config names {expected}: move it aside to rerun')
    return True


def evaluate_transfer(id, index, output_dir):
    """One cell of transfer config id (scorer_transfer cell-400m): the scorer of the final checkpoint of c['train'] on the
    reader of the final checkpoint of c['transfer']['reader'], on that stage's planned evaluation `index`."""
    from needle_task.slm.data import file_hash
    from needle_task.slm.scorer_transfer import main as transfer
    c, out = load(id), Path(output_dir).resolve()
    ssa, reader = _checkpoint(c['train'], out), _checkpoint(c['transfer']['reader'], out)
    transfer([str(a) for a in ('cell-400m', '--ssa', ssa, '--ssa-sha', file_hash(ssa), '--transformer', reader, '--transformer-sha',
              file_hash(reader), '--embeddings', c['transfer']['embeddings'], '--plan', out/c['train']/'plan'/'manifest.json',
              '--index', index, '--output-dir', out/id)])


def _hf_suite(c):
    """The suite whose RULER test sets hf_eval config c scores: its own, or the one its tests.json was prepared from."""
    return c['suite'] if 'suite' in c else load('data/'+c['tests'][len('@data:'):].split('/')[0])['suite']


def _hf_results(c, out):
    """(index, result) of every RULER test set of hf_eval config c, indexed in label order as the evaluators index them."""
    from needle_task.slm.qwen_full_context_eval import label
    return [(i, out/c['id']/f'{name}.json') for i, name in enumerate(sorted(label(s) for s in _ruler_specs(_hf_suite(c))))]


def _hf_written(c, out, result):
    """Whether a result exists; SystemExit when a scorer's result records another checkpoint or step than its config."""
    if not result.exists(): return False
    if 'scorer' not in c: return True
    r = json.loads(result.read_text())
    found, expected = (r.get('checkpoint', r.get('scorer')), r.get('step', r.get('scorer_step'))), (str(_checkpoint(c['scorer'], out)), c['scorer_step'])
    if found != expected: raise SystemExit(f'{result} records checkpoint {found}, its config names {expected}: move it aside to rerun')
    return True


def evaluate_hf(id, index, *, data_dir, output_dir):
    """Test set `index` of hf_eval config id, by the evaluator its mode names; a scorer checkpoint is hashed here."""
    import importlib
    c, data, out = load(id), Path(data_dir).resolve(), Path(output_dir).resolve()
    if c['mode'] == 'full_context':
        from needle_task.slm import qwen_full_context_eval as full
        return full.score(sorted(resolve(_ruler_specs(c['suite']), data), key=full.label)[index], out/id)
    tests = ['--tests', resolve(c['tests'], data), '--index', index, '--output-dir', out/id]
    if 'scorer' in c:
        from needle_task.slm.data import file_hash
        ck = _checkpoint(c['scorer'], out); scorer = [ck, file_hash(ck), c['scorer_step']]
    model, revision = c.get('reader', (None, None))
    module, argv = dict(
        retrofit=lambda: ('qwen_retrofit_eval', ['--checkpoint', scorer[0], '--sha256', scorer[1], '--step', scorer[2]]),
        baseline=lambda: ('scorer_transfer', ['baseline-qwen', '--reader-model', model, '--reader-revision', revision]),
        transfer=lambda: ('scorer_transfer', ['set-qwen', '--scorer', scorer[0], '--scorer-sha', scorer[1], '--scorer-step', scorer[2],
                                              '--reader-model', model, '--reader-revision', revision]),
        gemma_baseline=lambda: ('gemma_transfer', ['--mode', 'baseline', '--gemma', model, '--gemma-revision', revision]),
        gemma_transfer=lambda: ('gemma_transfer', ['--mode', 'transfer', '--gemma', model, '--gemma-revision', revision,
                                                   '--scorer', scorer[0], '--scorer-sha', scorer[1], '--scorer-step', scorer[2]]))[c['mode']]()
    importlib.import_module('needle_task.slm.'+module).main([str(a) for a in argv+tests])


def _data_steps(c, data, step, py, ruler_root, tokenizer, need):
    out, name = data/c['id'].split('/', 1)[1], c['producer']
    nltk = dict(NLTK_DATA=str(data/'nltk-data'))
    if name == 'external':
        return [step(py+[ROOT/'experiments'/'config_400m.py', 'check-file', out/c['file'], c['sha256'], c['bytes']])]
    if name == 'stream':
        spec = data/f'{out.name}.spec.json'
        return [step(py+['-m', 'needle_task.slm.launch', 'prepare', '--config', spec, '--output', out],
                     {str(spec): json.dumps(c['spec'], indent=2)+'\n'})]
    tok = lambda: need(tokenizer, '--tokenizer'); ruler = lambda: need(ruler_root, '--ruler-root')
    stories, v1 = data/'tinystories'/'TinyStories-train.txt', data/'posttrain-v1'
    if name == 'posttrain_data':
        recipe = out/'recipe.json'
        return [step(py+[ROOT/'experiments'/'slm'/'posttrain_v1'/'fetch_assets.py', out/'assets', ruler()],
                     {str(recipe): json.dumps(_input('posttrain_v1_recipe.json'), indent=2)+'\n'}, **nltk),
                step(py+['-m', 'needle_task.slm.posttrain_data', '--recipe', recipe, '--output', out/'data', '--ruler', ruler(),
                         '--assets', out/'assets', '--stories', stories, '--tokenizer-path', tok()], **nltk)]
    if name == 'posttrain_language':
        return [step(py+['-m', 'needle_task.slm.posttrain_language', '--pretrain-corpus', data/'slimpajama-15b',
                         '--task-data', v1/'data', '--tokenizer-path', tok(), '--output', out])]
    if name == 'matched_data':
        plan_file, module = out/'data'/'data-plan.json', py+['-m', 'needle_task.slm.matched_data']
        return ([step(module+['plan', '--mode', c['mode'], '--recipe', v1/'recipe.json',
                              '--original-data-manifest', v1/'data'/'data_manifest.json', '--assets', v1/'assets',
                              '--ruler', ruler(), '--stories', stories, '--tokenizer-path', tok(), '--output', out/'data'], **nltk)]
                + [step(module+['generate', '--plan', plan_file, '--cell-index', i], **nltk) for i in range(c['cells'])]
                + [step(module+['assemble', '--plan', plan_file], **nltk)])
    if name == 'qwen_retokenize':  # RULER rows or test sets re-tokenized for Qwen3 (needle_task/slm/qwen_retrofit_data.py)
        module, spec = py+['-m', 'needle_task.slm.qwen_retrofit_data'], data/f'{out.name}.spec.json'
        if 'suite' in c:
            return [step(module+['tests', '--suite', spec, '--output', out],
                         {str(spec): json.dumps(resolve(_ruler_specs(c['suite']), data), indent=2)+'\n'})]
        fresh = ['--fresh-manifest', resolve(c['fresh_manifest'], data), '--pilot', resolve(c['pilot'], data)] if 'fresh_manifest' in c else []
        return [step(module+['train', '--source', resolve(c['source'], data), '--output', out/'train', *fresh])]
    if name == 'khop_haystack':  # k-hop inside 8K inputs: its spec names every input
        spec = data/f'{out.name}.spec.json'
        return [step(py+[ROOT/'experiments'/'slm'/'khop_haystack_data.py', '--spec', spec, '--tokenizer', tok(), '--output', out],
                     {str(spec): json.dumps(resolve(c['spec'], data), indent=2)+'\n'})]
    argv = py+['-m', 'needle_task.slm.khop_data', name, '--output', out]
    if name == 'monitors':
        return [step(argv+[x for m in c['monitors'] for x in ('--monitor', m['index'], m['kind'], resolve(m['source'], data))])]
    if name == 'bpe24960':  # tokenizes with the pinned tokenizer from the Hugging Face cache, as recorded
        return [step(argv+[x for role, ref in c['priors'] for x in ('--prior', role, resolve(ref, data))])]
    argv += ['--tokenizer', tok(), *(['--tranche', resolve(c['tranche'], data)] if 'tranche' in c else []),
             *(['--joint', resolve(c['joint'], data)] if 'joint' in c else []),
             *(['--excluded', c['excluded_sources']] if 'excluded_sources' in c else [])]
    return [step(argv+[x for ref in c['inputs'] for x in ('--input', resolve(ref, data))])]


# ---- run-time subcommands ----

def _parent(c, output_dir):
    """The parent's final checkpoint: its path, sha256 and contents."""
    import torch
    from needle_task.slm.data import file_hash
    path = _checkpoint(c['parent'], output_dir)
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if ck['step'] != ck['total_steps']: raise ValueError(f'{c["parent"]} has not finished training: {path}')
    return path, file_hash(path), ck


def build(id, *, data_dir, output_dir, wandb_mode='offline', wandb_project=None, wandb_entity=None, gpus=None,
          micro_batch=None):
    """Derive config id from its parent's checkpoint, check it against the recorded snapshot, build its plan."""
    from needle_task.slm import scorer_retrofit as sr
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.posttrain import build_posttraining
    from needle_task.slm.staged_refinement import reader_hash_from_checkpoint, validate_parent
    c, data, out = load(id), Path(data_dir).resolve(), Path(output_dir).resolve()
    path, sha, ck = _parent(c, out)
    finetune = ck['config']['stage'] == 'finetune'
    reader = (sr.reader_sha256(ck, sr.pilot_marker(chain(c['args']['recipe'], data), c['args']['layout'], '0'*64))
              if c['builder'] == 'scorer_retrofit' else reader_hash_from_checkpoint(ck) if finetune else None)  # the converted reader's
    pins = dict(reader=reader, parent_corpus=ck['provenance']['corpus'], corpus=lambda ref: ExampleCorpus(resolve(ref, data), verify=True).identity)
    def reference(rid):
        manifest = json.loads((out/rid/'plan'/'manifest.json').read_text())
        return json.loads(Path(manifest['runs'][0]['config']).read_text())
    wandb = ck['config']['wandb'] if c['builder'] != 'pilot' else _wandb(wandb_mode, wandb_project, wandb_entity)
    if c['builder'] != 'pilot' and (wandb or {}).get('mode') != wandb_mode:
        print(f'NOTE: {id} keeps its parent\'s W&B destination {wandb}: stage contracts compare it with the parent.', file=sys.stderr)
    cfg = derive(c, ck['config'], pins, data_dir=data, wandb=wandb, reference=reference)
    if mask(cfg, data) != c['expect']: raise ValueError(f'{id}: derived config differs from its recorded snapshot')
    if finetune: (sr.validate_parent if sr.is_retrofit(cfg) else validate_parent)(ck, cfg)
    del ck
    if micro_batch is not None:
        _warn(c, None, micro_batch); cfg['micro_batch_size'] = micro_batch
    run = {k: v for k, v in cfg.items() if k != 'stage' and (k != 'model' or c['builder'] == 'learned_eviction')}
    spec = dict(parents={'parent': dict(path=str(path), sha256=sha, stage='finetune' if finetune else 'pretrain')},
                runs=[dict(name=run_name(id), parent='parent', config=run, evaluations=suite(c['evaluations'], data))],
                output_root=str(out/id/'runs'), nproc_per_node=gpus or c['resources']['nproc_per_node'], device='cuda')
    destination = out/id/'plan'
    if (destination/'manifest.json').exists():
        saved = json.loads((destination/'manifest.json').read_text())
        if saved['spec']['runs'] != spec['runs'] or saved['spec']['parents'] != spec['parents']:
            raise ValueError(f'{destination} holds a different plan')
        return saved
    return build_posttraining(spec, destination)


def build_hf(id, *, data_dir, output_dir, wandb_mode='offline', wandb_project=None, wandb_entity=None, micro_batch=None):
    """Derive hf_train config id (a second stage from its parent's final checkpoint), check it against the recorded
    snapshot and write O/ID/config.json, O/ID/plan.json (the identities the trainer checks) and the I/O policy."""
    from needle_task.slm.config import fingerprint
    from needle_task.slm.data import ExampleCorpus, atomic_json
    from needle_task.slm.train import source_identity
    c, data, out = load(id), Path(data_dir).resolve(), Path(output_dir).resolve()
    path, sha, ck = _parent(c, out) if 'parent' in c else (None, None, None)
    cfg = hf_config(c, data_dir=data, wandb=_wandb(wandb_mode, wandb_project, wandb_entity), parent=ck and ck['config'])
    if mask(cfg, data) != c['expect']: raise ValueError(f'{id}: derived config differs from its recorded snapshot')
    del ck
    if micro_batch is not None:
        _warn(c, None, micro_batch); cfg['micro_batch_size'] = micro_batch
    plan = dict(config_identity=fingerprint(cfg), corpus_identity=ExampleCorpus(cfg['data'], verify=True).identity,
                parent=path and dict(path=str(path), sha256=sha))
    if (out/id/'plan.json').exists() and json.loads((out/id/'plan.json').read_text()) != plan:
        raise ValueError(f'{out/id} holds a different plan')
    (out/id/'operations').mkdir(parents=True, exist_ok=True)
    atomic_json(out/id/'config.json', cfg); atomic_json(out/id/'plan.json', plan)
    atomic_json(out/id/'operations'/'io-policy.json', dict(checkpoint_every=cfg['checkpoint_every'], metrics_every=5,
        retain_every=c['resources']['retain_every'], output=str(out/id/'run'), config_identity=plan['config_identity'],
        source_sha256=fingerprint(source_identity()), previous_source=None))
    return plan


def train_hf(id, output_dir, resume=False):
    """One worker of hf_train config id (run under torchrun): the trainer with the plan that build-hf wrote."""
    from needle_task.slm.train import main as train
    out = Path(output_dir).resolve()/id; plan = json.loads((out/'plan.json').read_text())
    argv = ['--config', out/'config.json', '--output', out/'run', '--device', 'cuda', '--io-policy', out/'operations'/'io-policy.json',
            '--expected-config-identity', plan['config_identity'], '--expected-corpus-identity', plan['corpus_identity']]
    if plan['parent']:
        argv += ['--expected-parent-sha256', plan['parent']['sha256'], *([] if resume else ['--init-checkpoint', plan['parent']['path']])]
    train([str(a) for a in argv+(['--resume'] if resume else [])])


def data_mismatches(c, data_dir):
    """Corpora of data config c whose path-free content digest differs from the recorded copy's."""
    from needle_task.slm.corpus_digest import content_digest
    out = []
    for corpus, recorded in c['content_digests'].items():
        path = Path(data_dir).resolve()/corpus
        try: digest = content_digest(path, verify=True)
        except (OSError, ValueError) as error: out.append((corpus, f'unreadable ({error})')); continue
        if digest != recorded: out.append((corpus, f'content digest {digest}, recorded {recorded}'))
    return out


def _differing(bad):
    """The corpora of data_mismatches output that exist and are intact but whose content differs (acceptable)."""
    return [corpus for corpus, problem in bad if problem.startswith('content digest')]


def verify_data(id, *, data_dir, accept=False):
    """A missing or unreadable corpus always fails; accept passes corpora whose content digest differs."""
    c = load(id); bad = data_mismatches(c, data_dir); differ = _differing(bad)
    for corpus, problem in bad: print(f'{id}: {corpus}: {problem}', file=sys.stderr)
    print(f'{id}: {len(c["content_digests"])-len(bad)} of {len(c["content_digests"])} corpora equal the recorded content')
    if len(bad) > len(differ): raise SystemExit(f'{id}: {len(bad)-len(differ)} corpora missing or unreadable')
    if differ and not accept:
        raise SystemExit(f'{id}: {len(differ)} corpora differ from the recorded data (pass --accept-data-mismatch to continue)')


def _same_file(path, sha256, size):
    from needle_task.slm.data import file_hash
    return path.is_file() and path.stat().st_size == int(size) and file_hash(path) == sha256


def check_file(path, sha256, size):
    if not _same_file(Path(path), sha256, size): raise SystemExit(f'{path}: expected {size} bytes with sha256 {sha256}')


def _unfinished(id, output_dir):
    """Why the final checkpoint of training config id has not finished, or None."""
    path = _checkpoint(id, output_dir)
    if not path.exists(): return 'no checkpoint'
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    last = load(id).get('resources', {}).get('stop_after', ck['total_steps'])  # a planned early stop ends the run there
    if ck['step'] != last or load(id)['kind'] == 'pretrain' and ck['tokens'] != ck['config']['total_tokens']:
        return f'checkpoint at step {ck["step"]} of {last}'


def check_checkpoint(id, output_dir):
    """An evaluation of a pretrained model reads the final checkpoint of a finished run."""
    problem = _unfinished(id, output_dir)
    if problem: raise SystemExit(f'{id} has not finished training: {problem}')


# ---- chains ----

def _refs(value):
    """The data configs that '@data:NAME/...' references in value name."""
    if isinstance(value, dict): return [r for v in value.values() for r in _refs(v)]
    if isinstance(value, list): return [r for v in value for r in _refs(v)]
    return ['data/'+value[6:].split('/')[0]] if isinstance(value, str) and value.startswith('@data:') else []


def deps(id):
    """[(config, need)] that config id reads: need 'done' (its finished product) or 'plan' (a stage's built plan)."""
    c = load(id); out = [(r, 'done') for r in c.get('requires', [])+_refs(c)]
    if c['kind'] == 'posttrain':
        out += [(c['parent'], 'done')]+[(r, 'done') for r in _refs(_suite(c['evaluations']))]
        if 'reference' in c.get('args', {}): out.append((c['args']['reference'], 'plan'))  # reads its built config
    if c['kind'] == 'eval':  # a parent readout reads only the stage's manifest and the parent's checkpoint
        out.append((c['train'], 'plan' if c['step'] == 'parent' else 'done'))
    if c['kind'] == 'eval' and 'transfer' in c: out.append((c['transfer']['reader'], 'done'))
    if c['kind'] in ('hf_train', 'hf_eval'): out += [(c[k], 'done') for k in ('parent', 'scorer') if k in c]
    if 'suite' in c: out += [(r, 'done') for r in _refs(_ruler_specs(c['suite']))]
    if c['kind'] == 'diagnostic':
        out += [(t, 'done') for ts in c.get('checkpoints', {}).values() for t in (ts if isinstance(ts, list) else [ts])]
    if c['kind'] == 'diagnostic': out += [(e, 'done') for e in c.get('evaluations', {}).values()]
    return [d for d in dict.fromkeys(out) if d[0] != id]


def order(targets):
    """[(config, need)] of targets and every config they depend on, each after its dependencies."""
    seen, out = set(), []
    def visit(id, path):
        if id not in _configs(): raise ValueError(f'{path[-1]} depends on unknown config {id}' if path else f'Unknown config {id}')
        if id in path: raise ValueError('Dependency cycle: '+' -> '.join(path[path.index(id):]+[id]))
        if id in seen: return
        for d, _ in deps(id): visit(d, path+[id])
        seen.add(id); out.append(id)
    for t in targets: visit(t, [])
    need = dict.fromkeys(targets, 'done')
    for id in out:
        for d, k in deps(id): need[d] = 'done' if 'done' in (k, need.get(d)) else 'plan'
    return [(id, need[id]) for id in out]


def status(id, need, *, data_dir, output_dir, accept=False):
    """(complete, note) of config id for need; SystemExit when existing products contradict the configs."""
    c, data, out = load(id), Path(data_dir).resolve(), Path(output_dir).resolve()
    if need == 'plan':
        built = (out/id/'plan'/'manifest.json').exists()
        return built, 'plan only: built' if built else 'plan only'
    if c['kind'] == 'data' and 'content_digests' not in c:  # an external file: its recorded size and sha256
        path = data/id.split('/', 1)[1]/c['file']; same = _same_file(path, c['sha256'], c['bytes'])
        return same, '' if same else f'{path} missing or not the recorded file'
    if c['kind'] == 'data':
        bad = data_mismatches(c, data); differ = _differing(bad)
        if differ and not accept:
            raise SystemExit(f'{id}: {", ".join(differ)} differ from the recorded data; pass --accept-data-mismatch '
                             'to use them, or move them aside to regenerate')
        left = len(bad)-len(differ)
        note = f'{left} of {len(c["content_digests"])} corpora missing or unreadable' if left else (
            f'{len(differ)} differing corpora accepted' if differ else '')
        return not left, note
    if c['kind'] == 'eval' and 'tests' in c:
        results = _decoded_results(c, out); left = sum(not _decoded_written(c, out, *r) for r in results)
        return not left, f'{left} of {len(results)} results to write' if left else ''
    if c['kind'] == 'hf_eval' or c['kind'] == 'eval' and 'transfer' in c:
        results, written = (_hf_results(c, out), _hf_written) if c['kind'] == 'hf_eval' else (_transfer_results(c, out), _transfer_written)
        left = sum(not written(c, out, r) for _, r in results)
        return not left, f'{left} of {len(results)} results to write' if left else ''
    if c['kind'] == 'eval':
        results = _eval_results(c, out); left = sum(not _written(c, out, *r) for r in results)
        return not left, f'{left} of {len(results)} results to write' if left else ''
    if c['kind'] == 'diagnostic':
        left = [name for name in c['outputs'] if not (out/id/name).exists()]
        return not left, f'{len(left)} of {len(c["outputs"])} outputs to write' if left else ''
    problem = _unfinished(id, out)
    return not problem, problem or ''


def run_chain(target, *, data_dir, output_dir, dry_run=False, accept_data_mismatch=False, **options):
    """Run target ('all': every config) after every config it depends on, skipping complete ones."""
    rows = [(id, need, *status(id, need, data_dir=data_dir, output_dir=output_dir, accept=accept_data_mismatch))
            for id, need in order(ids() if target == 'all' else [target])]
    todo = [(id, need) for id, need, done, _ in rows if not done]
    print(f'{target}: {len(rows)} configs in dependency order, {len(todo)} to run')
    for id, need, done, note in rows: print(f'  {"complete" if done else "to run":8}  {id}'+(f'  ({note})' if note else ''))
    # Every config plans before any runs (a missing option fails first); a plan depends only on its own config's outputs.
    steps = {id: plan(id, data_dir=data_dir, output_dir=output_dir, accept_data_mismatch=accept_data_mismatch,
                      **options)[:1 if need == 'plan' else None] for id, need in todo}  # plan only: the build step
    execute([(f'== {id}'+(' (plan only)' if need == 'plan' else ''), steps[id]) for id, need in todo], dry_run)


def execute(groups, dry_run=False):
    """Run the steps of [(title, steps)] in order, each in its own session.

    SIGUSR1, SIGTERM or SIGINT to the runner asks the running step to stop. A step whose env names SSA_STOP_FILE (a
    post-training trainer) gets that file and checkpoints at the end of its update; torchrun is not signalled, because
    it kills its workers 30 s after forwarding a signal. Any other step gets the signal on its process group (launch
    supervise stops its trainer through its own stop file). The runner then waits for the step, starts no further step
    and exits 75. A signal sent to the runner's process group (timeout, a terminal) reaches only the runner, so a step
    hears of a stop only from the runner; a repeated request writes the same file or repeats a signal that the trainer
    (a flag), supervise (one request) and the other steps (terminated by the first) handle once.
    """
    run = dict(child=None, stop=None, signals=[])
    def deliver(number):
        if run['child'] is None: return
        if run['stop']:
            Path(run['stop']).parent.mkdir(parents=True, exist_ok=True)
            Path(run['stop']).write_text(json.dumps(dict(reason=signal.Signals(number).name))+'\n')
        else:
            try: os.killpg(run['child'].pid, number)
            except ProcessLookupError: pass
    def request(number, _):
        run['signals'].append(number)
        print(f'[runner] {signal.Signals(number).name}: stopping the running step; no further step starts', file=sys.stderr, flush=True)
        deliver(number)
    previous = {} if dry_run else {sig: signal.signal(sig, request) for sig in STOP_SIGNALS}
    try:
        for title, steps in groups:
            for i, s in enumerate(steps):
                if run['signals']: raise SystemExit(EXIT_STOPPED)  # requested between steps
                if title and i == 0: print(title, flush=True)
                print('$', ' '.join(s['argv']), flush=True)
                if dry_run: continue
                for path, text in s['writes'].items():
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    if not Path(path).exists() or Path(path).read_text() != text: Path(path).write_text(text)
                run['stop'] = s['env'].get('SSA_STOP_FILE')
                if run['stop']: Path(run['stop']).unlink(missing_ok=True)  # a request belongs to one run of the step
                run['child'] = subprocess.Popen(s['argv'], env=dict(os.environ, **s['env']), cwd=s['cwd'], start_new_session=True)
                for number in run['signals']: deliver(number)  # requested while the step was starting
                code = run['child'].wait(); run['child'] = None
                if run['signals']:
                    print(f'[runner] stopped on request; the step exited {code}', file=sys.stderr, flush=True)
                    raise SystemExit(EXIT_STOPPED)
                if code:
                    print(f'[runner] the step exited {code}', file=sys.stderr, flush=True)
                    raise SystemExit(code if code > 0 else 128-code)  # killed by signal N: 128+N
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('list'); sub.add_parser('show').add_argument('id')
    for name in ('run', 'run-chain', 'build', 'build-hf'):
        q = sub.add_parser(name); q.add_argument('id', help='a config id'+(', or all' if name == 'run-chain' else ''))
        q.add_argument('--data-dir', required=True); q.add_argument('--output-dir', required=True)
        q.add_argument('--wandb-mode', default='offline'); q.add_argument('--wandb-project'); q.add_argument('--wandb-entity')
        q.add_argument('--gpus', type=int); q.add_argument('--micro-batch', type=int)
        if name not in ('build', 'build-hf'):
            q.add_argument('--ruler-root'); q.add_argument('--hola-root')
            q.add_argument('--tokenizer'); q.add_argument('--dry-run', action='store_true')
            q.add_argument('--accept-data-mismatch', action='store_true',
                           help='Continue when regenerated corpora differ (never when one is missing or unreadable)')
    q = sub.add_parser('verify-data'); q.add_argument('id'); q.add_argument('--data-dir', required=True)
    q.add_argument('--accept-data-mismatch', action='store_true')
    q = sub.add_parser('check-file'); q.add_argument('path'); q.add_argument('sha256'); q.add_argument('bytes')
    q = sub.add_parser('check-checkpoint'); q.add_argument('id'); q.add_argument('--output-dir', required=True)
    q = sub.add_parser('evaluate-evicted'); q.add_argument('id'); q.add_argument('--index', type=int, required=True)
    q.add_argument('--output-dir', required=True); q.add_argument('--null-id', type=int)
    q = sub.add_parser('train-hf'); q.add_argument('id'); q.add_argument('--output-dir', required=True); q.add_argument('--resume', action='store_true')
    for name in ('evaluate-transfer', 'evaluate-hf'):
        q = sub.add_parser(name); q.add_argument('id'); q.add_argument('--index', type=int, required=True)
        q.add_argument('--output-dir', required=True); q.add_argument('--data-dir', required=name == 'evaluate-hf')
    a = p.parse_args(argv)
    if a.command == 'list':
        for id in ids(): print(id)
    elif a.command == 'show':
        print(json.dumps(load(a.id), indent=2))
    elif a.command == 'build':
        build(a.id, data_dir=a.data_dir, output_dir=a.output_dir, wandb_mode=a.wandb_mode, wandb_project=a.wandb_project,
              wandb_entity=a.wandb_entity, gpus=a.gpus, micro_batch=a.micro_batch)
    elif a.command == 'verify-data':
        verify_data(a.id, data_dir=a.data_dir, accept=a.accept_data_mismatch)
    elif a.command == 'check-file':
        check_file(a.path, a.sha256, a.bytes)
    elif a.command == 'check-checkpoint':
        check_checkpoint(a.id, a.output_dir)
    elif a.command == 'evaluate-evicted':
        evaluate_evicted(a.id, a.index, a.output_dir, a.null_id)
    elif a.command == 'build-hf':
        build_hf(a.id, data_dir=a.data_dir, output_dir=a.output_dir, wandb_mode=a.wandb_mode, wandb_project=a.wandb_project,
                 wandb_entity=a.wandb_entity, micro_batch=a.micro_batch)
    elif a.command == 'train-hf':
        train_hf(a.id, a.output_dir, a.resume)
    elif a.command == 'evaluate-transfer':
        evaluate_transfer(a.id, a.index, a.output_dir)
    elif a.command == 'evaluate-hf':
        evaluate_hf(a.id, a.index, data_dir=a.data_dir, output_dir=a.output_dir)
    else:
        options = {k: v for k, v in vars(a).items() if k not in ('command', 'id', 'dry_run')}
        if a.command == 'run': execute([(None, plan(a.id, **options))], a.dry_run)
        else: run_chain(a.id, dry_run=a.dry_run, **options)


if __name__ == '__main__':
    main()
