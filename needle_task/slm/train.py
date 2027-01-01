"""Budget-exact training with synchronous summed gradients and durable restart.

All ranks accumulate locally, including SSA's deferred recovery, then sum gradients
once per update. Loss normalization uses global target or example counts.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from importlib.metadata import version, PackageNotFoundError
import math
import os
from pathlib import Path
from .window_transfer import PROFILE, transfer_window, normalize_transfer
import random
import subprocess
import time
import uuid
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .config import Schedule, fingerprint
from .staged_refinement import (is_refinement, validate_config as validate_refinement,
    validate_parent as validate_refinement_parent, configure_trainable, optimizer_groups,
    checkpoint_state, freeze_boundary, before_update, after_update)
from . import scorer_refinement  # Sep 25 frozen-reader runs; dispatched on their own initialization marker
from . import rebuttal_ablation  # component ablations; dispatched on their own protocol marker
from . import scorer_retrofit  # Transformer scorer retrofit; dispatched on its own initialization marker
from . import qwen_retrofit  # Qwen3 scorer retrofit; dispatched on its own initialization marker
from .context_loss import validate_context_loss, context_task_flags, mixed_cross_entropy
from .matched_continuation import is_matched, schedule_fraction
from .baseline_lr_ablation import validate_optimizer_scales as validate_baseline_scales
from .reader_lr_ablation import optimizer_scales
from .fresh_continuation import validate_corpus as validate_fresh_corpus,validate_optimizer_scales
from .continuation import is_continuation, validate_parent as validate_continuation_parent
from . import learned_eviction_stages as learned
from .data import TokenCorpus, ExampleCorpus, atomic_json, file_hash
from .models import exact_fields, make_model, parameter_count, validate_model
from .tracking import Tracking
from .recovery_diagnostics import load_task_names, tag_item, reduce_counts
from .recovery_quota import select_recovery_rows, task_family, recovery_allocation
from ..resume import save_resume, install_stop_handlers, stop_requested


RUN_FIELDS = ('model stage family seed data context total_tokens max_steps global_batch_tokens '
              'soft_fraction optimizer precision micro_batch_size grad_checkpoint checkpoint_every '
              'retain_checkpoints ssa_training data_order wandb protocol').split()
POLICY_FIELDS = ('tau_min ghost_decay gain_max support support_mode read_ste ste_centered '
                 'detach_scorer_emb sample_temp sample_decay sample_decay_steps recovery '
                 'distill_weight distill_temp').split()


def rng_state():
    # Only the rank's assigned CUDA device: querying all devices creates unwanted contexts.
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def set_rng_state(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


def validate_run(cfg):
    if set(cfg) != set(RUN_FIELDS):
        raise ValueError(f'Run fields missing={set(RUN_FIELDS)-set(cfg)}, unknown={set(cfg)-set(RUN_FIELDS)}')
    validate_model(cfg['model'])
    schedule = Schedule(cfg['total_tokens'], cfg['max_steps'], cfg['global_batch_tokens'], schedule_fraction(cfg))
    if cfg['stage'] not in ('pretrain', 'finetune') or (cfg['stage']=='pretrain') != (cfg['total_tokens'] is not None):
        raise ValueError('Pretraining needs total_tokens; fine-tuning needs an explicit max_steps budget')
    if cfg['family'] not in ('language', 'mkvt', 'mqar', 'khop', 'ruler', 'multitask', 'cued_recall', 'selective_memory'):
        raise ValueError('Unknown task family')
    if not isinstance(cfg['protocol'], dict) or not cfg['protocol']:
        raise ValueError('An explicit data/load protocol is required')
    if rebuttal_ablation.KEY in cfg['protocol']:      # one pinned change to the reference pilot
        rebuttal_ablation.reference_config(cfg)
    if cfg['family'] == 'multitask':
        if cfg['stage'] != 'finetune':
            raise ValueError('Multitask runs require fine-tuning')
        tasks = cfg['protocol'].get('tasks')
        if (not isinstance(tasks, list) or len(tasks) < 2
                or any(not isinstance(task, str) or not task.strip() for task in tasks)
                or len(set(tasks)) != len(tasks)):
            raise ValueError('Multitask protocol requires at least two unique nonempty task names')
    if cfg['family'] == 'ruler' and 'tasks' in cfg['protocol']:
        from .prepare import RULER_TASKS
        tasks = cfg['protocol']['tasks']
        if (not isinstance(tasks, list) or not tasks
                or any(not isinstance(task, str) or task not in RULER_TASKS for task in tasks)
                or len(set(tasks)) != len(tasks)):
            raise ValueError('RULER tasks must be an explicit nonempty unique subset of the 13 tasks')
    def unresolved(value):
        return value is None or (isinstance(value,dict) and any(unresolved(v) for v in value.values())) or (
            isinstance(value,list) and any(unresolved(v) for v in value))
    if unresolved(cfg['protocol']):
        raise ValueError('Data/load protocol contains unresolved settings')
    reduction = cfg['protocol'].get('loss_reduction', 'global_supervised_token_mean')
    if reduction not in ('global_supervised_token_mean', 'global_example_mean'):
        raise ValueError('Unknown supervised loss reduction')
    if reduction == 'global_example_mean' and cfg['stage'] != 'finetune':
        raise ValueError('Example-mean loss is restricted to fine-tuning')
    validate_context_loss(cfg)
    budget_unit = cfg['protocol'].get('budget_unit', 'input_tokens')
    if budget_unit not in ('input_tokens', 'content_tokens') or (budget_unit == 'content_tokens' and cfg['stage'] != 'pretrain'):
        raise ValueError('Content-token budgets apply only to pretraining')
    if learned.is_learned(cfg):     # DCP/DMS chain: each stage is pinned to the Transformer stage it copies
        learned.validate_config(cfg)
    if is_refinement(cfg):
        validate_refinement(cfg)
    elif scorer_refinement.is_refinement(cfg):
        scorer_refinement.validate_config(cfg)
    elif scorer_retrofit.is_retrofit(cfg):
        scorer_retrofit.validate_config(cfg)
    elif qwen_retrofit.is_qwen(cfg):
        qwen_retrofit.validate_config(cfg)
    elif is_continuation(cfg):
        if cfg['stage'] != 'finetune' or cfg['soft_fraction'] != 0:
            raise ValueError('Continuation requires hard-only task training')
    elif cfg['soft_fraction'] != .4 and not (
            cfg['protocol'].get('recipe') == 'mkvt-only-s100-20260925-v1'
            and cfg['stage'] == 'finetune' and cfg['family'] == 'mkvt'
            and cfg['model']['architecture'] == 'ssa'
            and cfg['soft_fraction'] == .1) and not (
            rebuttal_ablation.arm(cfg) == 'hard_only' and cfg['soft_fraction'] == 0):
        raise ValueError('These runs require the common 40/60 update partition')
    if cfg['seed'] is None or not isinstance(cfg['seed'], int):
        raise ValueError('An explicit integer seed is required')
    for key in ('context', 'micro_batch_size', 'checkpoint_every'):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'{key} must be an explicit positive integer')
    if cfg['context'] < 2 or (cfg['stage'] != 'pretrain' and cfg['global_batch_tokens'] % cfg['context']):
        raise ValueError('Context must be >= 2; fine-tuning batches must divide by context')
    if cfg['data_order'] != 'stored':
        raise ValueError('Prepare the desired sample order explicitly; supported order is stored')
    if not isinstance(cfg['data'],str) or not cfg['data']:
        raise ValueError('Prepared data path must be explicit')
    if any(type(cfg[k]) is not bool for k in ('grad_checkpoint','retain_checkpoints')):
        raise ValueError('Checkpoint controls must be explicit booleans')
    if cfg['precision'] not in ('float32', 'bfloat16'):
        raise ValueError('precision must be float32 or bfloat16')
    opt = cfg['optimizer']
    exact_fields(opt, 'lr betas weight_decay eps warmup_steps min_lr_ratio clip_norm decay'.split(), 'optimizer')
    if opt['decay'] not in ('all', 'matrix', 'hf_trainer') or not 0 <= opt['min_lr_ratio'] <= 1:
        raise ValueError('Invalid optimizer decay settings')
    if opt['lr'] <= 0 or opt['eps'] <= 0 or opt['clip_norm'] <= 0 or opt['warmup_steps'] < 0:
        raise ValueError('Invalid optimizer numerical settings')
    if len(opt['betas']) != 2 or any(not 0 <= b < 1 for b in opt['betas']):
        raise ValueError('Invalid Adam betas')
    if cfg['model']['architecture'] == 'ssa':
        policy = cfg['ssa_training']
        if not isinstance(policy, dict) or set(policy) != set(POLICY_FIELDS):
            raise ValueError('SSA requires an explicit annealing/recovery settings file')
        if any(policy[k] is None for k in POLICY_FIELDS if k!='recovery'):
            raise ValueError('SSA training settings remain unresolved')
        if not 0 < policy['tau_min'] <= cfg['model']['reader']['ste_temp']:
            raise ValueError('Invalid SSA temperature range')
        if not 0 <= policy['ghost_decay'] < 1 or policy['support_mode'] not in ('step', 'cumulative'):
            raise ValueError('Invalid SSA survival settings')
        if policy['sample_decay_steps'] <= 0 or policy['sample_temp'] < 0 or not 0 < policy['sample_decay'] <= 1:
            raise ValueError('Invalid eviction sampling schedule')
        if policy['distill_weight'] < 0 or policy['distill_temp'] <= 0:
            raise ValueError('Invalid attention-mass distillation settings')
        if policy['recovery'] is not None:
            recovery_args(policy['recovery'], cfg)
    elif cfg['ssa_training'] is not None:
        raise ValueError('Only SSA accepts ssa_training')
    if cfg['wandb'] is not None:
        if set(cfg['wandb']) != {'project', 'entity', 'name', 'mode'}:
            raise ValueError('W&B needs explicit project, entity, name, and mode')
    return schedule


def recovery_args(value, cfg):
    from experiments.token_train import parse_args
    # A complete snapshot, rather than parser defaults that can drift across runs.
    required = vars(parse_args([]))
    if set(value) != set(required):
        raise ValueError('Recovery requires a complete token_train argument snapshot')
    args = argparse.Namespace(**value)
    if args.retrieve or args.head_decide or args.scorer_ema_decay or args.corrected_weight or args.confirm_weight:
        raise ValueError('This adapter supports headless scorer credit; requested auxiliary path is unsupported')
    if args.recovery_defer < 1 or not 0 < args.recovery_frac <= 1 or args.recovery_max < 0:
        raise ValueError('Recovery requires an explicit positive defer interval and event budget')
    if args.recovery_warmup or args.recovery_liveness_epochs:
        raise ValueError('Epoch-based warmup/liveness must be explicitly disabled for this token trainer')
    if args.detach_scorer_emb != cfg['ssa_training']['detach_scorer_emb']:
        raise ValueError('Recovery and main scorer embedding policies disagree')
    if args.ste_temp != cfg['model']['reader']['ste_temp']:
        raise ValueError('Recovery and reader STE temperatures disagree')
    if args.quest_topk and not args.quest_shadow:
        raise ValueError('Quest top-K requires quest_shadow for the bound computation')
    if args.recovery_rescore:
        raise ValueError('Recovery rescore is not implemented by this adapter')
    if args.rank_weight:
        raise ValueError('Bounded recovery requires rank_weight=0')
    args.grad_checkpoint = cfg['grad_checkpoint']
    return args


def all_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def gather(value):
    if not dist.is_initialized():
        return [value]
    out = [None] * dist.get_world_size(); dist.all_gather_object(out, value)
    return out


def sum_gradients(parameters):
    if not dist.is_initialized():
        return
    params = [p for p in parameters if p.requires_grad]
    present = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
    all_sum(present)
    for p, used in zip(params, present.tolist()):
        if used:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            all_sum(p.grad)


def source_identity():
    root = Path(__file__).resolve().parents[2]
    paths = [*root.joinpath('needle_task').glob('*.py'), *root.joinpath('needle_task/slm').glob('*.py'),
             *root.joinpath('experiments').glob('*.py'), root/'experiments/diagnostics/quest_replay.py']
    packages = {}
    for name in ('torch','numpy','transformers','datasets','flash-linear-attention','triton','wandb'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    snapshot = root/'.slm-source.json'
    if snapshot.exists():
        metadata = json.loads(snapshot.read_text())
        commit = metadata.get('base_commit') or metadata['commit']
    elif (root/'.git').exists():
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    else:  # a downloaded archive: the file hashes below identify the code
        commit = None
    return dict(commit=commit,
                files={str(p.relative_to(root)): file_hash(p) for p in sorted(paths)},
                packages=packages, cuda=torch.version.cuda)


def phase_options(cfg, schedule, progress, next_progress, hard_steps):
    if cfg['model']['architecture'] != 'ssa':
        return None
    p = cfg['ssa_training']; soft = progress < schedule.soft_end
    anneal = None
    if soft:
        # Use the update endpoint: the final soft update reaches lambda=1 and tau_min.
        f = next_progress / schedule.soft_end
        tau = cfg['model']['reader']['ste_temp']
        support = ((math.log(f/2) if f else -math.inf) if p['support_mode']=='step'
                   else -100+f*(math.log(.5)+100)) if p['support'] else None
        anneal = (f, tau*(p['tau_min']/tau)**f, p['ghost_decay'],
                  1+(p['gain_max']-1)*f, support, p['support_mode']=='step')
    return dict(anneal=anneal, read_ste=p['read_ste'], ste_centered=p['ste_centered'],
                detach_scorer_emb=p['detach_scorer_emb'],
                sample_temp=0. if soft else p['sample_temp']*p['sample_decay']**(hard_steps//p['sample_decay_steps']))


def learning_rate(opt, step, steps):
    if step <= opt['warmup_steps']:
        return opt['lr']*step/max(1, opt['warmup_steps'])
    fraction = (step-opt['warmup_steps'])/max(1, steps-opt['warmup_steps'])
    return opt['lr']*(opt['min_lr_ratio']+(1-opt['min_lr_ratio'])*.5*(1+math.cos(math.pi*fraction)))


def distillation_loss(scores, candidates, mass, temperature):
    from experiments.token_train import MASS_EPS
    target = mass.gather(1, candidates.flatten(1)).view_as(scores)
    target = torch.softmax((target+MASS_EPS).log()/temperature, -1)
    per_row = F.kl_div(scores.log_softmax(-1), target, reduction='none').sum(-1).mean(-1)
    return (per_row*(mass.sum(-1)>0)).mean()


def reduce_supervised_loss(losses, labels, *, reduction, global_targets, global_rows):
    if reduction == 'global_supervised_token_mean':
        return losses.sum()/global_targets
    if reduction != 'global_example_mean':
        raise ValueError('Unknown supervised loss reduction')
    valid = labels != -100
    counts = valid.sum(1)
    if (counts == 0).any():
        raise ValueError('Every fine-tuning example needs supervised targets')
    return ((losses*valid).sum(1)/counts).sum()/global_rows


def train(cfg, output, *, device, resume=False, init_checkpoint=None, stop_after=None,
          expected_parent_sha256=None, expected_config_identity=None, expected_corpus_identity=None,
          io_policy=None):
    if expected_config_identity is not None and fingerprint(cfg) != expected_config_identity:
        raise ValueError('Run config identity differs from the expected plan')
    if expected_parent_sha256 is not None and not (init_checkpoint or resume):
        raise ValueError('Expected parent SHA256 requires initialization or resume')
    schedule = validate_run(cfg)
    from .diagnostic_options import options, trim_padding
    trim_diagnostic, optimizer_policy = options(cfg)
    trim_diagnostic = trim_diagnostic or learned.trims_padding(cfg)   # DCP/DMS: a declared change of that chain
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    device = torch.device(device)
    if cfg['precision']=='bfloat16' and (device.type!='cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('Production bfloat16 requires a supported CUDA device')
    autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16) if cfg['precision']=='bfloat16' else nullcontext()
    if cfg['stage']=='finetune' and not (resume or init_checkpoint or qwen_retrofit.is_qwen(cfg)):  # Qwen weights come from Hugging Face
        raise ValueError('Fine-tuning requires a pretrained checkpoint')
    if resume and init_checkpoint:
        raise ValueError('Resume and fine-tuning initialization are distinct operations')
    if qwen_retrofit.is_continuation(cfg) and not (resume or init_checkpoint):
        raise ValueError('A Qwen retrofit continuation starts from its parent checkpoint')
    corpus = (TokenCorpus if cfg['stage']=='pretrain' else ExampleCorpus)(cfg['data'], verify=rank==0)
    validate_fresh_corpus(corpus,cfg)
    if expected_corpus_identity is not None and corpus.identity != expected_corpus_identity:
        raise ValueError('Corpus identity differs from the expected plan')
    if cfg['stage']=='pretrain' and (corpus.manifest['kind']!='tokens' or len(corpus.tokens)<schedule.limit):
        raise ValueError('Pretraining corpus must cover the complete input-token budget')
    content_budget = cfg['protocol'].get('budget_unit') == 'content_tokens'
    input_ends = None
    if content_budget:
        if corpus.content_offsets is None or corpus.manifest['content_tokens'] != schedule.limit:
            raise ValueError('Pretraining corpus must exactly cover the declared content-token budget')
        input_ends = schedule.input_endpoints(len(corpus.tokens), corpus.input_offset_at_content(schedule.soft_end))
    total_steps = len(input_ends) if input_ends is not None else schedule.steps
    r = cfg['model']['reader']; vocab = r['vocab_size']
    if corpus.manifest['vocab_size'] != vocab:
        raise ValueError('Corpus and model vocabularies differ')
    if cfg['stage']=='finetune' and (corpus.offsets[1:]-corpus.offsets[:-1]).max()>cfg['context']:
        raise ValueError('Fine-tuning example exceeds context; truncation is forbidden')
    context_policy = cfg['protocol'].get('context_language_loss')
    context_flags = context_task_flags(corpus, cfg) if context_policy else None
    recovery_tasks = load_task_names(corpus, cfg)
    quota = cfg['protocol'].get('family_recovery_quota', False)
    if type(quota) is not bool:
        raise ValueError('family_recovery_quota must be a boolean')
    if quota:
        if (cfg['model']['architecture'] != 'ssa' or (cfg['family'] != 'multitask' and not is_matched(cfg))
                or recovery_tasks is None or cfg['global_batch_tokens']//cfg['context'] != 64):
            raise ValueError('Family quotas require SSA multitask metadata and batch 64')
        for task in set(recovery_tasks):
            task_family(task)
    if cfg['family'] == 'multitask' and context_policy is None:
        from .evaluate import _records
        records = _records(corpus)
        tasks = set(cfg['protocol']['tasks'])
        if (any(not isinstance(row, dict) or not isinstance(row.get('task'), str)
                or row['task'] not in tasks for row in records)
                or {row['task'] for row in records} != tasks):
            raise ValueError('Every example must name a declared task, with exact multitask coverage')
    if cfg['family']=='ruler' and context_policy is None:
        from .evaluate import _records
        from .prepare import RULER_TASKS
        records = _records(corpus)
        tasks = set(cfg['protocol'].get('tasks', RULER_TASKS))
        if (any(not isinstance(row, dict) or not isinstance(row.get('task'), str)
                or row['task'] not in tasks for row in records)
                or {row['task'] for row in records} != tasks):
            raise ValueError('RULER fine-tuning requires exact task coverage; omitted tasks means all 13')
    if cfg['context'] > r.get('max_seq_len', r.get('max_position_embeddings')):
        raise ValueError('Training context exceeds configured model context')
    output = Path(output); latest = output/'latest.pt'
    ck = torch.load(latest, map_location='cpu', weights_only=False) if resume else None
    parent_weights = None
    parent = ck['provenance']['parent'] if ck else None
    if init_checkpoint:
        with Path(init_checkpoint).open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
            if expected_parent_sha256 is not None and digest != expected_parent_sha256:
                raise ValueError('Parent checkpoint SHA256 differs from the expected plan')
            source.seek(0)
            parent_weights = torch.load(source, map_location='cpu', weights_only=False)
        parent = dict(path=str(Path(init_checkpoint).resolve()), sha256=digest,
                      tokens=parent_weights['tokens'], step=parent_weights['step'])
        if learned.is_learned(cfg) and not is_refinement(cfg):
            learned.validate_parent(parent_weights, cfg)       # the pilot; later stages dispatch through refinement
        if is_refinement(cfg) or scorer_refinement.is_refinement(cfg):
            (validate_refinement_parent if is_refinement(cfg) else scorer_refinement.validate_parent)(parent_weights, cfg)
            parent.update(stage='finetune', identity=parent_weights['identity'],
                          config_identity=fingerprint(parent_weights['config']))
        if is_continuation(cfg):
            validate_continuation_parent(parent_weights, cfg)
            parent.update(stage='finetune', identity=parent_weights['identity'],
                          config_identity=fingerprint(parent_weights['config']))
        if scorer_retrofit.is_retrofit(cfg):
            scorer_retrofit.validate_parent(parent_weights, cfg)
            parent.update(stage='finetune', identity=parent_weights['identity'],
                          config_identity=fingerprint(parent_weights['config']))
        if qwen_retrofit.is_continuation(cfg):    # a finished first-stage run
            qwen_retrofit.validate_parent(parent_weights, cfg)
            parent.update(stage='finetune', identity=parent_weights['identity'],
                          config_identity=fingerprint(parent_weights['config']))
    if expected_parent_sha256 is not None and (parent or {}).get('sha256') != expected_parent_sha256:
        raise ValueError('Parent checkpoint SHA256 differs from the expected plan')
    source = source_identity()
    cadence, identity_source = None, source
    if io_policy:
        from .io_policy import Observations, resolve_policy
        cadence, identity_source = resolve_policy(io_policy, cfg, output, source, ck)
    identity = fingerprint(dict(config=cfg, corpus=corpus.identity, source=identity_source, world_size=world, parent=parent))
    if ck and ck['identity'] != identity:
        raise ValueError('Resume identity mismatch (config, data, source, runtime or world size changed)')
    if rank == 0:
        intent_file = output/'intent.json'
        if intent_file.exists():
            intent = json.loads(intent_file.read_text())
            if intent['identity'] != identity:
                raise ValueError('Run intent identity mismatch before checkpoint initialization')
            if not resume and latest.exists():
                raise FileExistsError('A checkpoint already exists; resume this run explicitly')
        else:
            if not resume and output.exists() and any(output.iterdir()):
                raise FileExistsError(f'Fresh run output must be empty: {output}')
            output.mkdir(parents=True, exist_ok=True)
            intent = dict(identity=identity, wandb_id=ck['wandb_id'] if ck else uuid.uuid4().hex)
            atomic_json(intent_file, intent)
    if dist.is_initialized():
        dist.barrier()
    intent = json.loads((output/'intent.json').read_text())
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    model = (qwen_retrofit.make_model(cfg) if qwen_retrofit.is_qwen(cfg) else make_model(cfg['model'])).to(device)
    offset = learned.update_offset(cfg)    # DCP/DMS: cumulative post-training updates before this stage
    initial_optimizer, initial_hard_steps = None, 0
    if init_checkpoint and scorer_retrofit.is_retrofit(cfg):
        scorer_retrofit.load_parent(model, parent_weights, cfg)
        del parent_weights
    elif init_checkpoint and qwen_retrofit.is_continuation(cfg):
        qwen_retrofit.load_checkpoint(model, parent_weights)     # the parent's trained scorer on the same frozen reader
        del parent_weights
    elif init_checkpoint:
        a, b = json.loads(json.dumps(parent_weights['config']['model'])), json.loads(json.dumps(cfg['model']))
        if cfg['protocol'].get('attention_window_policy') == PROFILE:
            normalize_transfer(parent_weights['config'], cfg, a, b)
        if cfg['protocol'].get('attention_window_policy') == 'match_pretraining_context':
            window = (parent_weights['config']['context'] if parent_weights['config']['stage'] == 'pretrain'
                      else a['reader'].get('attention_window', 0))
            if (a['architecture'] != 'transformer' or b['architecture'] != 'transformer'
                    or type(window) is not int or window <= 0
                    or b['reader'].get('attention_window') != window
                    or a['reader'].get('attention_window', 0) not in (0, window)):
                raise ValueError('Task attention window must match the original pretraining context')
            a['reader']['attention_window'] = window
        for value in (a, b):
            value['reader'].pop('max_seq_len', None); value['reader'].pop('max_position_embeddings', None)
        if 'slot_bias_ablation' in cfg['protocol']:
            from .slot_bias_ablation import reference_config
            reference_config(cfg)
            b['reader']['seg_bias']=True
        if rebuttal_ablation.arm(cfg) in ('entry_scores', 'chunk_scores'):
            b['scorer'].pop('mode')                   # the parent's weights; only the score mode differs
        expected_stage = ('finetune' if is_continuation(cfg) or is_refinement(cfg) or scorer_refinement.is_refinement(cfg)
                          else 'pretrain')
        gates = learned.is_learned(cfg) and a['architecture'] == 'transformer'   # pilot: new DCP/DMS gates
        if gates:
            a = dict(b, reader=a['reader'])
        if a != b or parent_weights['config']['stage'] != expected_stage:
            raise ValueError('Fine-tuning must load the same pretrained architecture and learned parameters')
        if gates:
            missing, unexpected = model.load_state_dict(parent_weights['model'], strict=False)
            if unexpected or not missing or any('.eviction.' not in name for name in missing):
                raise ValueError('Only the new eviction gates may be absent from the pretrained Transformer')
        else:
            model.load_state_dict(parent_weights['model'], strict=True)
        if is_continuation(cfg) or is_matched(cfg):
            if optimizer_policy == 'preserve':  # 'reset' only in the k-hop learning diagnostic
                initial_optimizer = parent_weights['optimizer']
            initial_hard_steps = parent_weights['hard_steps']
        del parent_weights
    configure_trainable(model, cfg, completed_steps=0)
    scorer_refinement.configure_trainable(model, cfg)
    scorer_retrofit.configure_trainable(model, cfg)
    opt = cfg['optimizer']
    yes, no = [], []
    decay_names = None
    if opt['decay'] == 'hf_trainer':
        # Exact Transformers 4.57.6 Trainer rule used by the pinned HOLA recipe.
        from transformers.trainer_pt_utils import get_parameter_names
        decay_names = set(get_parameter_names(model, [torch.nn.LayerNorm],
            [r'bias', r'layernorm', r'rmsnorm', r'(?:^|\.)norm(?:$|\.)', r'_norm(?:$|\.)']))
    for name, p in model.named_parameters():
        if p.requires_grad:
            skip = (name not in decay_names if decay_names is not None else
                    getattr(p, '_no_weight_decay', False) or (opt['decay']=='matrix' and p.ndim<2))
            (no if skip else yes).append(p)
    groups = (optimizer_groups(model, cfg, decay_names) if is_refinement(cfg) else
              [dict(params=yes, weight_decay=opt['weight_decay']), dict(params=no, weight_decay=0.)])
    optimizer = torch.optim.AdamW(groups, lr=opt['lr'],
                                 betas=tuple(opt['betas']), eps=opt['eps'], fused=device.type=='cuda')
    step = tokens = input_tokens = examples = hard_steps = window_rows = 0
    hard_steps = initial_hard_steps
    if initial_optimizer is not None:
        optimizer.load_state_dict(initial_optimizer)
        optimizer_scales(optimizer,cfg,initialize=True)
        validate_optimizer_scales(optimizer,cfg)
        validate_baseline_scales(optimizer,cfg)
        hard_steps = initial_hard_steps
        del initial_optimizer
    content_tokens = 0 if corpus.content_offsets is not None else None
    history, buffer = [], []
    if ck:
        (qwen_retrofit.load_checkpoint(model, ck) if qwen_retrofit.is_qwen(cfg) else model.load_state_dict(ck['model'], strict=True))
        optimizer.load_state_dict(ck['optimizer'])
        optimizer_scales(optimizer,cfg,initialize=False)
        validate_optimizer_scales(optimizer,cfg)
        validate_baseline_scales(optimizer,cfg)
        step, tokens, examples, hard_steps = (ck[k] for k in ('step', 'tokens', 'examples', 'hard_steps'))
        input_tokens = ck.get('input_tokens', tokens)
        content_tokens = ck.get('content_tokens', content_tokens)
        history, parent, window_rows = ck['history'], ck['provenance']['parent'], ck['window_rows']
        state = ck['rank_states'][rank]; buffer = state['recovery_buffer']
        set_rng_state(state['rng'])
    else:
        torch.manual_seed(cfg['seed']+rank); random.seed(cfg['seed']+rank); np.random.seed(cfg['seed']+rank)
    configure_trainable(model, cfg, completed_steps=step)
    if ck:
        checkpoint_state(model, cfg, completed_steps=step)
    if ck and rank == 0:
        scorer_refinement.verify_frozen(model, cfg)
        scorer_retrofit.verify_frozen(model, cfg)
    model.train(); output.mkdir(parents=True, exist_ok=True)
    args = (recovery_args(cfg['ssa_training']['recovery'], cfg) if cfg['ssa_training'] is not None
            and cfg['ssa_training']['recovery'] is not None else None)
    provenance = dict(source=source, corpus=corpus.identity, corpus_manifest=corpus.manifest,
                      parent=parent, world_size=world,
                      parameter_count=qwen_retrofit.parameter_count(model) if qwen_retrofit.is_qwen(cfg) else parameter_count(cfg['model']))
    if scorer_refinement.is_refinement(cfg) or scorer_retrofit.is_retrofit(cfg):  # the frozen-reader runs also recorded the trainable count
        provenance['parameter_count'] = dict(provenance['parameter_count'],
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if cadence:
        provenance.update(io_policy=cadence, identity_source=identity_source)
    wandb_id = intent['wandb_id']
    observations = Observations(output, history) if cadence and rank == 0 else None
    run = Tracking(output, cfg, wandb_id, history=observations.events if observations else history) if rank==0 and cfg['wandb'] is not None else None
    def heartbeat():
        if rank == 0:
            (output/'progress').touch()
            if run is not None:
                run.progress()
    def checkpoint():
        started = time.monotonic()
        states = gather(dict(rng=rng_state(), recovery_buffer=buffer))
        payload = dict(config=cfg, identity=identity,
            model=qwen_retrofit.scorer_state(model) if qwen_retrofit.is_qwen(cfg) else model.state_dict(), optimizer=optimizer.state_dict(),
            step=step, tokens=tokens, input_tokens=input_tokens, content_tokens=content_tokens,
            total_steps=total_steps, examples=examples, hard_steps=hard_steps, window_rows=window_rows,
            rank_states=states, history=history, provenance=provenance, wandb_id=wandb_id)
        if rank==0:
            scorer_refinement.verify_frozen(model, cfg)
            scorer_retrofit.verify_frozen(model, cfg)
            if qwen_retrofit.is_qwen(cfg):       # scorer-only checkpoint; the reader is identified by revision and hash
                payload[qwen_retrofit.KEY] = qwen_retrofit.verify_frozen(model, cfg, rehash=step == total_steps)
            refinement = checkpoint_state(model, cfg, completed_steps=step)
            if refinement is not None:
                payload['refinement'] = refinement
            save_resume(latest, payload)
            archive = (step % cadence['retain_every'] == 0 or step == total_steps or
                       (tokens == schedule.soft_end if schedule.total_tokens is not None else step == schedule.soft_end)) if cadence else True
            if (cfg['retain_checkpoints'] and (archive or freeze_boundary(cfg, step))) or (tokens == schedule.soft_end and cfg['stage']=='pretrain'):
                retained = output/f'step-{step:08d}.pt'
                if not retained.exists():
                    os.link(latest, retained)
            atomic_json(output/'metrics.json', history)
            if observations:
                observations.commit(history)
            if run is not None:
                run.submit(observations.events if observations else history)
            print(json.dumps(history[-1] if history else {'step': step}), flush=True)
        if dist.is_initialized():
            dist.barrier()
        if rank == 0 and cadence:
            with (output/'checkpoint-times.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, seconds=time.monotonic()-started))+'\n')
        heartbeat()
        return payload
    completed = False
    try:
        if ck is None:
            ck = checkpoint()
        while step < total_steps:
            configure_trainable(model, cfg, completed_steps=step)
            progress = tokens if schedule.total_tokens is not None else step
            take = (input_ends[step]-input_tokens if content_budget else schedule.next_tokens(tokens)
                    if schedule.total_tokens is not None else cfg['global_batch_tokens'])
            next_progress = (corpus.content_count_at(input_tokens+take) if content_budget else
                             tokens+take if schedule.total_tokens is not None else step+1)
            phase = phase_options(cfg, schedule, progress, next_progress, hard_steps)
            is_hard = progress >= schedule.soft_end
            rows = math.ceil(take/cfg['context']); micro = cfg['micro_batch_size']
            batches = []
            for group in range(math.ceil(rows/(micro*world))):
                row = (group*world+rank)*micro; n = max(0, min(micro, rows-row))
                if not n:
                    continue
                if schedule.total_tokens is not None:
                    count = min(n*cfg['context'], take-row*cfg['context'])
                    batch = corpus.batch(input_tokens+row*cfg['context'], n, cfg['context'], count)
                else:
                    batch = corpus.batch(examples+row, n, cfg['context'])
                batches.append((row, batch))
            counts = torch.tensor([sum((b[1][:,1:]!=-100).sum().item() for _,b in batches),
                                   sum(b[2].sum().item() for _,b in batches)], device=device, dtype=torch.long)
            all_sum(counts); target_count, input_count = counts.tolist()
            if cfg['stage']=='pretrain' and input_count != take:
                raise RuntimeError('Distributed input accounting disagrees with the update plan')
            if not target_count:
                raise ValueError('Update has no causal targets; choose a budget/context partition with supervision')
            optimizer.zero_grad(set_to_none=True)
            if offset is not None:
                model.reader.set_update(offset + step)
                eviction_sums = torch.zeros(2, device=device, dtype=torch.float64)   # loss terms, kept/evicted fraction
            main_sum = torch.zeros((), device=device, dtype=torch.float64)
            objective_sum = torch.zeros_like(main_sum)
            language_sum = torch.zeros_like(main_sum); language_targets = language_examples = 0
            content_sum = torch.zeros_like(main_sum); content_targets = 0
            distillation_microbatches = 0
            row_data = []
            for row, cpu_batch in batches:
                if trim_diagnostic:cpu_batch = trim_padding(*cpu_batch)
                ids, labels, mask = (t.to(device) for t in cpu_batch)
                with autocast():
                    policy = cfg['ssa_training']
                    distill = bool(policy and policy['distill_weight'] and not is_hard)
                    picked = None
                    if distill:
                        from experiments.token_train import anneal_logw, annealed_attention_mass
                        logits, mem, _, _, scores = model(ids, attention_mask=mask, phase=phase,
                                                        grad_checkpoint=cfg['grad_checkpoint'], return_aux=True)
                    else:
                        with qwen_retrofit.supervised_positions(model, labels, cfg) as picked:   # None unless the Qwen option is on
                            logits = model(ids, attention_mask=mask, phase=phase, grad_checkpoint=cfg['grad_checkpoint'])
                    if picked is not None:
                        losses = qwen_retrofit.supervised_cross_entropy(logits, labels, *picked)
                    elif context_policy:
                        eligible = torch.as_tensor(context_flags[(examples+row+np.arange(ids.size(0))) % len(context_flags)], device=device)
                        losses, text_loss, text_targets = mixed_cross_entropy(logits, ids, labels, mask, eligible, global_rows=rows)
                        language_sum += text_loss.detach().double()
                        language_targets += text_targets; language_examples += int(eligible.sum().item())
                    else:
                        losses = F.cross_entropy(logits[:,:-1].float().reshape(-1,vocab), labels[:,1:].reshape(-1),
                                                 reduction='none', ignore_index=-100).reshape(ids.size(0),-1)
                    loss = reduce_supervised_loss(losses, labels[:,1:],
                        reduction=cfg['protocol'].get('loss_reduction', 'global_supervised_token_mean'),
                        global_targets=target_count, global_rows=rows)
                    objective_sum += loss.detach().double()
                    if context_policy:
                        loss = loss + context_policy['weight'] * text_loss
                    if offset is not None:      # per-row DCP gamma*mean(I) or DMS max(target - evicted, 0), example mean
                        from ..learned_eviction import penalty as eviction_penalty
                        terms, eviction_logged = eviction_penalty(model.reader, offset + step)
                        loss = loss + terms.sum() / rows
                        eviction_sums += torch.stack([terms.detach().sum(),
                                                      model.reader.eviction_stats['fraction'].detach().sum()]).double()
                    if distill and scores.numel():
                        logw = anneal_logw(scores.detach().permute(1, 0, 2), mem, model.reader.cfg,
                                           mem.residents.size(1), *phase['anneal'])
                        mass = annealed_attention_mass(model.reader, ids, labels!=-100, logw, membership=mem)
                        # Inherited gate: LM targets start in chunk zero, so their teacher
                        # has no retainable past. Do not train toward a uniform zero-mass target.
                        if bool(mass.sum() > 0):
                            distillation_microbatches += 1
                            loss = loss + policy['distill_weight']*ids.size(0)/rows*distillation_loss(
                                scores.permute(1, 0, 2), mem.cands, mass, policy['distill_temp'])
                loss.backward(); main_sum += losses.detach().double().sum()
                if corpus.content_offsets is not None:
                    content_mask = labels[:,1:] != -100
                    for token_id in corpus.content_excluded_ids:
                        content_mask &= labels[:,1:] != token_id
                    content_sum += losses.detach().double()[content_mask].sum()
                    content_targets += int(content_mask.sum())
                heartbeat()
                if args and is_hard:
                    per_row = losses.detach().sum(1)/(labels[:,1:]!=-100).sum(1).clamp_min(1)
                    row_data.extend((row+i, float(per_row[i]), *(t[i:i+1].cpu() for t in (ids,labels)))
                                    for i in range(ids.size(0)) if (labels[i,1:]!=-100).any())
            recovered = searched = 0
            selected_tasks, recovered_tasks = {}, {}
            quota_allocation = None
            if args and is_hard:
                records = sorted([v for part in gather([(i, loss) for i,loss,_,_ in row_data]) for v in part])
                cap = args.recovery_max or max(1, int(len(records)*args.recovery_frac))
                eligible = records if args.trigger_mode=='rank' else [(i,v) for i,v in records if v>args.recovery_trigger]
                if quota:
                    tasks = {i: recovery_tasks[(examples+i) % len(recovery_tasks)] for i,_ in eligible}
                    selected = select_recovery_rows(eligible, cap, tasks=tasks, hard_steps=hard_steps)
                    quota_allocation = recovery_allocation(selected, tasks=tasks, hard_steps=hard_steps)
                else:
                    selected = {i for i,_ in sorted(eligible, key=lambda v:(-v[1],v[0]))[:cap]}
                from experiments.token_train import recovery_item
                for i, _, ids, labels in row_data:
                    if i in selected:
                        item = recovery_item(ids, labels!=-100, [[]], target_ids=torch.where(labels>=0,labels,ids))
                        buffer.append(tag_item(item, recovery_tasks, examples+i, selected_tasks))
                window_rows += len(records)
                if (hard_steps+1)%args.recovery_defer==0 or step+1==total_steps:
                    bank = [item for part in gather(buffer) for item in part]
                    if bank:
                        from .recovery import bounded_recovery
                        out = bounded_recovery(model, bank, args, device, norm_n=window_rows,
                            sample_temp=phase['sample_temp'], micro_batch_size=micro,
                            autocast=autocast, progress_callback=heartbeat, distributed=True)
                        recovered, searched = out['recovered'], out['buffered']
                        recovered_tasks = out.get('task_counts', {})
                    buffer.clear(); window_rows = 0
            sum_gradients(model.parameters())
            refinement_stats, scorer_before = before_update(model, cfg)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), opt['clip_norm'], error_if_nonfinite=True)
            lr = learning_rate(opt, step+1, total_steps)
            for group in optimizer.param_groups:
                group['lr'] = lr*group.get('lr_scale', 1.)
            optimizer.step(); step += 1; input_tokens += input_count; examples += rows; hard_steps += int(is_hard)
            after_update(model, optimizer, refinement_stats, scorer_before)
            content_tokens = corpus.content_count_at(input_tokens) if corpus.content_offsets is not None and cfg['stage']=='pretrain' else None
            tokens = content_tokens if content_budget else input_tokens
            stats = all_sum(torch.tensor([main_sum.item(), recovered, searched, content_sum.item(), content_targets, objective_sum.item(), language_sum.item(), language_targets, language_examples, distillation_microbatches],
                                         dtype=torch.float64, device=device)).tolist()
            history.append(dict(step=step, tokens=tokens, input_tokens=input_tokens, content_tokens=content_tokens,
                                targets=target_count, nll=stats[0]/target_count,
                                supervised_loss=stats[5],
                                language_loss=stats[0]/target_count if cfg['stage']=='pretrain' else None,
                                content_language_loss=stats[3]/stats[4] if stats[4] else None,
                                content_targets=int(stats[4]) if corpus.content_offsets is not None else None,
                                phase='hard' if is_hard else 'soft', lr=lr, grad_norm=float(norm),
                                recovered=stats[1], buffered_rows=stats[2]))
            history[-1].update(refinement_stats)
            if offset is not None:
                totals = all_sum(eviction_sums).tolist()
                history[-1].update({'eviction_update': offset + step - 1, 'eviction_loss': totals[0] / rows,
                                    'eviction_fraction': totals[1] / rows,
                                    **{'eviction_' + k: v for k, v in eviction_logged.items() if k in ('alpha', 'target_evicted')}})
            history[-1]['distillation_microbatches'] = int(stats[9])
            if quota:
                history[-1]['family_recovery_allocation'] = quota_allocation
            if recovery_tasks is not None:
                history[-1]['task_recovery'] = reduce_counts(cfg['protocol']['tasks'], selected_tasks, recovered_tasks, device)
            if context_policy:
                history[-1].update(context_language_loss=stats[6]*rows/stats[8] if stats[8] else None,
                    context_language_contribution=stats[6], context_language_targets=int(stats[7]),
                    context_language_examples=int(stats[8]),
                    task_plus_language_loss=stats[5]+context_policy['weight']*stats[6])
            stop = all_sum(torch.tensor(int(bool(stop_requested()) or (stop_after is not None and step>=stop_after)), device=device)).item()
            boundary = tokens == schedule.soft_end if schedule.total_tokens is not None else step == schedule.soft_end
            boundary = boundary or freeze_boundary(cfg, step)
            every = cadence['checkpoint_every'] if cadence else cfg['checkpoint_every']
            archive_due = cadence and step % cadence['retain_every'] == 0
            if step==1 or step%every==0 or step==total_steps or boundary or stop or archive_due:
                ck = checkpoint()
            if observations and step % cadence['metrics_every'] == 0:
                observations.observe(history[-1], checkpoint_step=ck['step'])
                if run is not None:
                    run.submit(observations.events)
            if stop:
                break
        completed = ck['step'] == total_steps
    finally:
        if run is not None:
            run.close(completed=completed)

    return ck


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', required=True, choices=('cpu','cuda'))
    p.add_argument('--resume', action='store_true'); p.add_argument('--init-checkpoint')
    p.add_argument('--init-checkpoint-sha256', '--expected-parent-sha256', dest='expected_parent_sha256')
    p.add_argument('--expected-config-identity'); p.add_argument('--expected-corpus-identity')
    p.add_argument('--stop-after', type=int)
    p.add_argument('--io-policy', help='Explicit, hash-pinned operational cadence and source migration')
    a = p.parse_args(argv); install_stop_handlers()
    if int(os.environ.get('WORLD_SIZE','1'))>1:
        if a.device=='cuda':
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl' if a.device=='cuda' else 'gloo', timeout=timedelta(minutes=30))
    try:
        ck = train(json.loads(Path(a.config).read_text()), a.output, device=a.device,
                   resume=a.resume, init_checkpoint=a.init_checkpoint, stop_after=a.stop_after,
                   expected_parent_sha256=a.expected_parent_sha256,
                   expected_config_identity=a.expected_config_identity,
                   expected_corpus_identity=a.expected_corpus_identity, io_policy=a.io_policy)
        if ck['step'] < ck['total_steps']:
            raise SystemExit(75)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
