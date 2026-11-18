"""Grouped SSA: source soft warmup, hard STE and deferred one-group credit.

The outer trainer owns data, optimizer, LR, hard evaluation and RNG checkpointing.
This protocol owns only SSA training and epoch-boundary schedule state. Recovery
credits are summed, each normalized by examples in its flush window; the caller
must explicitly choose group scheduling and soft-distillation weights.
"""
import argparse
import copy
import math

import torch
from torch.nn import functional as F

from experiments import token_train as source
from ..data import answer_targets
from ..retrieval import anchor_window, failure_inputs
from ..ssa import SSABackbone
from ..ssa_parallel import reader_eval, standardize_scores
from .thesis_conditioned_scorer import replay_group_batch
from .thesis_grouped_distillation import group_attention_mass, group_distillation, native_teacher_mixers
from .thesis_grouped_recovery import recover_group
from .thesis_grouped_ssa import GroupedOutput, GroupedSSALM
from .thesis_ssa import validate_attention_tiling


class GroupedTraining:
    def __init__(self, ssa_args, *, group_schedule, group_weights, preserve_soft_bias,
                 replay_tile_rows=None, reader_query_tile=None, checkpoint_tiles=False):
        validate_attention_tiling(reader_query_tile,checkpoint_tiles)
        if checkpoint_tiles and replay_tile_rows is None:
            raise ValueError('Tile checkpointing requires an explicit replay tile row limit')
        if replay_tile_rows is not None and (type(replay_tile_rows) is not int or replay_tile_rows < 1):
            raise ValueError('Replay tile rows must be a positive integer or None')
        self.execution = dict(replay_tile_rows=replay_tile_rows,reader_query_tile=reader_query_tile,
                              checkpoint_tiles=checkpoint_tiles)
        if group_schedule not in ('rotate_flush','all') or type(preserve_soft_bias) is not bool:
            raise ValueError('Explicit group schedule and soft slot-bias policy required')
        if (not isinstance(group_weights,torch.Tensor) or group_weights.ndim != 1 or
                group_weights.requires_grad or not torch.isfinite(group_weights).all() or (group_weights < 0).any()):
            raise ValueError('Explicit detached finite nonnegative group weights required')
        self.args = copy.deepcopy(ssa_args)
        self.group_schedule = group_schedule
        self.group_weights = group_weights.detach().cpu().clone()
        self.preserve_soft_bias = preserve_soft_bias
        self.group_cursor = self.epoch = self.observed_epoch = 0
        self.live = [0,0,0]
        self.anneal = None
        self.hard_epoch = 0
        self.recovery_on = False
        self.last_metrics = {}
        self._validate()
        a = self.args
        task_soft = ((3*a.language_stage_epochs+1,3*a.language_stage_epochs+a.anneal_task_soft_epochs)
                     if a.anneal_task_soft_epochs else None)
        self.saw = source.SawtoothAnneal(round(a.anneal_frac*a.epochs),a.epochs,
            a.anneal_restarts,a.anneal_restart_epochs,a.anneal_gate_ratio,a.anneal_gate_floor,
            a.anneal_gate_patience,a.anneal_soft_cap,task_soft)

    def _validate(self):
        a = self.args
        unsupported = ('scorer_ema_decay','split_opt','distill_frac','oracle_warmup','oracle_membership',
            'retrieve','retrieve_propose','head_nominate','head_decide','anneal_head_weight',
            'corrected_weight','confirm_weight','evict_explore_budget','recovery_rescore',
            'search_topk','search_first','search_spread','cuda_graphs','diagnostic_every','diag_grads',
            'profile','train_retention_gate','infer_topk','init_ckpt','noise_every')
        enabled = [k for k in unsupported if getattr(a,k,False)]
        if a.scorer_grad_clip is not None:
            enabled.append('scorer_grad_clip')
        if a.scorer_mode != 'semi' or a.evict_mode != 'learned':
            enabled.append('scorer_mode/evict_mode')
        if enabled:
            raise ValueError('Grouped protocol unsupported enabled options: '+', '.join(enabled))
        if a.recovery_defer < 1:
            raise ValueError('Grouped protocol requires positive deferred recovery interval')
        source.validate_args(a)
        S = round(a.anneal_frac*a.epochs)
        if not 0 <= a.anneal_frac < 1 or (a.anneal_frac and S < 1):
            raise ValueError('Soft fraction must produce a nonempty soft phase and leave a hard phase')
        if not 0 <= a.anneal_ghost_decay < 1 or not 0 < a.anneal_tau_min <= a.ste_temp:
            raise ValueError('Invalid soft hazard/temperature')
        if (a.anneal_distill_weight or a.anneal_support) and not S:
            raise ValueError('Soft teacher/support requires a soft phase')
        if a.anneal_support_mode != 'cumulative' and not a.anneal_support:
            raise ValueError('Support mode requires support enabled')
        if a.anneal_restarts and (not S or not a.anneal_soft_eval or not 0 < a.anneal_soft_cap <= .9):
            raise ValueError('Soft restarts require a soft phase, soft evaluation and a valid cap')
        if a.anneal_distill_temp <= 0:
            raise ValueError('Teacher temperature must be positive')

    def _configuration(self):
        # Operational paths/logging can change on resume; scientific settings cannot.
        ignored = {'resume','save_dir','init_ckpt','exit_after_epoch','ckpt_every','device',
                   'wandb','wandb_project','wandb_entity','wandb_name','wandb_mode'}
        return dict(args={k:v for k,v in vars(self.args).items() if k not in ignored},
                    group_schedule=self.group_schedule,group_weights=self.group_weights.tolist(),
                    preserve_soft_bias=self.preserve_soft_bias,execution=self.execution.copy())

    def bind(self, model, args, resume_state):
        for key,expected in self._configuration()['args'].items():
            if hasattr(args,key):
                actual = getattr(args,key)
                if key == 'curriculum_mem_chunks':
                    actual,expected = actual or None,expected or None
                if actual != expected:
                    raise ValueError(f'Outer trainer and SSA protocol configuration differ: {key}')
        grouped = getattr(model,'grouped',None)
        if not isinstance(grouped,GroupedSSALM):
            raise ValueError('Grouped training protocol requires GroupedSSALM')
        if not isinstance(grouped.reader,SSABackbone):
            native_teacher_mixers(grouped)  # Fail before training if the native objective graph differs.
            if self.args.quest_shadow:
                from .thesis_grouped_quest import install_group_qkv_hooks
                _,hooks = install_group_qkv_hooks(grouped)
                for hook in hooks:
                    hook.remove()
        if self.group_weights.shape != (len(grouped.group_ids),):
            raise ValueError('Weights must name every membership group, including inactive teachers')
        for key,value in vars(grouped.cfg).items():
            if hasattr(self.args,key) and getattr(self.args,key) != value:
                raise ValueError(f'Model and protocol configuration differ: {key}')
        self.grouped = grouped
        a = self.args; base = grouped.scorer.base
        if (base.inp.out_features != a.scorer_dim or len(base.blocks) != a.scorer_layers or
                base.pos.num_embeddings != grouped.cfg.chunk_size or
                (base.posf is not None) != a.scorer_pos_feats or
                (base.age_gain is not None) != bool(a.scorer_age_gain)):
            raise ValueError('Scorer and protocol configuration differ')
        if a.max_head_frac:
            segments = ([grouped.reader.seg] if isinstance(grouped.reader,SSABackbone) else
                        [m.segment_bias for m in native_teacher_mixers(grouped)[1].values()])
            seg_n = sum(p.numel() for p in {id(p):p for p in segments if p is not None}.values())
            reader_n = sum(p.numel() for p in grouped.reader.parameters())-seg_n
            head_n = sum(p.numel() for p in grouped.scorer.parameters())+seg_n
            if head_n > a.max_head_frac*reader_n:
                raise ValueError('Actual shared scorer plus slot bias exceeds max_head_frac')
        self.quest_acc = [dict(top1=[],auc=[],exact_auc=[],trig=[]) for _ in grouped.group_ids]
        if resume_state is not None:
            saved = copy.deepcopy(resume_state['configuration'])
            saved.setdefault('execution',dict(replay_tile_rows=None,reader_query_tile=None,checkpoint_tiles=False))
            if saved != self._configuration():
                raise ValueError('Training checkpoint configuration differs')
            vars(self.saw).update(copy.deepcopy(resume_state['saw']))
            for key in ('group_cursor','epoch','observed_epoch','hard_epoch','anneal','recovery_on','live','quest_acc'):
                setattr(self,key,copy.deepcopy(resume_state[key]))

    def begin_epoch(self, epoch, curriculum):
        if epoch != self.epoch+1 or self.observed_epoch != self.epoch:
            raise ValueError('Epochs must advance once after observation or resume')
        self.epoch = epoch
        a = self.args; prog = self.saw.point(epoch)
        self.anneal = None if prog is None else (
            prog,a.ste_temp*(a.anneal_tau_min/a.ste_temp)**prog,a.anneal_ghost_decay,
            1+(a.anneal_gain_max-1)*prog,
            ((math.log(prog/2) if a.anneal_support_mode == 'step' else
              source.SUPPORT_OPEN+prog*(math.log(.5)-source.SUPPORT_OPEN)) if a.anneal_support else None),
            a.anneal_support_mode == 'step')
        self.hard_epoch = epoch-self.saw.soft_seen
        self.recovery_on = source.recovery_active(a,self.hard_epoch,curriculum,False,False,soft=prog is not None)
        self.sample_temp = 0. if prog is not None else a.evict_sample_temp*a.evict_sample_decay**(self.hard_epoch-1)
        self.last_metrics = {}

    def _forward(self, ids, *, anneal, sample_temp=0., read_ste=False):
        a = self.args
        return self.grouped(ids,sample_temp=sample_temp,detach_inputs=a.detach_scorer_emb,
            read_ste=read_ste,ste_centered=a.ste_centered,grad_checkpoint=a.grad_checkpoint,
            anneal=anneal,preserve_soft_bias=self.preserve_soft_bias,**self.execution)

    def flush_recovery(self, bank, *, norm_n, sample_temp):
        """Fresh policy, worst-answer anchors; edit and credit one group at a time."""
        a = self.args; g = self.grouped; cfg = g.cfg
        selected = (range(len(g.group_ids)) if self.group_schedule == 'all' else
                    (self.group_cursor % len(g.group_ids),))
        self.group_cursor += 1
        zero = next(g.parameters()).new_zeros(())
        metrics = dict(recovered=0,reduction=0.,true_rows=0,buffered=0,searched=0)
        if not bank:
            return zero,metrics
        L = max(item[0].size(1) for item in bank)
        def pad(tensors, value):
            return torch.cat([F.pad(t,(0,L-t.size(1)),value=value) for t in tensors])
        ids = pad([r[0] for r in bank],cfg.pad_id); mask = pad([r[1] for r in bank],False)
        targets = pad([r[4] if len(r)>4 else r[0] for r in bank],cfg.pad_id)
        spans = [s for r in bank for s in r[2]]; bank.clear()
        grabs = hooks = None
        if a.quest_shadow:
            from .thesis_grouped_quest import install_group_qkv_hooks
            grabs,hooks = install_group_qkv_hooks(g)
        try:
            with reader_eval(g),torch.no_grad():
                measured = self._forward(ids,anneal=None,sample_temp=sample_temp)
        finally:
            for hook in hooks or ():
                hook.remove()
        # Only the scorer replay retains a graph; reader logits are measurements.
        embedding = (g.reader.tok if isinstance(g.reader,SSABackbone) else
                     g.reader.backbone.reader.get_input_embeddings())
        padded = F.pad(ids,(0,(-ids.size(1))%cfg.chunk_size),value=cfg.pad_id)
        features = embedding(padded).view(len(ids),-1,cfg.chunk_size,cfg.d_model)
        scores = replay_group_batch(g.scorer,features,measured.memberships,cfg,
            group_ids=g.group_ids,detach_inputs=a.detach_scorer_emb,
            tile_rows=self.execution['replay_tile_rows'],checkpoint_tiles=self.execution['checkpoint_tiles'])
        scores = standardize_scores(scores) if cfg.score_norm and scores.numel() else scores
        output = GroupedOutput(measured.logits,measured.memberships,scores,(-scores/cfg.ste_temp).softmax(-1),None)
        pm,tl = failure_inputs(measured.logits,targets,mask)
        anchors = tl.masked_fill(~pm,-torch.inf).argmax(1)
        mask = anchor_window(anchors,L,a.accept_horizon or cfg.chunk_size)&mask
        search_args = argparse.Namespace(**(vars(a)|dict(recovery_max=len(ids),recovery_trigger=-1e30)))
        losses = []
        for selected_group in selected:
            events = {}; proposal = qs = None; sargs = search_args
            if a.quest_shadow:
                from .thesis_grouped_quest import group_flush_scores, quest_search
                qs = group_flush_scores(g,ids,mask,measured.memberships,grabs,
                    selected_group=selected_group,query_coordinates='legacy_answer_positions')
                sargs,proposal = quest_search(qs,search_args,topk=a.quest_topk)
            loss,_,nr,red,ntrue = recover_group(g,ids,mask,output,selected_group=selected_group,
                args=sargs,norm_n=norm_n,grad_checkpoint=a.grad_checkpoint,ste_centered=a.ste_centered,
                behavior_probabilities=None,events=events,target_ids=targets,anchors=anchors,
                needle_starts=source.oracle_keep_from_spans(spans,cfg.chunk_size,ids.device),
                placebo_n=a.placebo_rows,propose_fn=proposal,**self.execution)
            losses.append(loss)
            metrics['recovered'] += nr; metrics['reduction'] += red; metrics['true_rows'] += ntrue
            metrics['searched'] += events.get('candidate_diag',{}).get('searched',0)
            if qs is not None:
                from experiments.quest_shadow import join_outcomes
                join_outcomes(qs,events,self.quest_acc[selected_group])
        metrics['buffered'] = len(ids)
        return sum(losses,zero),metrics

    def train_epoch(self, model, loader, optimizer, device, step, run, args, epoch):
        if model.grouped is not self.grouped or epoch != self.epoch:
            raise ValueError('Bind model and begin_epoch before training')
        model.train(); a = self.args; bank = []; rsteps = rwin = 0
        counts = torch.zeros(4,device=device,dtype=torch.long)
        totals = dict(loss=0.,anneal_distill=0.,loss_recovery_weighted=0.,recovery_flushes=0,
                      recovered=0,reduction=0.,true_rows=0,buffered=0,searched=0,triggered=0)
        answer_weight = source.vt_answer_weight(a,loader.dataset.cfg.task)
        for index,batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            ids = batch['input_ids'].to(device); mask = batch['answer_mask'].to(device)
            targets = answer_targets(batch,ids)
            output = self._forward(ids,anneal=self.anneal,sample_temp=self.sample_temp,
                                   read_ste=a.read_ste and self.anneal is None)
            per_ex = source.per_example_answer_loss(output.logits,targets,mask)
            loss = source.vt_training_loss(per_ex.mean(),output.logits,ids,mask,self.grouped.cfg.pad_id,
                                           a.vt_lm_loss,answer_weight)
            if self.anneal is not None and a.anneal_distill_weight and output.scores.numel():
                mass = group_attention_mass(self.grouped,ids,mask,output,preserve_soft_bias=self.preserve_soft_bias)
                teacher = group_distillation(output.scores,output.memberships,mass,
                    temperature=a.anneal_distill_temp,group_weights=self.group_weights)
                term = a.anneal_distill_weight*teacher.loss
                loss = loss+term; totals['anneal_distill'] += float(term.detach())
            counts += source.answer_counts_gpu(output.logits.detach(),targets,mask)
            value = float(loss.detach())
            if self.recovery_on:
                totals['triggered'] += source.stash_recovery(bank,ids,mask,batch['needle_spans'],
                    per_ex.detach(),a,targets if 'target_ids' in batch else None)
                rsteps += 1; rwin += len(ids)
            # Consume the entire main graph before any counterfactual search.
            loss.backward()
            if self.recovery_on and (rsteps >= a.recovery_defer or index+1 == len(loader)):
                rec,metrics = self.flush_recovery(bank,norm_n=rwin,sample_temp=self.sample_temp)
                weighted = a.recovery_weight*rec
                if weighted.requires_grad:
                    weighted.backward()
                value += float(weighted.detach()); totals['loss_recovery_weighted'] += float(weighted.detach())
                totals['recovery_flushes'] += 1
                for key,val in metrics.items():
                    totals[key] += val
                rsteps = rwin = 0
            if a.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip)
            optimizer.step(); step += 1; totals['loss'] += value
        n = max(len(loader),1); correct,tokens,exact,examples = counts.tolist()
        metrics = {f'train/{k}':v/n if k in ('loss','anneal_distill','loss_recovery_weighted') else v
                   for k,v in totals.items()}
        metrics.update(token_acc=correct/max(tokens,1),exact=exact/max(examples,1),
                       **{'train/recovery_on':int(self.recovery_on),'train/hard_epoch':self.hard_epoch})
        if a.quest_shadow:
            from experiments.quest_shadow import epoch_metrics
            for group,acc in enumerate(self.quest_acc):
                metrics.update({k.replace('train/','train/group_'+str(group)+'/'):v
                                for k,v in epoch_metrics(acc).items()})
        self.last_metrics = metrics
        return totals['loss']/n,step,metrics

    @torch.no_grad()
    def evaluate_extra(self, model, loader, device, args, epoch):
        if self.anneal is None or not self.args.anneal_soft_eval:
            return {}
        counts = torch.zeros(4,device=device,dtype=torch.long); total = 0.
        modes = [(m,m.training) for m in model.modules()]
        model.eval()  # Native kernel dispatch depends on mode even when dropout is zero.
        try:
            for batch in loader:
                ids = batch['input_ids'].to(device); mask = batch['answer_mask'].to(device)
                targets = answer_targets(batch,ids)
                logits = self._forward(ids,anneal=self.anneal).logits
                counts += source.answer_counts_gpu(logits,targets,mask)
                total += float(F.cross_entropy(logits[:,:-1][mask[:,1:]],targets[:,1:][mask[:,1:]]))
        finally:
            for module,training in modes:
                module.training = training
        correct,tokens,exact,examples = counts.tolist()
        return {'val/soft_exact':exact/max(examples,1),'val/soft_token_acc':correct/max(tokens,1),
                'val/soft_loss':total/max(len(loader),1)}

    def observe_epoch(self, metrics):
        if self.observed_epoch == self.epoch:
            raise ValueError('Each epoch may be observed only once')
        self.saw.observe(self.epoch,metrics.get('val/soft_exact'),metrics['val/exact'])
        searched = self.last_metrics.get('train/searched',0)
        if self.recovery_on and searched:
            self.live = [self.live[0]+1,self.live[1]+searched,
                         self.live[2]+self.last_metrics.get('train/recovered',0)]
        self.observed_epoch = self.epoch
        limit = self.args.recovery_liveness_epochs
        if limit and self.live[0] >= limit and self.live[1] > 0 and self.live[2] == 0:
            raise RuntimeError('recovery STARVED: searched hard-phase epochs with zero acceptances')

    def state_dict(self):
        return copy.deepcopy(dict(configuration=self._configuration(),saw=vars(self.saw),
            group_cursor=self.group_cursor,epoch=self.epoch,observed_epoch=self.observed_epoch,
            hard_epoch=self.hard_epoch,anneal=self.anneal,recovery_on=self.recovery_on,
            live=self.live,quest_acc=self.quest_acc))
