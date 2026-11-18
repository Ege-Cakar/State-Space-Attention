"""Historical benchmark loop with the unchanged released laLTE router lifecycle.

Benchmark task/masked language losses and AdamW settings remain caller-selected;
this is a scaled benchmark adaptation, not the published language-training run.
"""
from types import SimpleNamespace

import torch

from ..data import answer_targets
from ..resume import observe_preemption
from .. import train
from .thesis_benchmark_models import LaLTEEvaluation


class LaLTEBenchmarkTraining:
    def __init__(self, *, sequence_length=None, initialization='fixed'):
        if initialization not in ('fixed','first_batch'):
            raise ValueError('laLTE initialization must be fixed or first_batch')
        if ((initialization=='fixed' and (type(sequence_length) is not int or sequence_length<=6))
                or (initialization=='first_batch' and sequence_length is not None)):
            raise ValueError('Fixed initialization requires length>6; first_batch requires no fixed length')
        self.initialization = initialization
        self.sequence_length = sequence_length

    def bind(self, model, args, resume_state):
        if not isinstance(model,LaLTEEvaluation):
            raise TypeError('laLTE training requires its original model wrapper')
        if args.mkvt_auxiliary or args.noise_every or args.attention_control != 'standard':
            raise ValueError('Auxiliary heads, noise probes and attention interventions are unsupported')
        if args.grad_checkpoint:
            raise ValueError('laLTE cells run without --grad-checkpoint (published activation_checkpoint.mode=none)')
        self.contract = dict(initialization=self.initialization,sequence_length=self.sequence_length,model=model.get_extra_state(),
            task=args.task,epochs=args.epochs,lr=args.lr,weight_decay=args.weight_decay,
            batch_size=args.batch_size,grad_clip=args.grad_clip,vt_lm_loss=args.vt_lm_loss)
        state = None if resume_state is None else resume_state['session']
        if resume_state is not None:
            saved = dict(resume_state['contract'])
            saved.setdefault('initialization','fixed')  # Existing explicit-length fixtures.
            if self.initialization=='first_batch':
                self.contract['sequence_length'] = saved['sequence_length']
            if saved != self.contract:
                raise ValueError('laLTE training contract differs from checkpoint')
            length = self.contract['sequence_length']
            if ((state is None and (self.initialization!='first_batch' or length is not None))
                    or (state is not None and (type(length) is not int or length<=6
                        or state['sequence_length']!=length))):
                raise ValueError('Inconsistent laLTE initialization checkpoint')
        self.session = None
        if state is not None or self.initialization=='fixed':
            self._initialize(model,self.contract['sequence_length'],0 if state is None else state['completed_steps'])

    def _initialize(self, model, length, completed_steps):
        self.session = model.baseline.training_session(sequence_length=length,completed_steps=completed_steps)
        self.contract['sequence_length'] = length

    def begin_epoch(self, epoch, curriculum):
        pass

    def train_epoch(self, model, loader, optimizer, device, step, run, args, epoch):
        train.load_torch()
        model.train()
        counts = [0,0,0,0]
        totals = dict(loss=0.,task_loss=0.,router_loss=0.)
        flags = SimpleNamespace(dp_replicate_enabled=False,dp_shard_enabled=False,cp_enabled=False)
        for batch in loader:
            observe_preemption(run)
            ids = batch['input_ids'].to(device)
            if bool((ids == loader.dataset.tokenizer.pad_id).any()):
                raise ValueError('Original laLTE controller requires equal-length unpadded batches')
            targets = answer_targets(batch,ids)
            mask = batch['answer_mask'].to(device)
            if ids.size(1) <= 6:
                raise ValueError('Batch is too short for the original laLTE router receptive field')
            if self.session is None:
                if step != 0:
                    raise ValueError('Uninitialized laLTE controller requires optimizer step zero')
                self._initialize(model,ids.size(1),0)
            optimizer.zero_grad(set_to_none=True)
            self.session.begin_step()
            output = model.output(ids)
            answer_loss = train.causal_answer_loss(output.logits,targets,mask)
            task_loss = train.vt_training_loss(answer_loss,output.logits,ids,mask,
                loader.dataset.tokenizer.pad_id,args.vt_lm_loss,
                train.vt_answer_weight(args,loader.dataset.cfg.task))
            loss = self.session.add_loss(output,task_loss=task_loss)
            loss.backward()
            self.session.finish_step(parallel_dims=flags,world_mesh=None)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
            optimizer.step()
            step += 1
            if self.session.state.step != step:
                raise RuntimeError('Benchmark and laLTE optimizer-step counters diverged')
            values = train.answer_counts(output.logits.detach(),targets,mask)
            counts = [a+b for a,b in zip(counts,values)]
            totals['loss'] += float(loss.detach())
            totals['task_loss'] += float(task_loss.detach())
            totals['router_loss'] += float((loss-task_loss).detach())
            if run is not None and args.log_every > 0 and step % args.log_every == 0:
                run.log({'global_step':step,'train/loss':float(loss.detach()),
                         'train/lr':optimizer.param_groups[0]['lr']})
        n = max(len(loader),1)
        return totals['loss']/n,step,dict(token_acc=counts[0]/max(counts[1],1),
            exact=counts[2]/max(counts[3],1),main_loss=totals['task_loss']/n,
            router_loss=totals['router_loss']/n,router_completed_steps=0 if self.session is None else self.session.state.step)

    def evaluate_extra(self, model, loader, device, args, epoch):
        return {}

    def observe_epoch(self, metrics):
        pass

    def state_dict(self):
        return dict(contract=dict(self.contract),session=None if self.session is None else self.session.state_dict())
