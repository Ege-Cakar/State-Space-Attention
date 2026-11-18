"""Runnable grouped soft/main/recovery protocol and epoch-boundary resume."""
import copy
import importlib.util
from types import SimpleNamespace

import pytest
import torch

from experiments.token_train import parse_args, token_step, flush_recovery, recovery_item
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM
from test_slm_thesis_grouped_ssa import setup, options


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_grouped_training'), 'Grouped protocol missing'
    from needle_task.slm import thesis_grouped_training
    return thesis_grouped_training


class Wrapper(torch.nn.Module):
    def __init__(self, grouped):
        super().__init__(); self.grouped = grouped; self.cfg = grouped.cfg

    def forward(self, ids, grad_checkpoint=False):
        return self.grouped(ids,**options(read_ste=False,grad_checkpoint=grad_checkpoint)).logits


class Loader(list):
    dataset = SimpleNamespace(cfg=SimpleNamespace(task='copy'))


def fixture(*, groups=1, soft=.5):
    cfg,reader,scorer = setup()
    gids,mapping = (((0,None),),((0,0),(0,0))) if groups == 1 else (((0,None),(1,None)),((0,0),(1,1)))
    model = Wrapper(GroupedSSALM(reader,scorer,cfg=cfg,group_ids=gids,layer_groups=mapping))
    args = parse_args(['--epochs','4','--recovery-defer','2','--recovery-trigger','0',
        '--recovery-accept','1.02','--recovery-frac','1','--recovery-weight','2',
        '--recovery-warmup','0','--recovery-liveness-epochs','0','--search-rows','2',
        '--no-cuda-graphs','--anneal-frac',str(soft),'--anneal-soft-eval','--anneal-distill-weight','1'])
    for key,value in vars(cfg).items():
        if hasattr(args,key):
            setattr(args,key,value)
    args.scorer_dim = 8; args.scorer_layers = 1; args.max_head_frac = 0
    args.grad_clip = 0.; args.evict_sample_temp = 0.; args.noise_every = 0
    if not soft:
        args.anneal_distill_weight = 0.
    batches = Loader()
    for _ in range(3):
        ids = torch.randint(1,19,(2,18)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
        batches.append(dict(input_ids=ids,answer_mask=mask,needle_spans=[[],[]]))
    return model,args,batches


def protocol(model,args,schedule='all'):
    p = api().GroupedTraining(args,group_schedule=schedule,
                               group_weights=torch.full((len(model.grouped.group_ids),),1/len(model.grouped.group_ids)),
                               preserve_soft_bias=False)
    p.bind(model,args,None)
    return p


def test_soft_then_hard_training_runs_main_distillation_and_deferred_recovery():
    torch.manual_seed(10)
    model,args,loader = fixture(groups=2); p = protocol(model,args)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    before = model.grouped.scorer.base.head.weight.detach().clone()
    p.begin_epoch(1,None)
    loss,step,metrics = p.train_epoch(model,loader,opt,torch.device('cpu'),0,None,args,1)
    assert loss > 0 and step == 3 and metrics['train/anneal_distill'] > 0
    assert metrics['train/recovery_on'] == 0 and not torch.equal(before,model.grouped.scorer.base.head.weight)
    extra = p.evaluate_extra(model,loader,torch.device('cpu'),args,1)
    assert set(extra) == {'val/soft_exact','val/soft_token_acc','val/soft_loss'}
    p.observe_epoch(extra|{'val/exact':0.})
    p.begin_epoch(2,None); p.observe_epoch({'val/soft_exact':.5,'val/exact':0.})
    p.begin_epoch(3,None)
    loss,step,metrics = p.train_epoch(model,loader,opt,torch.device('cpu'),step,None,args,3)
    assert step == 6 and metrics['train/recovery_on'] == 1
    assert metrics['train/recovery_flushes'] == 2 and metrics['train/recovered'] > 0
    assert metrics['train/loss_recovery_weighted'] > 0


@pytest.mark.parametrize('quest',[False,True])
def test_one_group_deferred_flush_preserves_current_anchoring_credit_and_normalization(quest):
    torch.manual_seed(14)
    model,args,loader = fixture(soft=0.); model.double()
    args.quest_shadow = quest; args.quest_topk = 1 if quest else 0
    p = protocol(model,args)
    reader = copy.deepcopy(model.grouped.reader); scorer = copy.deepcopy(model.grouped.scorer.base)
    bank = [recovery_item(b['input_ids'],b['answer_mask'],b['needle_spans']) for b in loader[:2]]
    reference_bank = copy.deepcopy(bank)
    acc = dict(top1=[],auc=[],exact_auc=[],trig=[]) if quest else None
    expected = flush_recovery(reader,scorer,reference_bank,args,2,torch.device('cpu'),4,sample_temp=0.,quest_acc=acc)
    actual,metrics = p.flush_recovery(bank,norm_n=4,sample_temp=0.)
    torch.testing.assert_close(actual,expected[0],atol=3e-9,rtol=3e-8)
    assert not bank and metrics['recovered'] == expected[4]
    actual.backward(); expected[0].backward()
    for (name,a),(name2,b) in zip(model.grouped.scorer.base.named_parameters(),scorer.named_parameters()):
        assert name == name2
        torch.testing.assert_close(a.grad,b.grad,atol=3e-9,rtol=3e-8,msg=name)


def test_schedule_and_group_cursor_resume_exactly():
    model,args,loader = fixture(groups=2,soft=.25); p = protocol(model,args,'rotate_flush')
    p.begin_epoch(1,None); p.observe_epoch({'val/soft_exact':.4,'val/exact':.1})
    p.flush_recovery([],norm_n=4,sample_temp=0.)
    state = p.state_dict()
    restored = api().GroupedTraining(args,group_schedule='rotate_flush',group_weights=torch.tensor([.5,.5]),
                                     preserve_soft_bias=False)
    restored.bind(model,args,state)
    p.begin_epoch(2,None); restored.begin_epoch(2,None)
    assert p.state_dict() == restored.state_dict()
    assert p.group_cursor == 1 and p.anneal is None and p.hard_epoch == 1
    with pytest.raises(ValueError,match='configuration'):
        bad = api().GroupedTraining(args,group_schedule='all',group_weights=torch.tensor([.5,.5]),preserve_soft_bias=False)
        bad.bind(model,args,state)


def test_tiling_configuration_covers_recovery_callbacks_and_resume(monkeypatch):
    model,args,loader = fixture(groups=2,soft=0.)
    execution = dict(replay_tile_rows=7,reader_query_tile=4,checkpoint_tiles=True)
    p = api().GroupedTraining(args,group_schedule='all',group_weights=torch.tensor([.5,.5]),
                              preserve_soft_bias=False,**execution)
    p.bind(model,args,None)
    observed=[]; forward = model.grouped.forward
    def record(*a,**kw):
        observed.append({k:kw[k] for k in execution})
        return forward(*a,**kw)
    monkeypatch.setattr(model.grouped,'forward',record)
    bank = [recovery_item(b['input_ids'],b['answer_mask'],b['needle_spans']) for b in loader[:2]]
    loss,metrics = p.flush_recovery(bank,norm_n=4,sample_temp=0.)
    assert metrics['searched'] > 0 and len(observed) > 2
    assert all(x == execution for x in observed)
    loss.backward()
    assert p.state_dict()['configuration']['execution'] == execution
    plain = api().GroupedTraining(args,group_schedule='all',group_weights=torch.tensor([.5,.5]),preserve_soft_bias=False)
    with pytest.raises(ValueError,match='configuration'):
        plain.bind(model,args,p.state_dict())
    old = plain.state_dict(); old['configuration'].pop('execution')
    plain.bind(model,args,old)


@pytest.mark.parametrize('name,value',[('recovery_rescore',True),('search_topk',4),('scorer_ema_decay',.9),
                                      ('split_opt',True),('cuda_graphs',True),('recovery_defer',0)])
def test_unsupported_enabled_settings_fail(name,value):
    model,args,_ = fixture(); setattr(args,name,value)
    with pytest.raises(ValueError,match='unsupported|deferred'):
        protocol(model,args)


@pytest.mark.parametrize('soft',[0.,.5])
def test_one_group_main_optimizer_step_matches_current_source(soft):
    from experiments.token_train import anneal_logw, annealed_attention_mass, anneal_distill_loss, per_example_answer_loss
    torch.manual_seed(31)
    model,args,loader = fixture(soft=soft); model.double()
    args.curriculum = False; args.recovery_warmup = 10
    p = protocol(model,args); p.begin_epoch(1,None)
    reader,scorer = copy.deepcopy(model.grouped.reader),copy.deepcopy(model.grouped.scorer.base)
    reference_opt = torch.optim.SGD(list(reader.parameters())+list(scorer.parameters()),lr=.001)
    actual_opt = torch.optim.SGD(model.parameters(),lr=.001)
    batch = loader[0]; ids,mask = batch['input_ids'],batch['answer_mask']
    logits,mem,_,_,scores = token_step(reader,scorer,ids,return_scores=True,anneal=p.anneal,
                                      preserve_soft_bias=False,ste_centered=args.ste_centered)
    loss = per_example_answer_loss(logits,ids,mask).mean()
    if p.anneal is not None:
        logw = anneal_logw(scores.detach().permute(1,0,2),mem,reader.cfg,mem.residents.size(1),*p.anneal)
        mass = annealed_attention_mass(reader,ids,mask,logw)
        loss += args.anneal_distill_weight*anneal_distill_loss(scores.permute(1,0,2),mem,mass,args.anneal_distill_temp)
    loss.backward(); reference_opt.step()
    actual,_,_ = p.train_epoch(model,Loader([batch]),actual_opt,torch.device('cpu'),0,None,args,1)
    assert actual == pytest.approx(float(loss.detach()),rel=3e-8,abs=3e-9)
    for module,other in ((model.grouped.reader,reader),(model.grouped.scorer.base,scorer)):
        for (name,param),(name2,reference) in zip(module.named_parameters(),other.named_parameters()):
            assert name == name2
            torch.testing.assert_close(param,reference,atol=3e-9,rtol=3e-8,msg=name)


def test_sampled_checkpoint_continuation_matches_uninterrupted_optimizer():
    torch.manual_seed(24)
    model,args,loader = fixture(groups=2,soft=.25)
    args.evict_sample_temp = .4; args.quest_shadow = True; args.quest_topk = 1
    p = protocol(model,args,'rotate_flush'); opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    p.begin_epoch(1,None)
    _,step,_ = p.train_epoch(model,loader,opt,torch.device('cpu'),0,None,args,1)
    p.observe_epoch({'val/exact':.2,'val/soft_exact':.3})
    checkpoint = copy.deepcopy(dict(model=model.state_dict(),optimizer=opt.state_dict(),protocol=p.state_dict()))
    rng = torch.get_rng_state()
    other = copy.deepcopy(model); other.load_state_dict(checkpoint['model'])
    other_opt = torch.optim.AdamW(other.parameters(),lr=1e-3); other_opt.load_state_dict(checkpoint['optimizer'])
    q = api().GroupedTraining(args,group_schedule='rotate_flush',group_weights=torch.tensor([.5,.5]),preserve_soft_bias=False)
    q.bind(other,args,checkpoint['protocol'])
    p.begin_epoch(2,None)
    actual = p.train_epoch(model,loader,opt,torch.device('cpu'),step,None,args,2)
    after = torch.get_rng_state()
    torch.set_rng_state(rng); q.begin_epoch(2,None)
    restored = q.train_epoch(other,loader,other_opt,torch.device('cpu'),step,None,args,2)
    assert actual == restored and torch.equal(torch.get_rng_state(),after)
    assert p.state_dict() == q.state_dict()
    for a,b in zip(model.parameters(),other.parameters()):
        assert torch.equal(a,b)


def test_all_group_credit_is_sum_of_individual_interventions_without_dilution():
    torch.manual_seed(41)
    model,args,loader = fixture(groups=2,soft=0.); model.double()
    with torch.no_grad():
        model.grouped.scorer.layer_conditions.normal_(0,.2)
    other = copy.deepcopy(model)
    all_groups = protocol(model,args,'all'); rotated = protocol(other,args,'rotate_flush')
    bank = [recovery_item(b['input_ids'],b['answer_mask'],b['needle_spans']) for b in loader[:2]]
    all_loss,all_metrics = all_groups.flush_recovery(copy.deepcopy(bank),norm_n=6,sample_temp=0.)
    individual = [rotated.flush_recovery(copy.deepcopy(bank),norm_n=6,sample_temp=0.) for _ in range(2)]
    torch.testing.assert_close(all_loss,sum(item[0] for item in individual),atol=1e-10,rtol=1e-10)
    assert all_metrics['recovered'] == sum(item[1]['recovered'] for item in individual)
    all_loss.backward(); sum(item[0] for item in individual).backward()
    for (name,a),(name2,b) in zip(model.named_parameters(),other.named_parameters()):
        assert name == name2
        if a.grad is None or b.grad is None:
            assert a.grad is b.grad is None
        else:
            torch.testing.assert_close(a.grad,b.grad,atol=1e-9,rtol=1e-8,msg=name)


def test_independent_targets_and_vt_weighting_preserve_raw_answer_objective():
    from experiments.token_train import per_example_answer_loss, vt_training_loss
    torch.manual_seed(23)
    model,args,loader = fixture(soft=0.); model.double()
    args.task = 'lm_vt'; args.curriculum = False; args.recovery_warmup = 10
    args.vt_lm_loss = .2; args.vt_answer_weight = 2.5
    loader = Loader([loader[0]]); loader.dataset = SimpleNamespace(cfg=SimpleNamespace(task='lm_vt'))
    batch = loader[0]; batch['target_ids'] = torch.randint(1,19,batch['input_ids'].shape)
    other = copy.deepcopy(model)
    p = protocol(model,args); p.begin_epoch(1,None)
    out = other.grouped(batch['input_ids'],**options())
    raw = per_example_answer_loss(out.logits,batch['target_ids'],batch['answer_mask']).mean()
    expected = vt_training_loss(raw,out.logits,batch['input_ids'],batch['answer_mask'],0,.2,2.5)
    expected.backward()
    opt = torch.optim.SGD(model.parameters(),lr=0.)
    actual,_,_ = p.train_epoch(model,loader,opt,torch.device('cpu'),0,None,args,1)
    assert actual == pytest.approx(float(expected.detach()),rel=1e-10)
    for a,b in zip(model.parameters(),other.parameters()):
        if a.grad is None or b.grad is None:
            assert a.grad is b.grad is None
        else:
            torch.testing.assert_close(a.grad,b.grad,atol=1e-10,rtol=1e-9)


def test_noise_probe_and_scorer_geometry_are_not_silently_ignored():
    model,args,_ = fixture(); args.noise_every = 1
    with pytest.raises(ValueError,match='unsupported.*noise_every'):
        protocol(model,args)
    args.noise_every = 0; args.scorer_dim += 4
    with pytest.raises(ValueError,match='Scorer.*configuration'):
        protocol(model,args)


@pytest.mark.parametrize('key,value',[('epochs',99),('lr',.7),('batch_size',17),('vt_lm_loss',.3),
                                     ('train_examples',22),('curriculum',False)])
def test_outer_trainer_scientific_settings_must_match_protocol(key,value):
    model,args,_ = fixture(); outer = copy.deepcopy(args); setattr(outer,key,value)
    p = api().GroupedTraining(args,group_schedule='all',group_weights=torch.ones(1),preserve_soft_bias=False)
    with pytest.raises(ValueError,match='Outer trainer.*configuration.*'+key):
        p.bind(model,outer,None)


def test_fully_resident_batches_have_no_false_recovery_starvation():
    model,args,loader = fixture(groups=2,soft=0.)
    args.recovery_liveness_epochs = 1
    batch = loader[0]; batch['input_ids'] = batch['input_ids'][:,:4]
    batch['answer_mask'] = torch.zeros_like(batch['input_ids'],dtype=torch.bool); batch['answer_mask'][:,-1] = True
    p = protocol(model,args); p.begin_epoch(1,None)
    _,_,metrics = p.train_epoch(model,Loader([batch]),torch.optim.SGD(model.parameters(),lr=.001),
                               torch.device('cpu'),0,None,args,1)
    assert metrics['train/searched'] == 0 and metrics['train/recovered'] == 0
    p.observe_epoch({'val/exact':0.})
    assert p.live == [0,0,0]


def test_source_sawtooth_restart_pauses_hard_clock():
    model,args,_ = fixture(soft=.25)
    args.anneal_restarts = 1; args.anneal_restart_epochs = 1
    p = protocol(model,args)
    observed = []
    for epoch in range(1,5):
        p.begin_epoch(epoch,None); observed.append((p.anneal is not None,p.hard_epoch))
        p.observe_epoch({'val/exact':0.,'val/soft_exact':0.} if p.anneal else {'val/exact':0.})
    assert observed == [(True,0),(False,1),(True,1),(False,2)]
    assert p.saw.teeth == 1
