"""End-to-end grouped task gradients and collapse to current SSA semantics."""
import copy
import importlib.util
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from experiments.token_train import token_step
from needle_task.ssa import SSAConfig
from needle_task.ssa_semi import build_semi_model
from needle_task.slm.thesis_conditioned_scorer import ConditionedTokenScorer, ConditioningConfig


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_grouped_ssa'), 'Grouped training module missing'
    from needle_task.slm import thesis_grouped_ssa
    return thesis_grouped_ssa


def setup():
    cfg = SSAConfig(vocab_size=19,d_model=16,n_heads=2,n_layers=2,d_ff=24,
                    dropout=0.,chunk_size=2,mem_chunks=2,window_chunks=1,score_norm=True)
    reader,base = build_semi_model(**vars(cfg),scorer_dim=8,scorer_layers=1)
    with torch.no_grad():
        reader.seg.normal_(0,.1)
    scorer = ConditionedTokenScorer(base,ConditioningConfig(
        layer_ids=(0,1),head_ids=(0,1),injection='cls',table_mode='additive',init_std=0.))
    return cfg,reader,scorer


def options(**kwargs):
    return dict(sample_temp=0.,detach_inputs=False,read_ste=True,ste_centered=True,
                grad_checkpoint=False,anneal=None,preserve_soft_bias=True)|kwargs


@pytest.mark.parametrize('native',[False,True])
@pytest.mark.parametrize('length',[3,19])
@pytest.mark.parametrize('tile',[None,3])
def test_reader_only_fixed_memberships_are_exact_without_scorer_replay(native,length,tile,monkeypatch):
    t = api(); torch.manual_seed(78)
    if native:
        from test_slm_thesis_native_teacher import mock_native
        model = mock_native().eval()  # Native kwargs contract only; no FLA/GDN execution.
    else:
        cfg,reader,scorer = setup()
        model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                              layer_groups=((0,1),(2,2))).eval()
    ids = torch.randint(1,19,(2,length))
    opts = options(read_ste=False,reader_query_tile=tile)
    with torch.no_grad():
        original = model(ids,**opts)
        expected = model(ids,memberships=original.memberships,**opts)
        def forbidden(*args,**kwargs):
            raise AssertionError('Reader-only calls must not sweep or replay the scorer')
        monkeypatch.setattr(t,'replay_group_batch',forbidden)
        monkeypatch.setattr(t,'sweep_group_batch',forbidden)
        actual = model(ids,memberships=original.memberships,compute_scores=False,**opts)
    torch.testing.assert_close(actual.logits,expected.logits,atol=0,rtol=0)
    assert actual.scores is actual.probabilities is actual.log_survival is None
    assert actual.memberships == original.memberships


@pytest.mark.parametrize('failure',['grad','missing','ste','soft','nonbool','corrupt'])
def test_reader_only_rejects_unsupported_or_invalid_inputs(failure):
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(2,19))
    with torch.no_grad():
        memberships = model(ids,**options()).memberships
    opts = options(read_ste=False) | dict(memberships=memberships,compute_scores=False)
    if failure == 'missing': opts['memberships'] = None
    if failure == 'ste': opts['read_ste'] = True
    if failure == 'soft': opts['anneal'] = (.5,1.,0.,1.,None,False)
    if failure == 'nonbool': opts['compute_scores'] = 0
    if failure == 'corrupt': memberships[0].cands[0,0,0] += 1
    with torch.set_grad_enabled(failure == 'grad'),pytest.raises(ValueError):
        model(ids,**opts)


@pytest.mark.parametrize('anneal',[None,(.65,.8,.1,1.3,None,False)])
@pytest.mark.parametrize('preserve',[False,True])
@pytest.mark.parametrize('centered',[False,True])
def test_collapsed_groups_match_current_logits_scores_and_all_base_gradients(anneal,preserve,centered):
    torch.manual_seed(67)
    t = api(); cfg,reader,scorer = setup()
    reference,base = copy.deepcopy(reader),copy.deepcopy(scorer.base)
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),(1,None)),
                           layer_groups=((0,0),(1,1)))
    ids = torch.randint(1,19,(2,15))
    expected = token_step(reference,base,ids,read_ste=True,ste_centered=centered,
                          return_scores=True,anneal=anneal,preserve_soft_bias=preserve)
    actual = model(ids,**options(anneal=anneal,preserve_soft_bias=preserve,ste_centered=centered))
    torch.testing.assert_close(actual.logits,expected[0],atol=3e-6,rtol=3e-5)
    for score in actual.scores:
        torch.testing.assert_close(score,expected[4].permute(1,0,2),atol=2e-6,rtol=2e-5)
    probe = torch.randn_like(actual.logits)
    (actual.logits*probe).sum().backward(); (expected[0]*probe).sum().backward()
    for module,other in ((reader,reference),(scorer.base,base)):
        for (name,p),(name2,q) in zip(module.named_parameters(),other.named_parameters()):
            assert name == name2
            if p.grad is None or q.grad is None:
                assert p.grad is q.grad is None
            else:
                torch.testing.assert_close(p.grad,q.grad,atol=5e-5,rtol=1e-3,msg=name)


def test_perhead_task_loss_backward_and_checkpoint_reconstruction():
    t = api(); cfg,reader,scorer = setup()
    groups = ((0,0),(0,1),(1,0),(1,1))
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=groups,layer_groups=((0,1),(2,3)))
    with torch.no_grad():
        scorer.layer_conditions.normal_(0,.2); scorer.head_conditions.normal_(0,.2)
    ids = torch.randint(1,19,(2,16))
    output = model(ids,**options())
    import needle_task.train as trainer
    trainer.load_torch()
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    loss = trainer.causal_answer_loss(output.logits,ids,mask)
    loss.backward()
    assert scorer.base.inp.weight.grad.abs().sum() > 0
    assert (scorer.layer_conditions.grad.abs().sum(-1) > 0).all()
    assert (scorer.head_conditions.grad.abs().sum(-1) > 0).all()
    assert reader.tok.weight.grad.abs().sum() > 0
    state = model.state_dict()
    restored = copy.deepcopy(model); restored.load_state_dict(state)
    torch.testing.assert_close(restored(ids,**options()).logits,output.logits)
    assert model.parameter_count() == sum(p.numel() for p in model.parameters())
    restored.layer_groups = ((1,0),(2,3))
    with pytest.raises(RuntimeError,match='configuration'):
        restored.load_state_dict(state)


def test_soft_group_masks_match_source_separately_and_reject_delayed_soft():
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                           layer_groups=((0,1),(2,2)))
    anneal = (.8,.4,0.,2.,-6.,False)
    out = model(torch.randint(1,19,(1,16)),**options(anneal=anneal))
    from experiments.token_train import anneal_logw
    for i,mem in enumerate(out.memberships):
        expected = anneal_logw(out.scores[i],mem,cfg,8,*anneal)
        torch.testing.assert_close(out.log_survival[i],expected)
    with pytest.raises(ValueError,match='greedy'):
        model(torch.ones(1,16,dtype=torch.long),**options(anneal=anneal,sample_temp=1.))
    model.cfg = replace(cfg,evict_delay=1)
    with pytest.raises(ValueError,match='delayed'):
        model(torch.ones(1,16,dtype=torch.long),**options(anneal=anneal))


@pytest.mark.parametrize('chunks',[1,2])
def test_prefill_without_eviction_and_detached_score_inputs(chunks):
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(1,chunks*2))
    out = model(ids,**options(detach_inputs=True))
    assert out.scores.shape == (1,1,0,3)
    out.logits.sum().backward()
    assert scorer.base.inp.weight.grad is None
    assert reader.tok.weight.grad is not None


@pytest.mark.parametrize('anneal',[None,(.7,.8,0.,1.,None,False)])
def test_checkpointed_forward_and_gradients_match_eager(anneal):
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                           layer_groups=((0,1),(2,2)))
    other = copy.deepcopy(model); ids = torch.randint(1,19,(2,16))
    a = model(ids,**options(anneal=anneal)); b = other(ids,**options(anneal=anneal,grad_checkpoint=True))
    torch.testing.assert_close(a.logits,b.logits)
    a.logits.square().sum().backward(); b.logits.square().sum().backward()
    for p,q in zip(model.parameters(),other.parameters()):
        torch.testing.assert_close(p.grad,q.grad)


@pytest.mark.parametrize('anneal',[None,(.7,.8,0.,1.,None,False)])
def test_one_group_counterfactual_holds_every_other_group_fixed(anneal):
    from needle_task.ssa_parallel import replay
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                           layer_groups=((0,1),(2,2)))
    ids = torch.randint(1,19,(1,16))
    first = replay(1,8,cfg,'cpu',lambda e,k,slate: torch.zeros(1,dtype=torch.long))
    altered = replay(1,8,cfg,'cpu',lambda e,k,slate: torch.full((1,),2,dtype=torch.long))
    original = (first,first,first); changed = (first,altered,first)
    a = model(ids,memberships=original,**options(anneal=anneal))
    b = model(ids,memberships=changed,**options(anneal=anneal))
    assert b.memberships[0] is first and b.memberships[2] is first
    torch.testing.assert_close(a.scores[[0,2]],b.scores[[0,2]])
    assert not torch.equal(a.logits,b.logits)
    torch.testing.assert_close(a.logits[:,:8],b.logits[:,:8])


def test_scorer_input_detachment_and_no_read_ste_are_distinct():
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),(1,None)),
                           layer_groups=((0,0),(1,1)))
    ids = torch.randint(1,19,(1,16))
    out = model(ids,**options(detach_inputs=True))
    assert torch.autograd.grad(out.scores.sum(),reader.tok.weight,allow_unused=True)[0] is None
    out = model(ids,**options(read_ste=False))
    out.logits.square().sum().backward()
    assert scorer.base.inp.weight.grad is None and reader.tok.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('anneal',[None,(.7,.8,0.,1.,None,False)])
def test_grouped_training_forward_remains_causal(anneal):
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                           layer_groups=((0,1),(2,2)))
    ids = torch.randint(1,19,(1,16)); changed = ids.clone(); changed[:,9:] = (changed[:,9:]+3)%19
    a = model(ids,**options(anneal=anneal)); b = model(changed,**options(anneal=anneal))
    torch.testing.assert_close(a.logits[:,:9],b.logits[:,:9],atol=0,rtol=0)


@pytest.mark.parametrize('preserve',[False,True])
def test_native_soft_mixer_uses_same_grouped_read_and_gradients(preserve):
    from needle_task.ssa_parallel import replay
    from needle_task.slm.thesis_ssa import head_memberships
    t = api(); cfg,reader,_ = setup(); block = reader.blocks[0]
    native = t.GroupedNativeSSAMixer(copy.deepcopy(block.attn),layer_idx=1,chunk_size=2,
                                    window_chunks=1,segment_bias=torch.nn.Parameter(reader.seg.detach().clone()))
    mem = replay(1,8,cfg,'cpu',lambda e,k,slate: torch.zeros(1,dtype=torch.long))
    residents = head_memberships((mem,),head_to_group=(0,0))
    x = torch.randn(1,16,16,requires_grad=True); other = x.detach().clone().requires_grad_()
    w = -torch.rand(1,2,8,8,requires_grad=True); w2 = w.detach().clone().requires_grad_()
    q,k,v = block.attn.qkv(x).view(1,16,3,2,8).permute(2,0,3,1,4)
    expected = t.soft_group_attention(q,k,v,residents,w,chunk_size=2,rope_theta=10000.,
        segment_bias=reader.seg.view(2,2,8) if preserve else None,dropout_p=0.)
    expected = block.attn.out(expected.transpose(1,2).reshape(1,16,16))
    actual,_,_ = native(other,ssa_state={1:(residents,None)},ssa_logw={1:w2},
                        ssa_preserve_soft_bias=preserve,ssa_ste_centered=True)
    torch.testing.assert_close(actual,expected)
    grads = torch.autograd.grad(expected.square().sum(),(x,w))
    others = torch.autograd.grad(actual.square().sum(),(other,w2))
    for a,b in zip(grads,others):
        torch.testing.assert_close(a,b)


@pytest.mark.parametrize('anneal',[(1.1,.8,0.,1.,None,False),(.5,0.,0.,1.,None,False),
                                  (.5,.8,1.,1.,None,False),(.5,.8,0.,-1.,None,False)])
def test_invalid_soft_parameters_fail_before_forward(anneal):
    t = api(); cfg,reader,scorer = setup()
    model = t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    with pytest.raises(ValueError,match='anneal'):
        model(torch.ones(1,16,dtype=torch.long),**options(anneal=anneal))


@pytest.mark.parametrize('mapping',[(None,(0,0)),((0,),(0,0)),((0,0),),((1,1),(0,0))])
def test_invalid_group_mapping_is_rejected(mapping):
    t = api(); cfg,reader,scorer = setup()
    with pytest.raises(ValueError):
        t.GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=mapping)


def native_constructor_shell(cfg, reader, *, theta, dropout, bias):
    """Real mixer, constructor-only shell: this does not emulate native execution."""
    from needle_task.slm.thesis_ssa import NativeSSAHybrid
    class Config(SimpleNamespace):
        def to_dict(self):
            return vars(self)
    backbone = torch.nn.Module(); backbone.reader = torch.nn.Module()
    n = backbone.reader; n.config = Config(hidden_size=cfg.d_model)
    n.model = torch.nn.Module(); n.model.layers = torch.nn.ModuleList([torch.nn.Module(),torch.nn.Module()])
    attention = copy.deepcopy(reader.blocks[1].attn); attention.theta = theta; attention.p = dropout
    n.model.layers[1].attn = api().GroupedNativeSSAMixer(attention,layer_idx=1,chunk_size=2,
        window_chunks=1,segment_bias=torch.nn.Parameter(reader.seg.detach().clone()) if bias else None)
    return NativeSSAHybrid(backbone,('gdn','ssa'))


@pytest.mark.parametrize('changes',[dict(theta=123.),dict(dropout=.7),dict(bias=False)])
def test_native_custom_semantics_must_match_declared_configuration(changes):
    t = api(); cfg,reader,scorer = setup()
    hybrid = native_constructor_shell(cfg,reader,**(dict(theta=cfg.rope_theta,dropout=cfg.dropout,bias=True)|changes))
    with pytest.raises(ValueError,match='geometry|semantics'):
        t.GroupedSSALM(hybrid,scorer,cfg=cfg,group_ids=((1,None),),layer_groups=(None,(0,0)))


@pytest.mark.parametrize('field,value',[('theta',123.),('p',.7)])
def test_native_custom_semantics_are_checkpoint_metadata(field,value):
    t = api(); cfg,reader,scorer = setup()
    hybrid = native_constructor_shell(cfg,reader,theta=cfg.rope_theta,dropout=cfg.dropout,bias=True)
    model = t.GroupedSSALM(hybrid,scorer,cfg=cfg,group_ids=((1,None),),layer_groups=(None,(0,0)))
    state = model.state_dict()
    setattr(hybrid.backbone.reader.model.layers[1].attn.attention,field,value)
    with pytest.raises(RuntimeError,match='configuration'):
        model.load_state_dict(state)
