"""Current soft attention teacher, split only by explicit owning layer/head reads."""
import copy
import importlib.util
from dataclasses import replace

import pytest
import torch

from experiments.token_train import annealed_attention_mass, anneal_distill_loss
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM
from test_slm_thesis_grouped_ssa import setup, options, native_constructor_shell


def api():
    assert importlib.util.find_spec('needle_task.slm.thesis_grouped_distillation'), 'Grouped distillation missing'
    from needle_task.slm import thesis_grouped_distillation
    return thesis_grouped_distillation


def example():
    cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),),layer_groups=((0,0),(0,0)))
    ids = torch.randint(1,19,(2,15)); mask = torch.zeros_like(ids,dtype=torch.bool)
    mask[0,10:13] = True; mask[1,9:11] = True
    return model,ids,mask


@pytest.mark.parametrize('preserve',[False,True])
@pytest.mark.parametrize('training',[False,True])
@pytest.mark.parametrize('tile',[1,64])
def test_single_group_teacher_matches_source_and_dropout_rng(preserve,training,tile):
    torch.manual_seed(3)
    t = api(); model,ids,mask = example()
    model.cfg = replace(model.cfg,dropout=.15); model.reader.cfg = model.cfg
    model.reader.drop.p = .15
    for block in model.reader.blocks:
        block.attn.p = .15
    model.train(training)
    out = model(ids,**options(anneal=(.7,.8,.1,1.3,None,False),preserve_soft_bias=preserve,
                             reader_query_tile=3,replay_tile_rows=5,checkpoint_tiles=True))
    rng = torch.get_rng_state()
    expected = annealed_attention_mass(model.reader,ids,mask,out.log_survival[0],
                                       membership=out.memberships[0] if preserve else None)
    after = torch.get_rng_state(); torch.set_rng_state(rng)
    before_modes = [m.training for m in model.modules()]
    actual = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=preserve,query_tile=tile)
    torch.testing.assert_close(actual[0],expected,atol=3e-6,rtol=3e-5)
    assert torch.equal(torch.get_rng_state(),after)
    assert before_modes == [m.training for m in model.modules()]
    assert not actual.requires_grad


def test_owner_group_masses_sum_to_source_when_reads_collapse():
    torch.manual_seed(8)
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                         layer_groups=((0,1),(2,2)))
    ids = torch.randint(1,19,(2,16)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-3:] = True
    out = model(ids,**options(anneal=(.6,.9,0.,1.,None,False)))
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    reference = annealed_attention_mass(reader,ids,mask,out.log_survival[0],membership=out.memberships[0])
    torch.testing.assert_close(mass.sum(0),reference,atol=3e-6,rtol=3e-5)
    assert not torch.equal(mass[0],mass[1])


def test_single_group_distillation_loss_and_reader_scorer_gradients_match_source():
    torch.manual_seed(12)
    t = api(); model,ids,mask = example(); other = copy.deepcopy(model)
    a = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    b = other(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    mass = t.group_attention_mass(model,ids,mask,a,preserve_soft_bias=True)
    reference = annealed_attention_mass(other.reader,ids,mask,b.log_survival[0],membership=b.memberships[0])
    actual = t.group_distillation(a.scores,a.memberships,mass,temperature=.8,group_weights=torch.ones(1))
    expected = anneal_distill_loss(b.scores[0],b.memberships[0],reference,.8)
    torch.testing.assert_close(actual.loss,expected,atol=2e-6,rtol=2e-5)
    actual.loss.backward(); expected.backward()
    for (name,p),(other_name,q) in zip(model.named_parameters(),other.named_parameters()):
        assert name == other_name
        if p.grad is None or q.grad is None:
            assert p.grad is q.grad is None
        else:
            torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-5,msg=name)


def test_group_reduction_is_explicit_and_zero_mass_teacher_is_gated():
    t = api(); model,ids,mask = example()
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    scores = out.scores.repeat(3,1,1,1)
    teachers = mass.repeat(3,1,1); teachers[1] = 0
    weights = torch.tensor([.2,.7,1.3])
    result = t.group_distillation(scores,out.memberships*3,teachers,temperature=1.,group_weights=weights)
    expected = anneal_distill_loss(out.scores[0],out.memberships[0],mass[0],1.)
    assert result.active.tolist() == [True,False,True]
    torch.testing.assert_close(result.per_group,torch.stack([expected,expected*0,expected]))
    torch.testing.assert_close(result.loss,expected*1.5)
    with pytest.raises(TypeError):
        t.group_distillation(scores,out.memberships*3,teachers,temperature=1.)


def test_prediction_rows_do_not_leak_answer_or_future_tokens():
    t = api(); model,ids,mask = example()
    mask.zero_(); mask[:,10] = True
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    before = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    altered = ids.clone(); altered[:,10:] = (altered[:,10:]+2)%19
    after = t.group_attention_mass(model,altered,mask,out,preserve_soft_bias=True)
    torch.testing.assert_close(before,after,atol=0,rtol=0)
    assert before[:,:,4:].count_nonzero() == 0  # source excludes prediction chunk itself


def test_chunk_zero_teacher_is_zero_and_does_not_consume_dropout_rng():
    t = api(); model,ids,mask = example(); mask.zero_(); mask[:,1] = True
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    rng = torch.get_rng_state()
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=False)
    assert not mass.count_nonzero() and torch.equal(rng,torch.get_rng_state())
    result = t.group_distillation(out.scores,out.memberships,mass,temperature=1.,group_weights=torch.ones(1))
    assert result.loss == 0 and not result.active.any()


def test_unverified_native_teacher_is_rejected():
    t = api(); model,ids,mask = example()
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    cfg = model.cfg
    hybrid = native_constructor_shell(cfg,model.reader,theta=cfg.rope_theta,dropout=cfg.dropout,bias=True)
    native = GroupedSSALM(hybrid,model.scorer,cfg=cfg,group_ids=((1,None),),layer_groups=(None,(0,0)))
    with pytest.raises(ValueError,match='verified pinned'):
        t.group_attention_mass(native,ids,mask,out,preserve_soft_bias=True)


def test_mass_uses_only_owning_layer_head_with_distinct_survival_masks():
    t = api(); cfg,reader,scorer = setup()
    model = GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,0),(0,1),(1,None)),
                         layer_groups=((0,1),(2,2)))
    with torch.no_grad():
        for block in reader.blocks:
            block.attn.qkv.weight[:2*cfg.d_model].zero_()  # zero QK makes the independent answer analytic
    ids = torch.ones(1,16,dtype=torch.long); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,10] = True
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    logw = -torch.arange(3.)[:,None,None,None]*torch.arange(8.)[None,None,None,:]/2
    out.log_survival = logw.expand(3,1,8,8)
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    expected = torch.zeros(3,1,8)
    for group,multiplicity in enumerate((1,1,2)):
        probabilities = (-group*torch.arange(5.).repeat_interleave(2)/2).softmax(0)
        expected[group,0,:4] = probabilities.view(5,2).sum(1)[:4]*multiplicity
    torch.testing.assert_close(mass,expected,atol=1e-7,rtol=1e-6)


def test_empty_slates_skip_nonzero_mass_teacher_without_nan():
    t = api(); model,ids,mask = example(); ids = ids[:,:6]; mask = mask[:,:6]
    mask.zero_(); mask[:,-1] = True
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    assert mass.sum() > 0 and out.scores.shape[2] == 0
    result = t.group_distillation(out.scores,out.memberships,mass,temperature=1.,group_weights=torch.ones(1))
    assert result.loss == 0 and not result.active.any()


@pytest.mark.parametrize('weights',[torch.tensor([-1.]),torch.tensor([float('nan')]),torch.ones(2)])
def test_invalid_group_reduction_weights_fail(weights):
    t = api(); model,ids,mask = example()
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    with pytest.raises(ValueError,match='weights'):
        t.group_distillation(out.scores,out.memberships,mass,temperature=1.,group_weights=weights)


@pytest.mark.parametrize('preserve',[False,True])
@pytest.mark.parametrize('tile',[1,3,64])
def test_query_tiles_match_dense_source_mass_targets_and_student_gradients(monkeypatch,preserve,tile):
    torch.manual_seed(184)
    t = api(); model,_,_ = example(); model.double().eval()
    ids = torch.randint(1,19,(2,31)); mask = torch.zeros_like(ids,dtype=torch.bool)
    mask[0,9:29] = True; mask[1,13:22] = True  # Unequal valid rows and a partial final chunk.
    out = model(ids,**options(anneal=(.7,.8,.1,1.3,None,False),preserve_soft_bias=preserve,
                             reader_query_tile=3,replay_tile_rows=5,checkpoint_tiles=True))
    expected = annealed_attention_mass(model.reader,ids,mask,out.log_survival[0],
                                      membership=out.memberships[0] if preserve else None)
    shapes = []; reads = []; original = torch.Tensor.softmax; original_mix = t._mix
    def softmax(self,*args,**kwargs):
        shapes.append(tuple(self.shape))
        return original(self,*args,**kwargs)
    def mix(*args,**kwargs):
        reads.append((kwargs['reader_query_tile'],kwargs['checkpoint_tiles']))
        return original_mix(*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor,'softmax',softmax)
        patch.setattr(t,'_mix',mix)
        actual = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=preserve,query_tile=tile)
    assert shapes and all(s[-2] <= tile for s in shapes)
    assert reads == [(3,False)]*model.cfg.n_layers
    torch.testing.assert_close(actual[0],expected,atol=2e-12,rtol=2e-11)
    a = t.group_distillation(out.scores,out.memberships,actual,temperature=.8,group_weights=torch.ones(1)).loss
    b = anneal_distill_loss(out.scores[0],out.memberships[0],expected,.8)
    torch.testing.assert_close(a,b,atol=2e-12,rtol=2e-11)
    ga, = torch.autograd.grad(a,out.scores,retain_graph=True)
    gb, = torch.autograd.grad(b,out.scores)
    torch.testing.assert_close(ga,gb,atol=2e-12,rtol=2e-11)


@pytest.mark.parametrize('tile',[0,-1,True,1.5])
def test_teacher_rejects_invalid_query_tile(tile):
    t = api(); model,ids,mask = example()
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False)))
    with pytest.raises(ValueError,match='query_tile'):
        t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True,query_tile=tile)


@pytest.mark.parametrize('native',[False,True])
def test_tiled_fresh_teacher_never_materializes_full_token_square(native):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten
    from test_slm_thesis_native_teacher import mock_native
    t = api(); model = mock_native() if native else example()[0]
    model.eval(); ids = torch.ones(2,31,dtype=torch.long)
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,10:] = True
    out = model(ids,**options(anneal=(.7,.8,0.,1.,None,False),reader_query_tile=3))
    length = out.log_survival.size(-1)*model.cfg.chunk_size
    class NoTokenSquare(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result = func(*args,**(kwargs or {}))
            for value in tree_flatten(result)[0]:
                if isinstance(value,torch.Tensor) and value.ndim >= 4:
                    assert value.shape[-2:] != (length,length), (func,value.shape)
            return result
    with NoTokenSquare():
        mass = t.group_attention_mass(model,ids,mask,out,preserve_soft_bias=True,query_tile=3)
    assert mass.sum() > 0
