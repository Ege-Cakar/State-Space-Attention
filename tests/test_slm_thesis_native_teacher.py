"""CPU mock native graph contract only; these tests do not execute GDN/FLA kernels."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from needle_task.slm.config import HOLA_COMMIT
from needle_task.slm.thesis_grouped_distillation import group_attention_mass
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM, GroupedNativeSSAMixer
from needle_task.slm.thesis_ssa import NativeSSAHybrid, head_memberships
from test_slm_thesis_grouped_ssa import setup, options


class MockContext(nn.Module):
    """Deliberately simple causal context transform, NOT a GDN implementation."""
    def __init__(self, dropout):
        super().__init__(); self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(x + x.cumsum(1)/torch.arange(1,x.size(1)+1,device=x.device)[None,:,None])


class MockNativeReader(nn.Module):
    """Exercise actual SSA mixers and kwargs transport in a labelled mock graph."""
    def __init__(self, pure, cfg):
        super().__init__(); self.embedding = copy.deepcopy(pure.tok)
        self.config = SimpleNamespace(hidden_size=cfg.d_model,to_dict=lambda:dict(hidden_size=cfg.d_model))
        self.model = nn.Module(); self.model.layers = nn.ModuleList([MockContext(cfg.dropout),copy.deepcopy(pure.blocks[1])])
        block = self.model.layers[1]
        block.attn = GroupedNativeSSAMixer(block.attn,layer_idx=1,chunk_size=cfg.chunk_size,
            window_chunks=cfg.window_chunks,segment_bias=nn.Parameter(pure.seg.detach().clone()))
        block.attn.attention.p = cfg.dropout
        self.norm = copy.deepcopy(pure.norm); self.is_gradient_checkpointing = False
        self.calls = 0; self.fail_after_read = False

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, use_cache, return_dict, **kwargs):
        assert use_cache is False and return_dict is True
        self.calls += 1
        x = self.model.layers[0](inputs_embeds)
        block = self.model.layers[1]
        x = x+block.attn(block.n1(x),**kwargs)[0]
        x = x+block.ffn(block.n2(x))
        if self.fail_after_read:
            raise RuntimeError('mock native failure')
        return SimpleNamespace(logits=self.norm(x)@self.embedding.weight.T)


def mock_native(*, dropout=0.):
    cfg,pure,scorer = setup(); cfg = replace(cfg,dropout=dropout)
    pure.cfg = cfg
    backbone = nn.Module(); backbone.reader = MockNativeReader(pure,cfg)
    hybrid = NativeSSAHybrid(backbone,('gdn','ssa'))
    # Test fixture marker only: real construction verifies source in ThesisBackboneLM.
    hybrid.architecture_manifest['source_commit'] = HOLA_COMMIT
    model = GroupedSSALM(hybrid,scorer,cfg=cfg,group_ids=((1,0),(1,1)),layer_groups=(None,(0,1)))
    return model


def native_kwargs(model, output, preserve):
    states = {i:(head_memberships(output.memberships,head_to_group=groups),None)
              for i,groups in enumerate(model.layer_groups) if groups is not None}
    biases = {i:torch.stack([output.log_survival[g] for g in groups],1)
              for i,groups in enumerate(model.layer_groups) if groups is not None}
    return dict(use_cache=False,return_dict=True,ssa_state=states,ssa_ste_centered=False,
                ssa_logw=biases,ssa_preserve_soft_bias=preserve)


@pytest.mark.parametrize('preserve',[False,True])
@pytest.mark.parametrize('tile',[1,3,64])
def test_native_teacher_uses_actual_normalized_qkv_and_perhead_owner(preserve,tile):
    from needle_task.ssa import apply_rope,rope_tables
    torch.manual_seed(82); model = mock_native().double()
    ids = torch.randint(1,19,(2,16)); mask = torch.zeros_like(ids,dtype=torch.bool)
    mask[0,11:15] = True; mask[1,9:13] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False),preserve_soft_bias=preserve))
    native = model.reader.backbone.reader; mixer = native.model.layers[1].attn
    captured = []
    hook = mixer.attention.qkv.register_forward_hook(lambda m,a,v: captured.append(v.detach()))
    with torch.no_grad():
        native(inputs_embeds=native.embedding(ids),**native_kwargs(model,out,preserve))
    hook.remove()
    q,k,_ = captured[0].view(2,16,3,2,8).permute(2,0,3,1,4)
    cos,sin = rope_tables(torch.arange(16),8,model.cfg.rope_theta,q.dtype)
    q,k = apply_rope(q,cos,sin),apply_rope(k,cos,sin)
    expected = out.scores.new_zeros(2,2,8)
    for group in range(2):
        for b in range(2):
            rows = mask[b].nonzero().flatten()-1
            for row in rows.tolist():
                logits = (q[b,group,row]@k[b,group,:row+1].T)/8**.5
                logits += out.log_survival[group,b,row//2].repeat_interleave(2)[:row+1].detach()
                if preserve:
                    for slot,chunk in enumerate(out.memberships[group].residents[b,row//2].tolist()):
                        if chunk >= 0:
                            logits[chunk*2:min(chunk*2+2,row+1)] += (q[b,group,row]@mixer.segment_bias[slot].view(2,8)[group])/8**.5
                probs = torch.nn.functional.pad(logits.softmax(0),(0,15-row))
                expected[group,b] += probs.view(8,2).sum(1)
            expected[group,b,rows[0]//2:] = 0
    calls = native.calls
    actual = group_attention_mass(model,ids,mask,out,preserve_soft_bias=preserve,query_tile=tile)
    assert native.calls == calls+1 and not actual.requires_grad
    torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)


def test_native_teacher_preserves_modes_dropout_rng_and_cleans_hooks():
    torch.manual_seed(83); model = mock_native(dropout=.2)
    ids = torch.randint(1,19,(2,16)); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,11:15] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False)))
    native = model.reader.backbone.reader; projection = native.model.layers[1].attn.attention.qkv
    modes = [m.training for m in model.modules()]; rng = torch.get_rng_state()
    with torch.no_grad():
        native(inputs_embeds=native.embedding(ids),**native_kwargs(model,out,True))
    after = torch.get_rng_state(); torch.set_rng_state(rng)
    group_attention_mass(model,ids,mask,out,preserve_soft_bias=True,query_tile=1)
    assert torch.equal(after,torch.get_rng_state()) and modes == [m.training for m in model.modules()]
    assert not projection._forward_hooks
    native.fail_after_read = True
    with pytest.raises(RuntimeError,match='mock native failure'):
        group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    assert not projection._forward_hooks


def test_native_teacher_requires_verified_installer_marker():
    model = mock_native(); ids = torch.ones(1,16,dtype=torch.long); mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-1] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False)))
    model.reader.architecture_manifest.pop('source_commit')
    with pytest.raises(ValueError,match='pinned|verified'):
        group_attention_mass(model,ids,mask,out,preserve_soft_bias=False)


def test_native_teacher_expands_memberships_and_chunk_bias_only_during_owning_layer(monkeypatch):
    model = mock_native(); native = model.reader.backbone.reader
    native.model.layers.append(copy.deepcopy(native.model.layers[1]))
    native.model.layers[2].attn.layer_idx = 2
    def two_layers(*,inputs_embeds,use_cache,return_dict,**kwargs):
        x = native.model.layers[0](inputs_embeds)
        for block in native.model.layers[1:]:
            x = x+block.attn(block.n1(x),**kwargs)[0]
            x = x+block.ffn(block.n2(x))
        return SimpleNamespace(logits=native.norm(x)@native.embedding.weight.T)
    monkeypatch.setattr(native,'forward',two_layers)
    hybrid = NativeSSAHybrid(model.reader.backbone,('gdn','ssa','ssa'))
    hybrid.architecture_manifest['source_commit'] = HOLA_COMMIT  # Mock-only marker.
    model = GroupedSSALM(hybrid,model.scorer,cfg=model.cfg,
        group_ids=((1,0),(1,1),(0,0),(0,1)),layer_groups=(None,(0,1),(2,3)))
    ids = torch.ones(2,31,dtype=torch.long)
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,12:] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False),reader_query_tile=3,
                             replay_tile_rows=5,checkpoint_tiles=True))
    original = native.forward; active = {}; visits = []
    def checked(**kwargs):
        active.update(kwargs)
        assert kwargs['ssa_reader_query_tile'] == 3 and kwargs['ssa_checkpoint_tiles'] is False
        assert not kwargs['ssa_state'] and not kwargs['ssa_logw']
        result = original(**kwargs)
        assert not kwargs['ssa_state'] and not kwargs['ssa_logw']
        return result
    monkeypatch.setattr(native,'forward',checked)
    def inspect_layer(module,inputs,qkv,i):
        assert set(active['ssa_state']) == set(active['ssa_logw']) == {i}
        visits.append(i)
    hooks = [native.model.layers[i].attn.attention.qkv.register_forward_hook(
        lambda m,a,v,i=i:inspect_layer(m,a,v,i)) for i in (1,2)]
    try:
        mass = group_attention_mass(model,ids,mask,out,preserve_soft_bias=True,query_tile=3)
    finally:
        for hook in hooks:
            hook.remove()
    assert mass.sum() > 0
    assert visits == [1,2]
    for block in native.model.layers[1:]:
        mixer = block.attn
        assert not mixer._forward_pre_hooks and not mixer._forward_hooks
        assert not mixer.attention.qkv._forward_hooks


def test_native_teacher_never_reenters_scorer_and_respects_causal_prediction_rows(monkeypatch):
    model = mock_native(); ids = torch.randint(1,19,(2,16))
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,10] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False)))
    def forbidden(*args,**kwargs):
        raise AssertionError('Teacher must reuse supplied memberships/survival without scorer')
    monkeypatch.setattr(model.scorer,'forward',forbidden)
    before = group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    ids[:,10:] = (ids[:,10:]+1)%19
    after = group_attention_mass(model,ids,mask,out,preserve_soft_bias=True)
    torch.testing.assert_close(before,after,atol=0,rtol=0)


def test_native_mock_protocol_soft_teacher_then_hard_quest_recovery():
    from test_slm_thesis_grouped_training import fixture,Wrapper,protocol
    torch.manual_seed(91)
    _,args,loader = fixture(groups=2,soft=.25)
    model = Wrapper(mock_native()); args.quest_shadow = True; args.quest_topk = 1
    p = protocol(model,args); opt = torch.optim.AdamW(model.parameters(),lr=.001)
    scorer = model.grouped.scorer.base.head.weight.detach().clone()
    p.begin_epoch(1,None)
    loss,step,metrics = p.train_epoch(model,loader,opt,torch.device('cpu'),0,None,args,1)
    assert metrics['train/anneal_distill'] > 0 and not torch.equal(scorer,model.grouped.scorer.base.head.weight)
    extra = p.evaluate_extra(model,loader,torch.device('cpu'),args,1)
    p.observe_epoch(extra|{'val/exact':0.})
    p.begin_epoch(2,None)
    loss,step,metrics = p.train_epoch(model,loader,opt,torch.device('cpu'),step,None,args,2)
    assert step == 6 and loss > 0 and metrics['train/recovery_flushes'] == 2
    assert metrics['train/recovered'] > 0 and metrics['train/loss_recovery_weighted'] > 0
    assert not model.grouped.reader.backbone.reader.model.layers[1].attn.attention.qkv._forward_hooks


def test_native_protocol_rejects_unverified_or_hard_only_mixers():
    from test_slm_thesis_grouped_training import fixture,Wrapper,protocol
    from needle_task.slm.thesis_ssa import NativeSSAMixer
    _,args,_ = fixture(groups=2,soft=.25); model = Wrapper(mock_native())
    native = model.grouped.reader.backbone.reader
    old = native.model.layers[1].attn
    native.model.layers[1].attn = NativeSSAMixer(old.attention,layer_idx=1,chunk_size=2,window_chunks=1,
                                              segment_bias=old.segment_bias)
    with pytest.raises(ValueError,match='GroupedNativeSSAMixer'):
        protocol(model,args)


def test_native_soft_evaluation_sets_eval_even_without_dropout_and_restores_modes(monkeypatch):
    from test_slm_thesis_grouped_training import fixture,Wrapper,protocol
    _,args,loader = fixture(groups=2,soft=.25)
    model = Wrapper(mock_native()); p = protocol(model,args); p.begin_epoch(1,None)
    native = model.grouped.reader.backbone.reader; seen = []; original = native.forward
    def checked(**kwargs):
        seen.append(native.training)
        return original(**kwargs)
    monkeypatch.setattr(native,'forward',checked)
    before = [m.training for m in model.modules()]
    p.evaluate_extra(model,loader,torch.device('cpu'),args,1)
    assert seen and not any(seen) and before == [m.training for m in model.modules()]


@pytest.mark.parametrize('repeats',[0,2])
def test_native_teacher_requires_each_projection_exactly_once_and_cleans_up(monkeypatch,repeats):
    model = mock_native(); ids = torch.ones(1,16,dtype=torch.long)
    mask = torch.zeros_like(ids,dtype=torch.bool); mask[:,-1] = True
    out = model(ids,**options(anneal=(.65,.8,0.,1.,None,False)))
    native = model.reader.backbone.reader; projection = native.model.layers[1].attn.attention.qkv
    def malformed(*,inputs_embeds,**kwargs):
        for _ in range(repeats):
            projection(inputs_embeds)
        return SimpleNamespace(logits=inputs_embeds)
    monkeypatch.setattr(native,'forward',malformed)
    with pytest.raises(ValueError,match='every declared|more than once|owning SSA mixer'):
        group_attention_mass(model,ids,mask,out,preserve_soft_bias=False)
    assert not projection._forward_hooks
