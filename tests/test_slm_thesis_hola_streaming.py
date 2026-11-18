"""Compatibility/control-flow checks; fake recurrence is not native CUDA evidence."""
from dataclasses import replace
from types import SimpleNamespace
import ast
import math
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from needle_task.slm.config import HOLA_COMMIT
from needle_task.slm.thesis_backbones import BackboneConfig
from needle_task.slm.thesis_hola import HOLAConfig, CanonicalHOLA


class FakeCache:
    def __init__(self, state, length):
        self.state, self.length = state, length

    def get_seq_length(self, layer=0):
        return self.length


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.))
        self.is_gradient_checkpointing = False
        self.config = SimpleNamespace(to_dict=lambda: {'fixture': True})
        self.calls = []

    def forward(self, input_ids, use_cache, past_key_values=None, logits_to_keep=0, **kwargs):
        self.calls.append((input_ids.clone(), use_cache, past_key_values is not None))
        if past_key_values is None and input_ids.size(1) < 5:
            raise RuntimeError('upstream topk extent')
        state = input_ids.float().cumsum(1)
        if past_key_values is not None:
            state += past_key_values.state
        logits = (state*self.weight)[..., None]
        length = input_ids.size(1)+(past_key_values.length if past_key_values is not None else 0)
        cache = FakeCache(state[:,-1:].clone(), length) if use_cache else None
        return SimpleNamespace(logits=logits[:,-logits_to_keep:],past_key_values=cache)


def model():
    m = CanonicalHOLA.__new__(CanonicalHOLA); nn.Module.__init__(m)
    base = BackboneConfig(HOLA_COMMIT, ('gdn',), 64,128,32,256,2,32,1.,True,4,1e-6,.02,True,False,None)
    m.config = HOLAConfig(base,5,4,0,None,None);m.reader=Reader();m.manifest={}
    return m


def test_uncached_padding_preserves_real_logits_gradients_and_direct_native_contract():
    m=model(); ids=torch.tensor([[1,2],[3,4]])
    logits=m.uncached_logits(ids)
    assert logits.shape==(2,2,1)
    torch.testing.assert_close(logits[...,0],ids.cumsum(1)*m.reader.weight)
    logits.sum().backward();assert m.reader.weight.grad.item()==14
    called,cached,_=m.reader.calls[-1]
    assert called.shape==(2,5) and not cached and not called[:,2:].any()
    torch.testing.assert_close(m.uncached_logits(ids,logits_to_keep=1),logits[:,-1:])
    m.eval()
    with pytest.raises(RuntimeError,match='upstream'):
        m(ids,use_cache=True)  # Direct native semantics are unchanged.
    m.config=replace(m.config,pad_token_id=None)
    with pytest.raises(ValueError,match='pad_token_id'):
        m.uncached_logits(ids)


def official_functions():
    if 'HOLA_ROOT' not in os.environ:pytest.skip('HOLA_ROOT (a HOLA checkout at the pinned commit) is unset')
    root=Path(os.environ['HOLA_ROOT'])/'fla/layers'
    ns={'torch':torch,'math':math}
    for file,name in [('gdn_swa_ops.py','cache_window_read_sdpa'),('gdn_swa_decode.py','rms_norm_gamma')]:
        tree=ast.parse((root/file).read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(root/file),'exec'),ns)
    return ns['cache_window_read_sdpa'],ns['rms_norm_gamma']


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_official_short_prefix_threshold_and_future_score_exclusion(dtype):
    fn,norm=official_functions();torch.manual_seed(7)
    raw=[torch.randn(2,25,2,8).to(dtype) for _ in range(3)]
    score=torch.ones(2,25,2);score[:,2:]=10000
    with pytest.raises(RuntimeError,match='out of range'):
        fn(*(x[:,:2] for x in raw),9,torch.ones(2),torch.zeros(2),score[:,:2],
           chunk=4,prenormed=True,lowp=True)
    outputs=[]
    for n in (9,25):  # T0=4*floor((9-1)/4)+1=9, across multiple future blocks.
        q,k,v=[x[:,:n] for x in raw]
        outputs.append(fn(norm(q,torch.ones(8)),norm(k,torch.ones(8)),v,9,
            torch.ones(2),torch.zeros(2),score[:,:n],chunk=4,prenormed=True,lowp=True)[:,:2])
    torch.testing.assert_close(*outputs,rtol=0,atol=0)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_official_normalized_multiblock_future_suffix_and_gradient_invariance(dtype):
    fn,norm=official_functions();torch.manual_seed(19)
    raw=[torch.randn(2,29,2,8).to(dtype) for _ in range(3)]
    scores=torch.arange(29).float()[None,:,None].expand(2,-1,2)
    gamma=torch.linspace(.5,1.5,8);outputs=[];grads=[]
    for n in (13,29):
        q,k,v=[x[:,:n].clone().requires_grad_() for x in raw]
        o=fn(norm(q,gamma),norm(k,gamma),v,5,torch.ones(2),torch.zeros(2),scores[:,:n],chunk=4,prenormed=True,lowp=True)
        o[:,:13].float().square().sum().backward()
        outputs.append(o[:,:13]);grads.append([x.grad for x in (q,k,v)])
    torch.testing.assert_close(*outputs,rtol=0,atol=0)
    for a,b in zip(*grads):
        torch.testing.assert_close(a,b[:,:13],rtol=0,atol=0)
        assert not b[:,13:].any()
