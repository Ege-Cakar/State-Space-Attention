"""CPU dispatch/schema contracts; the stand-in never claims native kernel execution."""
import importlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class Cache:
    def __init__(self, tokens):
        self.tokens=tokens.clone()
    def get_seq_length(self):
        return self.tokens.size(1)


class Baseline(nn.Module):
    def __init__(self):
        super().__init__(); self.weight=nn.Parameter(torch.ones(())); self.reader=self
        self.config=SimpleNamespace(attn=dict(window_size=63,sink_size=2,buffer_size=4),
                                    vocab_size=32)
        self.calls=[]
    def forward(self, ids, *, use_cache, past_key_values=None, **kwargs):
        self.calls.append((ids.size(1),use_cache,past_key_values is not None))
        tokens=ids if past_key_values is None else torch.cat((past_key_values.tokens,ids),1)
        logits=tokens.float().cumsum(1)[...,-1:,None]*self.weight
        return SimpleNamespace(logits=logits,past_key_values=Cache(tokens) if use_cache else None)


def fixture(monkeypatch):
    mod=importlib.import_module('needle_task.slm.thesis_lalte_streaming')
    # Source/runtime loading is the only substituted boundary; loop/state code is real.
    monkeypatch.setattr(mod,'_native_types',lambda baseline: Cache)
    baseline=Baseline(); del baseline.reader; baseline.reader=SimpleNamespace(config=baseline.config)
    baseline.eval()
    return mod.LaLTEStreaming(baseline,prefix_policy='uncached_until_window_and_sinks'),baseline


def test_explicit_bootstrap_then_single_token_cache_and_no_history_views(monkeypatch):
    adapter,model=fixture(monkeypatch); cache=adapter.new_cache()
    ids=(torch.arange(80)%31+1)[None].repeat(2,1)
    logits=adapter.prefill(ids[:,:7],cache,return_all_logits=True)
    torch.testing.assert_close(logits.squeeze(-1),ids[:,:7].float().cumsum(1))
    assert cache.prefix.untyped_storage().nbytes()==7*2*8
    tail=adapter.prefill(ids[:,7:],cache,return_all_logits=True)
    torch.testing.assert_close(tail.squeeze(-1),ids.float().cumsum(1)[:,7:])
    assert model.calls[:63]==[(n,False,False) for n in range(1,64)]
    assert model.calls[63]==(64,True,False)
    assert model.calls[64:]==[(1,True,True)]*16
    assert cache.prefix is None and cache.context==80


def test_final_only_matches_explicit_all_logits_and_stream_guards(monkeypatch):
    adapter,model=fixture(monkeypatch); ids=torch.ones(2,80,dtype=torch.long)
    cache=adapter.new_cache(); final=adapter.prefill(ids,cache)
    all_logits=adapter.prefill(ids,adapter.new_cache(),return_all_logits=True)
    torch.testing.assert_close(final,all_logits[:,-1])
    other,_=fixture(monkeypatch)
    with pytest.raises(ValueError,match='owner'):
        other.step(ids[:,:1],cache)
    with torch.no_grad(): model.weight.add_(1)
    with pytest.raises(ValueError,match='changed'):
        adapter.step(ids[:,:1],cache)
    fresh=adapter.new_cache(); adapter.step(ids[:,:1],fresh)
    model.train()
    with pytest.raises(ValueError,match='eval'):
        adapter.step(ids[:,:1],fresh)


def test_unknown_prefill_policy_rejected(monkeypatch):
    adapter,model=fixture(monkeypatch)
    with pytest.raises(ValueError,match='prefix_policy'):
        type(adapter)(model,prefix_policy='full_prompt')
    model.config.attn['window_size']=16
    with pytest.raises(ValueError,match='64'):
        type(adapter)(model,prefix_policy='uncached_until_window_and_sinks')


def test_original_native_state_schema_counts_every_lte_and_gdn_tensor():
    mod=importlib.import_module('needle_task.slm.thesis_lalte_streaming')
    cfg=dict(num_hidden_layers=2,num_heads=2,head_dim=4,expand_v=2,conv_size=4,
        hidden_size=16,attn=dict(layers=[1],num_heads=2,num_kv_heads=1,
                               window_size=12,buffer_size=4))
    state=[dict(recurrent_state=torch.zeros(2,2,4,8),
        conv_state=(torch.zeros(2,8,4),torch.zeros(2,8,4),torch.zeros(2,16,4)),
        attn_state=None,ffn_state=None),dict(recurrent_state=None,conv_state=None,ffn_state=None,
        attn_state=(torch.zeros(2,17,1,8),torch.zeros(2,17,1,8),torch.zeros(2,17,1),
            torch.zeros(2,dtype=torch.long),torch.zeros(2,dtype=torch.int32),3,
            torch.ones(2,1,dtype=torch.int32)))]
    tensors=mod.lalte_state_tensors(state,config=cfg,batch_size=2)
    assert len(tensors)==10 and tensors['layers.0.recurrent_state'] is state[0]['recurrent_state']
    from needle_task.slm.thesis_memory import tensor_memory
    # GDN1536 + LTE(KV2176 + scores136 + offsets16 + blanks8 + past8).
    assert tensor_memory(tensors)['logical_bytes']==3880
    state[0]['recurrent_state']=torch.zeros(2,2,8,4)
    with pytest.raises(ValueError,match='recurrent_state'):
        mod.lalte_state_tensors(state,config=cfg,batch_size=2)


def test_pinned_uncached_eval_global_pruning_can_change_an_earlier_query():
    import ast
    import os
    from pathlib import Path
    from needle_task.slm.thesis_lalte import verify_source
    source=os.environ.get('LALTE_SOURCE_ROOT',str(Path(__file__).resolve().parents[1]/'third_party/lalte'))
    path=verify_source(source)/'fla/ops/lte/utils.py'
    node=next(n for n in ast.parse(path.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='naive_enforce_buffer_size')
    node.decorator_list=[]  # Execute unchanged Torch helper without importing CUDA modules.
    namespace={'torch':torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    enforce=namespace[node.name]
    scores=torch.zeros(1,40,1); scores[:,0]=1
    before=enforce(scores,scores>0,1,12,0)
    scores[:,25]=2  # This position is future context for query20.
    after=enforce(scores,scores>0,1,12,0)
    assert before[0,0,0] and not after[0,0,0]
    positions=torch.arange(40)
    q=k=torch.zeros(1,1,1,1); k=k.expand(1,1,40,1)
    v=torch.zeros_like(k); v[:,:,0]=1
    def attention(selected):
        mask=((selected[0,:,0] | (20-positions <= 12)) & (positions <= 20))[None,None,None]
        return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=mask).item()
    assert attention(before)==pytest.approx(1/14) and attention(after)==0
