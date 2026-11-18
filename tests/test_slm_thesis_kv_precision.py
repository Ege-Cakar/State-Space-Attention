"""SSA K/V storage precision: BF16 rounding once at the projection boundary."""
import inspect
from pathlib import Path

import pytest
import torch

from needle_task import train
from needle_task.ssa import SSAAttention, SSAConfig
from needle_task.ssa_semi import build_semi_model
from needle_task.slm.thesis_conditioned_scorer import ConditionedTokenScorer, ConditioningConfig
from needle_task.slm.thesis_grouped_ssa import GroupedSSALM


def config(kv_dtype, **overrides):
    return SSAConfig(vocab_size=23,d_model=16,n_heads=2,n_layers=2,d_ff=24,dropout=0.,
                     chunk_size=2,mem_chunks=2,window_chunks=1,kv_dtype=kv_dtype,**overrides)


def grouped(kv_dtype):
    torch.manual_seed(5)
    cfg = config(kv_dtype)
    reader,base = build_semi_model(**vars(cfg),scorer_dim=8,scorer_layers=1)
    scorer = ConditionedTokenScorer(base,ConditioningConfig(layer_ids=(0,1),head_ids=(),injection='cls',
                                                            table_mode='additive',init_std=.02))
    return GroupedSSALM(reader,scorer,cfg=cfg,group_ids=((0,None),(1,None)),layer_groups=((0,0),(1,1)))


def test_storage_is_identity_for_float32_and_bf16_round_trip_otherwise():
    k = torch.randn(3,5); v = torch.randn(3,5)
    fp32 = SSAAttention(config('float32')); bf16 = SSAAttention(config('bfloat16'))
    assert fp32.storage(k,v) == (k,v)
    rk,rv = bf16.storage(k,v)
    assert rk.dtype == torch.float32 and torch.equal(rk,k.to(torch.bfloat16).float()) and torch.equal(rv,v.to(torch.bfloat16).float())
    assert not torch.equal(rk,k)
    with pytest.raises(ValueError,match='kv_dtype'):
        SSAAttention(config('float16'))


def test_default_precision_is_unchanged_and_bf16_changes_logits_but_keeps_gradients():
    ids = torch.randint(1,23,(2,12))
    options = dict(sample_temp=0.,detach_inputs=False,read_ste=True,ste_centered=True,
                   grad_checkpoint=False,anneal=None,preserve_soft_bias=True)
    a = grouped('float32'); b = grouped('bfloat16')  # Same seed: identical weights, different storage precision.
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    la = a(ids,**options).logits; lb = b(ids,**options).logits
    assert la.dtype == lb.dtype == torch.float32 and not torch.equal(la,lb)
    lb.sum().backward()
    grad = b.reader.blocks[0].attn.qkv.weight.grad
    assert grad is not None and grad[16:].abs().sum() > 0  # K/V rows receive gradient through the rounding.


def test_every_kv_production_site_rounds_through_storage():
    from needle_task import ssa_parallel
    from needle_task.slm import thesis_grouped_distillation, thesis_grouped_ssa, thesis_ssa
    from experiments import token_train
    sites = [ssa_parallel.forward_parallel, ssa_parallel.forward_annealed, SSAAttention.forward,
             thesis_ssa.NativeSSAMixer.forward, thesis_grouped_ssa._mix,
             thesis_grouped_distillation.group_attention_mass, token_train.annealed_attention_mass]
    for site in sites:
        assert '.storage(' in inspect.getsource(site), site.__qualname__


def test_cli_flag_reaches_the_model_config_and_non_ssa_arms_reject_it():
    args = train.parse_args(['--kv-dtype','bfloat16'])
    assert train.model_config(args,8)['kv_dtype'] == 'bfloat16'
    assert train.model_config(train.parse_args([]),8)['kv_dtype'] == 'float32'
    from experiments.slm.thesis_train import prepare
    scaling=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=4,num_heads=2,
        head_dim=16,expand_v=1,attention_heads=4,attention_kv_heads=4,vocab_size=8,
        pad_token_id=0,bos_token_id=None,eos_token_id=None,max_position_embeddings=64,
        window_size=12,buffer_size=4,sink_size=1,tie_word_embeddings=True)
    spec=dict(schema_version=1,precision='fp32_native_bf16',
        benchmark_args=['--no-curriculum-evict','--equal-length-batches','--kv-dtype','bfloat16'],
        model=dict(kind='lalte',source_root='/unused',published_scale='0.4B',scaling=scaling),
        training={'initialization':'first_batch'})
    with pytest.raises(ValueError,match='kv-dtype'):
        prepare(spec)


def test_grouped_checkpoint_state_records_precision_and_accepts_old_states():
    from needle_task.slm.thesis_benchmark_models import GroupedEvaluation
    owner = GroupedEvaluation(grouped('bfloat16'))
    state = owner.get_extra_state()
    assert state['kv_dtype'] == 'bfloat16'
    owner.set_extra_state(state)
    old = GroupedEvaluation(grouped('float32'))
    old.set_extra_state({'precision':None,'execution':old.get_extra_state()['execution']})
    with pytest.raises(RuntimeError):
        owner.set_extra_state({'precision':None,'execution':state['execution'],'kv_dtype':'float32'})
