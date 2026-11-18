"""Benchmark glue against original controller helpers; the CPU reader is a fixture."""
import copy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from needle_task import train
from needle_task.slm.thesis_benchmark_models import LaLTEEvaluation
from needle_task.slm.thesis_lalte import LaLTEBaseline, published_config
from needle_task.slm.thesis_lalte_training import LaLTEBenchmarkTraining


class Output(SimpleNamespace):
    def __getitem__(self,key):
        assert key == -1
        return self.stat


class Reader(nn.Module):
    is_gradient_checkpointing = False

    def __init__(self,config):
        super().__init__()
        self.config = SimpleNamespace(attn=config['attn'])
        self.config.attn.update(layers=[1],num_kv_heads=2,buffer_size=4)
        self.embed = nn.Embedding(8,4)
        self.head = nn.Linear(4,8)
        self.model = nn.Module()
        self.model.use_lte = True
        self.model.router = nn.Linear(4,2)
        self.model.register_buffer('l1_lambda',torch.zeros(1,2))
        self.model.register_buffer('num_kept',torch.zeros(1,2))

    def forward(self,input_ids,**kwargs):
        hidden = self.embed(input_ids)
        scores = self.model.router(hidden[:,:-6])
        return Output(loss=None,logits=self.head(hidden),stat=(
            {1:(scores>0).float().mean(1)},{1:scores>0},{1:scores}))


class Loader(list):
    dataset = SimpleNamespace(cfg=SimpleNamespace(task='copy'),tokenizer=SimpleNamespace(pad_id=0))


@pytest.fixture
def fixture():
    pytest.importorskip('einops')  # upstream training helpers; not in the pinned environment
    source = os.environ.get('LALTE_SOURCE_ROOT', str(Path(__file__).resolve().parents[1] / 'third_party/lalte'))
    torch.manual_seed(23)
    baseline = LaLTEBaseline.__new__(LaLTEBaseline)
    nn.Module.__init__(baseline)
    baseline.source_root = source
    baseline.reader = Reader(published_config(source,scale='0.4B'))
    baseline.manifest = {'scope':'CPU glue fixture; original controller, no native reader'}
    model = LaLTEEvaluation(baseline)
    args = train.parse_args(['--no-curriculum-evict','--noise-every','0','--grad-clip','0'])
    protocol = LaLTEBenchmarkTraining(sequence_length=16)
    protocol.bind(model,args,None)
    checkpoint = protocol.state_dict()
    checkpoint['session']['completed_steps'] = 31
    model.baseline.reader.model.l1_lambda.fill_(.25)
    model.baseline.reader.model.num_kept.fill_(10.)
    protocol.bind(model,args,checkpoint)
    ids = torch.randint(1,8,(2,16)); mask = torch.zeros_like(ids,dtype=torch.bool)
    mask[:,-2:] = True
    return model,args,protocol,Loader([dict(input_ids=ids,answer_mask=mask)])


def test_optimizer_step_matches_original_helpers_and_masked_task_loss(fixture):
    model,args,protocol,loader = fixture
    reference = copy.deepcopy(model)
    session = reference.baseline.training_session(sequence_length=16,completed_steps=31)
    optimizers = [torch.optim.AdamW(m.parameters(),lr=1e-3) for m in (model,reference)]
    measured,step,metrics = protocol.train_epoch(model,loader,optimizers[0],torch.device('cpu'),
                                                31,None,args,1)
    train.load_torch()
    session.begin_step()
    output = reference.output(loader[0]['input_ids'])
    task = train.causal_answer_loss(output.logits,loader[0]['input_ids'],loader[0]['answer_mask'])
    combined = session.add_loss(output,task_loss=task)
    combined.backward()
    session.finish_step(parallel_dims=SimpleNamespace(dp_replicate_enabled=False,
        dp_shard_enabled=False,cp_enabled=False),world_mesh=None)
    optimizers[1].step()
    assert step == 32 and measured == float(combined.detach())
    assert metrics['router_loss'] > 0 and metrics['main_loss'] == float(task.detach())
    for name,value in model.state_dict().items():
        if isinstance(value,torch.Tensor):
            torch.testing.assert_close(value,reference.state_dict()[name],atol=0,rtol=0)
    resumed = LaLTEBenchmarkTraining(sequence_length=16)
    resumed.bind(model,args,protocol.state_dict())
    assert resumed.session.begin_step() == 33


def test_padding_cannot_silently_enter_published_router_controller(fixture):
    model,args,protocol,loader = fixture
    loader[0]['input_ids'][0,-1] = 0
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(ValueError,match='unpadded'):
        protocol.train_epoch(model,loader,optimizer,torch.device('cpu'),31,None,args,1)


def test_first_batch_initializes_once_across_lengths_curricula_and_resume(fixture,monkeypatch):
    model,args,_,loader = fixture
    protocol = LaLTEBenchmarkTraining(initialization='first_batch')
    calls=[];original=model.baseline.training_session
    def create(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(model.baseline,'training_session',create)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    protocol.bind(model,args,None)
    before=protocol.state_dict()
    assert before['session'] is None and before['contract']['sequence_length'] is None
    assert before['contract']['initialization']=='first_batch' and not calls
    protocol.bind(model,args,before)
    router=model.baseline.reader.model.router
    assert all(any(p is q for group in optimizer.param_groups for q in group['params']) for p in router.parameters())
    protocol.begin_epoch(1,SimpleNamespace(stage=0))
    _,step,_=protocol.train_epoch(model,loader,optimizer,torch.device('cpu'),0,None,args,1)
    assert calls==[dict(sequence_length=16,completed_steps=0)]
    assert all(p.requires_grad and p.grad is not None for p in router.parameters())
    saved=copy.deepcopy(protocol.state_dict());state=copy.deepcopy(model.state_dict())
    opt=copy.deepcopy(optimizer.state_dict())
    assert saved['contract']['sequence_length']==16
    short=Loader([{k:v[:,:12].clone() for k,v in loader[0].items()}])
    short[0]['answer_mask'][:,-2:]=True
    protocol.begin_epoch(2,SimpleNamespace(stage=1))
    a=protocol.train_epoch(model,short,optimizer,torch.device('cpu'),step,None,args,2)
    assert len(calls)==1
    expected=copy.deepcopy(model.state_dict())
    model.load_state_dict(state);optimizer.load_state_dict(opt)
    resumed=LaLTEBenchmarkTraining(initialization='first_batch')
    resumed.bind(model,args,saved)
    torch.testing.assert_close(model.baseline.reader.model.num_kept,state['baseline.reader.model.num_kept'],rtol=0,atol=0)
    resumed.begin_epoch(2,SimpleNamespace(stage=1))
    b=resumed.train_epoch(model,short,optimizer,torch.device('cpu'),step,None,args,2)
    assert a==b and calls[-1]==dict(sequence_length=16,completed_steps=1)
    for name,value in model.state_dict().items():
        if isinstance(value,torch.Tensor):torch.testing.assert_close(value,expected[name],rtol=0,atol=0)


def test_initialization_policy_and_checkpoint_consistency(fixture):
    model,args,_,_=fixture
    with pytest.raises(ValueError):LaLTEBenchmarkTraining(initialization='first_batch',sequence_length=16)
    with pytest.raises(ValueError):LaLTEBenchmarkTraining(initialization='unknown')
    protocol=LaLTEBenchmarkTraining(initialization='first_batch');protocol.bind(model,args,None)
    bad=copy.deepcopy(protocol.state_dict());bad['contract']['sequence_length']=16
    with pytest.raises(ValueError,match='initialization'):protocol.bind(model,args,bad)


@pytest.mark.parametrize('settings',[{'initialization':'first_batch'},{'sequence_length':16}])
def test_driver_accepts_selected_policy_and_explicit_fixed_fixtures(settings):
    from experiments.slm.thesis_train import prepare
    scaling=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=4,num_heads=2,
        head_dim=16,expand_v=1,attention_heads=4,attention_kv_heads=4,vocab_size=8,
        pad_token_id=0,bos_token_id=None,eos_token_id=None,max_position_embeddings=64,
        window_size=12,buffer_size=4,sink_size=1,tie_word_embeddings=True)
    spec=dict(schema_version=1,precision='fp32_native_bf16',
        benchmark_args=['--no-curriculum-evict','--equal-length-batches'],
        model=dict(kind='lalte',source_root='/unused/no-model-construction',published_scale='0.4B',scaling=scaling),
        training=settings)
    _,_,protocol=prepare(spec)
    assert protocol.initialization==('first_batch' if 'initialization' in settings else 'fixed')
    spec['training']={'initialization':'first_batch','sequence_length':16}
    with pytest.raises(ValueError,match='exactly'):prepare(spec)


def glue_model():
    baseline = LaLTEBaseline.__new__(LaLTEBaseline)
    nn.Module.__init__(baseline)
    baseline.source_root = '/unused'
    baseline.reader = Reader({'attn':{}})
    baseline.manifest = {'scope':'CPU glue fixture'}
    return LaLTEEvaluation(baseline)


def test_activation_checkpointing_is_rejected_everywhere_for_lalte():
    # Published activation_checkpoint.mode="none"; HF non-reentrant breaks upstream lte.py.
    model = glue_model(); model.train()
    args = train.parse_args(['--no-curriculum-evict','--noise-every','0','--grad-checkpoint'])
    with pytest.raises(ValueError,match='grad-checkpoint'):
        LaLTEBenchmarkTraining(sequence_length=16).bind(model,args,None)
    with pytest.raises(ValueError,match='grad-checkpoint'):
        model(torch.ones(2,16,dtype=torch.long),grad_checkpoint=True)
    assert model.output(torch.ones(2,16,dtype=torch.long)).logits.shape == (2,16,8)
    from experiments.slm.thesis_train import prepare
    scaling=dict(hidden_size=32,intermediate_size=64,num_hidden_layers=4,num_heads=2,
        head_dim=16,expand_v=1,attention_heads=4,attention_kv_heads=4,vocab_size=8,
        pad_token_id=0,bos_token_id=None,eos_token_id=None,max_position_embeddings=64,
        window_size=12,buffer_size=4,sink_size=1,tie_word_embeddings=True)
    spec=dict(schema_version=1,precision='fp32_native_bf16',
        benchmark_args=['--no-curriculum-evict','--equal-length-batches','--grad-checkpoint'],
        model=dict(kind='lalte',source_root='/unused/no-model-construction',published_scale='0.4B',scaling=scaling),
        training={'initialization':'first_batch'})
    with pytest.raises(ValueError,match='grad-checkpoint'):prepare(spec)
    spec['benchmark_args'].remove('--grad-checkpoint')
    assert prepare(spec)[2].initialization == 'first_batch'
