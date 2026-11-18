"""Input-only oracle, data contracts, real updates, and durable resume for all four arms."""
from dataclasses import replace
from fractions import Fraction
import random
import re
import shlex
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from needle_task.config import DataConfig
from needle_task.data import Tokenizer, NeedleDataset, collate_examples, answer_sources
from needle_task.mkvt_tokens import MODES, vocabulary
from needle_task import train
from needle_task.transformer import TransformerConfig, TransformerLM
from test_mkvt_rescue import short_task
from test_training_compatibility import ROOT, exact, run, scientific_state
from test_transformer_cosine import PREFIX
from test_wandb_journal import trainer

KEY = r'(?:[a-z]{3}|<K:[a-z]{3}>)'
VALUE = r'(?:[0-9]{2}|<V:[0-9]{2}>)'
BINDING = re.compile(r'VAR ('+KEY+r') = ('+VALUE+r') \. ')
QUERY = re.compile(r'\?('+KEY+r')=')


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path/'stories.txt'
    path.write_text('<|endoftext|>'.join(chr(65+i)*2100 for i in range(20)))
    return DataConfig(task='lm_vt', context_length=1024, max_seq_len=2048,
        key_length=3, value_length=2, chain_length=1, alias_query='name',
        train_examples=32, val_examples=32, text_path=str(path),
        lm_min_doc_chars=1024, lm_split_docs=True, mkvt_tokenization='characters')


def canonical(text):
    return text[3:-1] if text.startswith('<') else text


def rng_state():
    state = np.random.get_state()
    return random.getstate(), (state[0], state[1].tolist(), *state[2:]), torch.get_rng_state()


def read_prefix(ids, tok):
    """Solve from supplied tokens alone, without reading target/answer/span metadata."""
    end = max(i for i, x in enumerate(ids) if x == tok.stoi['='])+1
    prefix = tok.decode(ids[:end])
    bindings = dict(BINDING.findall(prefix))
    query = QUERY.findall(prefix)[-1]
    value = bindings[query]
    answer = [tok.stoi[value]] if value.startswith('<') else tok.encode(value)
    return end, bindings, query, answer


def test_fixed_vocabulary_ratio_and_rng_isolation(cfg):
    before = rng_state()
    vocabulary.cache_clear()
    keys, values = vocabulary()
    assert len(keys) == len(set(keys)) == 832 and len(values) == 100
    assert sum(x.startswith('a') for x in keys) == 32
    assert Fraction(32, 832) == Fraction(26**2, 26**3)
    tokens = [Tokenizer(replace(cfg, mkvt_tokenization=m)).itos for m in MODES[1:]]
    assert all(t == tokens[0] and len(t) == 1029 for t in tokens)
    assert tokens[0][:97] == Tokenizer(replace(cfg, mkvt_tokenization='legacy')).itos
    assert len(set(tokens[0])) == 1029
    vocabulary.cache_clear()
    assert vocabulary() == (keys, values)
    exact(before, rng_state())


@pytest.mark.parametrize('mode', MODES[1:])
def test_all_stages_splits_and_sources(cfg, mode):
    cfg = replace(cfg, mkvt_tokenization=mode)
    tok = Tokenizer(cfg)
    key_width = 1 if mode in ('atomic_keys', 'atomic_both') else 3
    value_width = 1 if mode in ('atomic_values', 'atomic_both') else 2
    for k, p in ((4,16), (4,24), (8,8), (16,16)):
        target = replace(cfg, num_triggered=k, num_pairs=p)
        for stage in train.Curriculum.for_mkvt_short(target,150,5,50,.9).stages:
            active = replace(target, **stage)
            for split, residues in [('train', set(range(8))), ('val', {8}), ('test', {9})]:
                data = NeedleDataset(active, split, tok)
                for seed in range(30):
                    sample = data[seed]
                    ids = sample['input_ids'].tolist()
                    assert len(ids) == active.context_length
                    assert all(0 < x < tok.vocab_size for x in ids)
                    if active.task == 'lm_text':
                        assert sample['answer_mask'].sum() == len(ids)-1
                        assert (ord(tok.decode(ids)[0])-65) % 10 in residues
                        continue
                    end, pairs, query, answer = read_prefix(ids, tok)
                    assert len(pairs) == active.num_pairs
                    assert len(set(pairs.values())) == len(pairs)
                    assert sum(canonical(x).startswith('a') for x in pairs) == active.num_triggered
                    assert canonical(query).startswith('a')
                    assert tuple(answer) == sample['answer']
                    assert len(answer) == value_width and end == sample['answer_start']
                    assert ids[end:] == answer+[tok.stoi['$']]
                    assert sample['answer_mask'].nonzero().flatten().tolist() == list(range(end,end+value_width))
                    assert all(ids[a] == ids[s] for a,s in answer_sources(sample))
                    start, length = sample['needle_spans'][0]
                    assert length == 10+key_width+value_width
                    assert BINDING.fullmatch(tok.decode(ids[start:start+length])).groups() == (query,pairs[query])
                    assert end-(start+length) > 17  # Source excluded from the near-query window.
                    text = tok.decode(ids[:end])
                    filler = QUERY.sub('', BINDING.sub('', text))
                    assert len(set(filler)) == 1 and (ord(filler[0])-65) % 10 in residues


def test_pairing_fresh_data_and_no_global_rng_changes(cfg):
    before = rng_state()
    paired = []
    for mode in MODES[1:]:
        c = replace(cfg,mkvt_tokenization=mode); tok = Tokenizer(c)
        data = NeedleDataset(c,'train',tok)
        fixed = data[0]
        data.refresh(2); epoch = data[0]
        data.refresh(2); exact(epoch,data[0])
        assert not torch.equal(fixed['input_ids'],epoch['input_ids'])
        data.refresh(3); assert not torch.equal(epoch['input_ids'],data[0]['input_ids'])
        with pytest.raises(ValueError): NeedleDataset(c,'val',tok).refresh(2)
        _, bindings, query, _ = read_prefix(epoch['input_ids'].tolist(),tok)
        paired.append((sorted((canonical(k),canonical(v)) for k,v in bindings.items()),canonical(query)))
    assert all(x == paired[0] for x in paired)
    exact(before,rng_state())


class Oracle(torch.nn.Module):
    def __init__(self,tok,wrong=False):
        super().__init__(); self.tok,self.wrong = tok,wrong

    def forward(self,ids):
        logits = torch.zeros(*ids.shape,self.tok.vocab_size)
        for row, sequence in enumerate(ids.tolist()):
            end, _, _, answer = read_prefix(sequence,self.tok)
            for j, token in enumerate(answer):
                if end-1+j < ids.shape[1]:
                    logits[row,end-1+j,0 if self.wrong else token] = 30
        return logits


@pytest.mark.parametrize('mode',MODES[1:])
def test_input_only_oracle_teacher_forcing_and_generation(cfg,mode):
    train.load_torch()
    c = replace(cfg,mkvt_tokenization=mode); tok = Tokenizer(c)
    data = NeedleDataset(c,'val',tok)
    batch = collate_examples([data[i] for i in range(12)],tok.pad_id)
    for wrong in (False,True):
        oracle = Oracle(tok,wrong)
        result = train.evaluate_teacher_forced(oracle,[batch],'cpu',None,1,1,False)
        assert result['exact'] == result['token_acc'] == int(not wrong)
        stats = {}
        assert train.evaluate_generation(oracle,data,tok,'cpu',12,False,stats=stats) == int(not wrong)
        assert stats['pos_n'] == 12*len(data[0]['answer'])
        assert stats['pos_hit'] == (0 if wrong else stats['pos_n'])
    # Even corrupt teacher-forced answer inputs cannot change this input-only lookup.
    clean = Oracle(tok)(batch['input_ids'])
    corrupted = batch['input_ids'].clone(); corrupted[batch['answer_mask']] = tok.stoi['!']
    exact(clean,Oracle(tok)(corrupted))


@pytest.mark.parametrize('mode',MODES[1:])
def test_ordinary_per_token_objective_and_gradients(cfg,mode):
    train.load_torch()
    c=replace(cfg,mkvt_tokenization=mode); tok=Tokenizer(c)
    batch=collate_examples([NeedleDataset(c,'train',tok)[i] for i in range(2)],tok.pad_id)
    ids,mask=batch['input_ids'],batch['answer_mask']
    torch.manual_seed(3)
    logits=torch.randn(*ids.shape,tok.vocab_size,dtype=torch.float64,requires_grad=True)
    answer=train.causal_answer_loss(logits,ids,mask)
    actual=train.vt_training_loss(answer,logits,ids,mask,tok.pad_id,1,1)
    nll=-logits[:,:-1].log_softmax(-1).gather(-1,ids[:,1:,None]).squeeze(-1)
    expected=nll[mask[:,1:]].mean()+nll[~mask[:,1:]].mean()
    direct=F.cross_entropy(logits[:,:-1][mask[:,1:]],ids[:,1:][mask[:,1:]])+F.cross_entropy(
        logits[:,:-1][~mask[:,1:]],ids[:,1:][~mask[:,1:]])
    exact(actual,direct)
    # Independent log-softmax/gather uses a different reduction from CE.
    torch.testing.assert_close(actual,expected,rtol=1e-14,atol=1e-14)
    torch.testing.assert_close(torch.autograd.grad(actual,logits)[0],
                               torch.autograd.grad(expected,logits)[0],rtol=1e-14,atol=1e-14)


@pytest.mark.parametrize('mode',MODES[1:])
def test_exact_training_resume_and_legacy_identity_rejection(tmp_path,mode):
    data=short_task(tmp_path)+' --mkvt-tokenization '+mode
    extra='--dropout .1 --grad-checkpoint --lr-decay cosine --lr-min-frac .1'
    full=run(ROOT,PREFIX,data,extra,tmp_path/'full',stop=11)
    run(ROOT,PREFIX,data,extra,tmp_path/'resumed',stop=5)
    run(ROOT,PREFIX,data,extra,tmp_path/'resumed',stop=9)
    resumed=run(ROOT,PREFIX,data,extra,tmp_path/'resumed',stop=11)
    exact(scientific_state(full),scientific_state(resumed))
    # All arms have identical tensor shapes; the identity guard must still reject a switch.
    different='atomic_keys' if mode=='characters' else 'characters'
    with pytest.raises(AssertionError,match='tokenization differs'):
        run(ROOT,PREFIX,data+' --mkvt-tokenization '+different,extra,tmp_path/'resumed',stop=11)


@pytest.mark.parametrize('trainer',['tx'],indirect=True)
@pytest.mark.parametrize('mode',MODES[1:])
def test_metrics_durable_before_upload_and_final_generation(trainer,tmp_path,mode):
    _,launch,cloud,dest=trainer
    flags=shlex.split(short_task(tmp_path)+' --mkvt-tokenization '+mode)
    with pytest.raises(SystemExit) as exc:
        launch(*flags,'--exit-after-epoch','5')
    assert exc.value.code==75
    launch(*flags)
    ck=torch.load(dest/'check.resume.pt',weights_only=False)
    assert ck['done'] and cloud.rows==ck['wandb_history']['rows']
    assert [r['epoch'] for r in cloud.rows if 'epoch' in r]==list(range(1,12))
    assert all('val_target/exact' in r for r in cloud.rows if 'epoch' in r)
    assert any('final/generation_exact' in r for r in cloud.rows)


def test_reject_unsupported_protocols_and_loads(cfg,monkeypatch):
    for changes in ({'task':'mqar'},{'chain_length':2},{'trigger_token':'b'},
                    {'key_length':2},{'value_length':1},{'alias_query':'value'},
                    {'query_predictability':.5},{'mkvt_tokenization':'unknown'}):
        with pytest.raises(ValueError): Tokenizer(replace(cfg,**changes))
    for changes in ({'num_pairs':33,'num_triggered':33},{'num_triggered':0},
                    {'num_pairs':101},{'context_length':64}):
        c=replace(cfg,**changes)
        with pytest.raises(ValueError): NeedleDataset(c,'train',Tokenizer(c))[0]
    from experiments.token_train import parse_args
    monkeypatch.setattr(sys,'argv',['train','--mkvt-tokenization','atomic_both'])
    with pytest.raises(ValueError,match='SSA support'): parse_args()


def test_equal_current_scale_initialization_and_parameter_counts(cfg):
    # Allocate one model at a time; hash every tensor instead of retaining four large models.
    import hashlib
    fingerprints=[]
    for mode in MODES:
        tok=Tokenizer(replace(cfg,mkvt_tokenization=mode))
        torch.manual_seed(2)
        model=TransformerLM(TransformerConfig(tok.vocab_size,2048,6,512,8,1376,.1))
        assert sum(p.numel() for p in model.parameters())==(19028992 if mode=='legacy' else 19506176)
        digest=hashlib.sha256()
        for p in model.parameters(): digest.update(p.detach().numpy().tobytes())
        if mode!='legacy': fingerprints.append(digest.hexdigest())
        del model
    assert len(set(fingerprints))==1


@pytest.mark.parametrize('mode',MODES[1:])
def test_current_scale_backward_checkpoint_equivalence_and_causality(cfg,mode):
    """Full 19.5M model, 1024 tokens, one CPU thread and one example at a time."""
    import torch.utils.checkpoint
    torch.set_num_threads(1); train.load_torch(); torch.manual_seed(2)
    c=replace(cfg,mkvt_tokenization=mode,num_triggered=16)
    tok=Tokenizer(c); sample=NeedleDataset(c,'train',tok)[0]
    ids,mask=sample['input_ids'][None],sample['answer_mask'][None]
    model=TransformerLM(TransformerConfig(tok.vocab_size,2048,6,512,8,1376,.1))
    rng=torch.get_rng_state()
    def backward(checkpoint):
        logits=model(ids,grad_checkpoint=checkpoint)
        loss=train.vt_training_loss(train.causal_answer_loss(logits,ids,mask),logits,ids,mask,0,1)
        loss.backward()
        return logits.detach(),loss.detach()
    expected=backward(False)
    grads={n:p.grad.clone() for n,p in model.named_parameters()}
    after=torch.get_rng_state()
    model.zero_grad(set_to_none=True); torch.set_rng_state(rng)
    exact(expected,backward(True)); exact(after,torch.get_rng_state())
    exact(grads,{n:p.grad for n,p in model.named_parameters()})
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    before=model.tok_emb.weight.detach().clone()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1)
    torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01).step()
    assert not torch.equal(before,model.tok_emb.weight)
    model.eval()
    with torch.no_grad():
        clean=model(ids)
        corrupted=ids.clone(); corrupted[mask]=tok.stoi['!']
        altered=model(corrupted)
    assert torch.isfinite(clean).all()
    exact(clean[:,:sample['answer_start']],altered[:,:sample['answer_start']])
