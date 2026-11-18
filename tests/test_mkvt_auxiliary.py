"""Auxiliary labels, causal information boundaries, actual-scale gradients and durable resume."""
from dataclasses import replace
import math
import re
import shlex

import pytest
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from needle_task import train
from needle_task.data import NeedleDataset, Tokenizer, collate_examples
from needle_task.mkvt_auxiliary import MKVTAuxiliary, source_targets
from needle_task.mkvt_pairing import PairedQueryDataset
from needle_task.transformer import TransformerConfig, TransformerLM
from test_mkvt_query_attention import cfg, one_thread
from test_mkvt_rescue import short_task
from test_training_compatibility import ROOT, exact, run, scientific_state
from test_transformer_cosine import PREFIX
from test_wandb_journal import trainer

ARMS = [(0, 0), (1, 0), (0, .5), (1, .5)]
FLAGS = '--mkvt-auxiliary --mkvt-paired-queries --attention-control norm_softmax --attention-warmup-epochs 3 --dropout .1 --grad-checkpoint --lr-decay cosine --lr-min-frac .03333333333333334'


@pytest.mark.parametrize('length,pairs,eligible', [(128,2,2),(256,4,4),(512,8,4),(512,8,8),
    (1024,16,4),(1024,24,4),(1024,8,8),(1024,16,16)])
def test_source_indices_cover_original_and_paired_stages(cfg, length, pairs, eligible):
    c = replace(cfg, context_length=length, num_pairs=pairs, num_triggered=eligible)
    tok = Tokenizer(c)
    for cls, split in ((NeedleDataset,'val'),(PairedQueryDataset,'train')):
        ds = cls(c, split, tok)
        for epoch in (0, 3):
            if epoch and split == 'train': ds.refresh(epoch)
            items = [ds[i] for i in range(12)]
            batch = collate_examples(items, tok.pad_id)
            before = torch.get_rng_state().clone()
            keys, labels = source_targets(batch, 'a', 'cpu')
            assert torch.equal(before, torch.get_rng_state()) and keys.shape == (12,eligible)
            for i,item in enumerate(items):
                q = item['sequence'][item['answer_start']-4:item['answer_start']-1]
                names = [item['sequence'][p-2:p+1] for p in keys[i].tolist()]
                assert all(n.startswith('a') for n in names) and names[labels[i]] == q
                selected = int(keys[i,labels[i]])
                assert item['sequence'][selected+4:selected+6] == item['answer']
                assert bool((keys[i] < item['answer_start']-1).all())
            # The class labels depend on the query and source names, never the answer suffix.
            altered = {**batch, 'sequences':[s[:a]+'ZZ$' for s,a in zip(batch['sequences'],batch['answer_starts'])]}
            exact((keys,labels), source_targets(altered,'a','cpu'))


def test_padded_source_ce_and_both_gradients_match_independent_reference(cfg):
    tok=Tokenizer(cfg)
    items=[NeedleDataset(replace(cfg,num_pairs=n,num_triggered=n,context_length=256),'val',tok)[i]
           for i,n in enumerate((2,4))]
    batch=collate_examples(items,0);keys,labels=source_targets(batch,'a','cpu')
    heads=MKVTAuxiliary(12,97,8).double()
    h=torch.randn(2,256,12,dtype=torch.float64,requires_grad=True)
    actual,metrics=heads.loss(h,batch,1,.5)
    reference=[]
    for i,item in enumerate(items):
        q=h[i,item['answer_start']-1];valid=keys[i][keys[i]>=0]
        scores=torch.stack([(F.linear(q,heads.query.weight)*F.linear(h[i,p],heads.key.weight)).sum()/math.sqrt(8) for p in valid])
        source=-scores.log_softmax(0)[labels[i]]
        second=-F.linear(q,heads.second.weight).log_softmax(0)[item['input_ids'][item['answer_start']+1]]
        reference.append(source+.5*second)
    expected=torch.stack(reference).mean()
    torch.testing.assert_close(actual,expected,rtol=1e-13,atol=1e-13)
    variables=[h,*heads.parameters()]
    ga=torch.autograd.grad(actual,variables,retain_graph=True);gb=torch.autograd.grad(expected,variables)
    for a,b in zip(ga,gb):torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    for i,item in enumerate(items):
        assert ga[0][i,item['answer_start']-1].norm()>0
        assert ga[0][i,keys[i][keys[i]>=0]].norm()>0
        assert torch.count_nonzero(ga[0][i,item['answer_start']:])==0
    assert set(metrics)=={'source_loss','source_acc','second_loss','second_acc'}


@pytest.mark.parametrize('mode',['standard','norm_softmax'])
def test_actual_19m_auxiliary_checkpoint_gradients_and_no_answer_leak(cfg,mode):
    train.load_torch();torch.manual_seed(0)
    c=replace(cfg,context_length=1024,num_pairs=16,num_triggered=16)
    tok=Tokenizer(c);batch=collate_examples([NeedleDataset(c,'val',tok)[0]],0)
    model=TransformerLM(TransformerConfig(97,2048,6,512,8,1376,.1,attention_mode=mode))
    before=torch.get_rng_state().clone();heads=MKVTAuxiliary(512,97)
    assert torch.equal(before,torch.get_rng_state())
    assert sum(p.numel() for p in model.parameters())==19028992
    assert sum(p.numel() for p in heads.parameters())==180736
    def backward(checkpoint):
        model.zero_grad(set_to_none=True);heads.zero_grad(set_to_none=True);torch.manual_seed(41)
        logits,h=model(batch['input_ids'],grad_checkpoint=checkpoint,return_hidden=True)
        extra,_=heads.loss(h,batch,1,.5)
        loss=train.vt_training_loss(train.causal_answer_loss(logits,batch['input_ids'],batch['answer_mask']),logits,batch['input_ids'],batch['answer_mask'],0,1)+extra
        loss.backward()
        return logits.detach(),loss.detach(),[p.grad.clone() for p in (*model.parameters(),*heads.parameters())]
    exact(backward(False),backward(True))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in heads.parameters())
    model.eval()
    with torch.no_grad():
        logits,h=model(batch['input_ids'],return_hidden=True)
        altered=batch['input_ids'].clone();start=batch['answer_starts'][0]
        altered[:,start]=(altered[:,start]+1)%97  # Change the true first digit in teacher-forced input.
        _,other=model(altered,return_hidden=True)
        exact(h[:,:start],other[:,:start])
        # Gold second digit is fixed; neither auxiliary prediction can use the first digit.
        exact(heads.loss(h,batch,1,.5),heads.loss(other,{**batch,'input_ids':altered},1,.5))
        exact(logits,model(batch['input_ids']))


@pytest.mark.parametrize('source,second',ARMS)
def test_complete_resume_warmup_and_head_updates(tmp_path,source,second):
    data=short_task(tmp_path);flags=FLAGS+f' --mkvt-source-weight {source} --mkvt-second-weight {second}'
    full=run(ROOT,PREFIX,data,flags,tmp_path/'full',stop=11)
    warm=run(ROOT,PREFIX,data,flags,tmp_path/'resume',stop=3)
    run(ROOT,PREFIX,data,flags,tmp_path/'resume',stop=5)
    resumed=run(ROOT,PREFIX,data,flags,tmp_path/'resume',stop=11)
    exact(scientific_state(full),scientific_state(resumed))
    for name,old in warm['auxiliary_state_dict'].items():
        changed=not torch.equal(old,full['auxiliary_state_dict'][name])
        assert changed==bool(second if name.startswith('second.') else source)
    final=run(ROOT,PREFIX,data,flags,tmp_path/'resume',stop=0)
    exact(full['model_state_dict'],final['model_state_dict'])
    exact(full['auxiliary_state_dict'],final['auxiliary_state_dict'])
    assert full['args']['initial_backbone_sha256']==warm['args']['initial_backbone_sha256']


def test_zero_weight_control_is_exactly_the_original_training_recipe(tmp_path):
    data=short_task(tmp_path)
    baseline=run(ROOT,PREFIX,data,FLAGS.replace('--mkvt-auxiliary ',''),tmp_path/'old',stop=11)
    auxiliary=run(ROOT,PREFIX,data,FLAGS,tmp_path/'new',stop=11)
    exact(baseline['model_state_dict'],auxiliary['model_state_dict'])
    exact(baseline['opt_state_dict']['state'],auxiliary['opt_state_dict']['state'])
    exact(baseline['loop'],auxiliary['loop'])


@pytest.mark.parametrize('trainer',['tx'],indirect=True)
def test_auxiliary_metrics_and_heads_are_checkpointed_before_upload(trainer,tmp_path):
    _,launch,cloud,dest=trainer
    flags=shlex.split(short_task(tmp_path)+' '+FLAGS+' --mkvt-source-weight 1 --mkvt-second-weight .5')
    with pytest.raises(SystemExit):launch(*flags,'--exit-after-epoch','5')
    ck=torch.load(dest/'check.resume.pt',weights_only=False)
    assert 'auxiliary_state_dict' in ck
    launch(*flags)
    ck=torch.load(dest/'check.resume.pt',weights_only=False)
    assert ck['done'] and ck['wandb_history']['finished'] and ck['wandb_history']['rows']==cloud.rows
    rows=[r for r in cloud.rows if 'train/stage' in r]
    assert all('train/aux_source_loss' not in r for r in rows[:3])
    assert all('train/aux_source_loss' in r and 'train/aux_second_loss' in r for r in rows[3:])
    assert all('val_target/aux_source_acc' in r and 'val_target/aux_second_acc' in r for r in rows)
    assert all('val_target/exact' in r and 'train/main_loss' in r for r in rows)
