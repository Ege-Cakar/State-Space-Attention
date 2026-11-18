import copy
import json
from pathlib import Path
import sys
import pytest
import torch

HERE=Path(__file__).parents[1]
sys.path.insert(0,str(HERE))
from needle_task.slm import evaluate as ev
from needle_task.slm.eval_journal import EvaluationJournal
from needle_task.slm.prepare import _write_supervised as native_write


def _write_supervised(path,rows,**kwargs):
    return native_write(path,[(dict(input_ids=r['input_ids'],labels=r['labels']),
        {k:v for k,v in r.items() if k not in ('input_ids','labels')}) for r in rows],**kwargs)


class NextToken(torch.nn.Module):
    def __init__(self,fail_after=None):
        super().__init__();self.calls=0;self.fail_after=fail_after

    def forward(self,ids,**kwargs):
        if self.fail_after is not None and self.calls>=self.fail_after:raise RuntimeError('interrupted')
        self.calls+=1
        return torch.nn.functional.one_hot((ids+1)%16,16).float()*20


class Tokenizer:
    def decode(self,ids,**kwargs):return ' '.join(map(str,ids))


@pytest.mark.parametrize('metric',['mkvt_answer_exact','khop_whole_sequence_exact','mqar_query_accuracy','ruler_string_match_all'])
def test_resumed_predictions_and_scores_equal_uninterrupted(tmp_path,metric):
    rows=[dict(task='khop',input_ids=[i,i+1,i+2,i+3],labels=[-100,-100,i+2,i+3],
               prompt_length=2,query_indices=[2,3],outputs=[str(i+2),str(i+3)]) for i in (1,3,5)]
    corpus=tmp_path/'corpus';_write_supervised(corpus,rows,vocab_size=16,provenance={})
    args=dict(metric=metric,max_new_tokens=2,context_limit=8,device='cpu',tokenizer=Tokenizer(),
              generation_length='reference_length' if metric in ev.EXACT_METRICS else 'fixed',skip_special_tokens=True)
    baseline=ev.evaluate_prepared(NextToken(),corpus,**args)
    journal=tmp_path/'progress.jsonl';identity={'checkpoint':'fixed','data':'fixed','protocol':args['metric']}
    first=NextToken(fail_after=1 if metric=='mqar_query_accuracy' else 2)
    with EvaluationJournal(journal,identity,3) as j:
        with pytest.raises(RuntimeError,match='interrupted'):ev.evaluate_prepared(first,corpus,**args,journal=j)
        assert len(j.records)==1
    second=NextToken()
    with EvaluationJournal(journal,identity,3) as j:
        result=ev.evaluate_prepared(second,corpus,**args,journal=j)
        assert len(j.records)==3 and result==baseline
    assert second.calls==(2 if metric=='mqar_query_accuracy' else 4)
    assert first.training and second.training
    # Re-scoring an entirely committed journal performs no model calls.
    with EvaluationJournal(journal,identity,3) as j:
        assert ev.evaluate_prepared(NextToken(fail_after=0),corpus,**args,journal=j)==baseline


def test_resume_rejects_reference_or_row_corruption(tmp_path):
    corpus=tmp_path/'corpus';_write_supervised(corpus,[dict(task='khop',input_ids=[1,2,3],labels=[-100,-100,3],prompt_length=2)],vocab_size=16,provenance={})
    args=dict(metric='khop_whole_sequence_exact',max_new_tokens=1,context_limit=8,device='cpu',generation_length='reference_length')
    with EvaluationJournal(tmp_path/'progress.jsonl',{'run':'fixed'},1) as j:
        j.append(dict(index=0,prediction=[3],reference=[7],query_indices=None))
        with pytest.raises(ValueError,match='reference'):ev.evaluate_prepared(NextToken(),corpus,**args,journal=j)


def test_cached_dispatch_and_strategy_label(tmp_path):
    from needle_task.slm.models import LocalLM
    from dataclasses import asdict
    from needle_task.transformer import TransformerConfig
    torch.manual_seed(2)
    model=LocalLM(dict(architecture='transformer',reader=asdict(TransformerConfig(vocab_size=16,max_seq_len=24,n_layers=2,d_model=16,n_heads=2,d_ff=24,dropout=.1))))
    corpus=tmp_path/'corpus';_write_supervised(corpus,[dict(task='khop',input_ids=[1,2,3,4],labels=[-100,-100,3,4],prompt_length=2)],vocab_size=16,provenance={})
    args=dict(metric='khop_whole_sequence_exact',max_new_tokens=2,context_limit=24,device='cpu',generation_length='reference_length')
    reference=ev.evaluate_prepared(model,corpus,**args,generation_strategy='full_prefix_recompute')
    automatic=ev.evaluate_prepared(model,corpus,**args)
    assert automatic['score']==reference['score'] and automatic['protocol']==reference['protocol']
    assert automatic['generation_strategy']=='full_prefix_recompute'
    with pytest.raises(ValueError):  # 'cached' stays callable only for the Oct 13 parity probes
        ev.evaluate_prepared(model,corpus,**args,generation_strategy='cached_fixed_slots')


def test_language_resume_keeps_exact_sum_and_skips_completed_batches(tmp_path):
    from needle_task.slm.data import TokenCorpus,write_corpus
    write_corpus(tmp_path/'lm',[list(range(16))*3],vocab_size=16,provenance={})
    corpus=TokenCorpus(tmp_path/'lm');args=dict(batch_rows=1,context=8,device='cpu')
    baseline=ev.heldout_nll(NextToken(),corpus,**args)
    with EvaluationJournal(tmp_path/'lm.jsonl',{'run':'fixed-lm'},6) as j:
        with pytest.raises(RuntimeError,match='interrupted'):ev.heldout_nll(NextToken(fail_after=2),corpus,**args,journal=j)
        assert len(j.records)==2
    model=NextToken()
    with EvaluationJournal(tmp_path/'lm.jsonl',{'run':'fixed-lm'},6) as j:
        assert ev.heldout_nll(model,corpus,**args,journal=j)==baseline
    assert model.calls==4


@pytest.mark.parametrize('drift',['protocol','checkpoint','runtime','policy','data','device_name','numerics'])
def test_cli_resume_pins_identity_and_skips_durable_examples(tmp_path,monkeypatch,capsys,drift):
    from dataclasses import asdict
    from needle_task.slm import train
    from needle_task.slm.models import LocalLM
    from needle_task.transformer import TransformerConfig
    cfg=dict(architecture='transformer',reader=asdict(TransformerConfig(
        vocab_size=16,max_seq_len=8,n_layers=1,d_model=8,n_heads=2,d_ff=16)))
    path=tmp_path/'checkpoint.pt'
    torch.save(dict(config=dict(model=cfg,precision='float32'),model=LocalLM(cfg).state_dict(),
        step=1,tokens=12,identity='fixture',provenance={}),path)
    original_checkpoint=path.read_bytes()
    data=tmp_path/'data'
    _write_supervised(data,[dict(task='mqar',input_ids=[i,i+1,i+2],labels=[-100,-100,i+2],
        query_indices=[2]) for i in (1,3,5)],vocab_size=16,provenance={})
    output=tmp_path/'result.json'
    args=['task','--checkpoint',str(path),'--data',str(data),'--metric','mqar_query_accuracy',
          '--max-new-tokens','1','--context-limit','8','--generation-length','fixed',
          '--device','cpu','--output',str(output)]
    monkeypatch.setattr(train,'source_identity',lambda:dict(commit='fixture'))
    runtime = ev.evaluation_runtime
    forward=ev._forward;calls=[]
    def interrupted(*a,**kw):
        if calls:raise RuntimeError('preempted')
        calls.append(1);return forward(*a,**kw)
    monkeypatch.setattr(ev,'_forward',interrupted)
    with pytest.raises(RuntimeError,match='preempted'):ev.main(args)
    progress=Path(str(output)+'.journal.jsonl.progress.json')
    assert json.loads(progress.read_text())['completed']==1 and not output.exists()
    journal_path = Path(str(output)+'.journal.jsonl')
    committed = journal_path.read_bytes(), progress.read_bytes()
    changed=list(args)
    if drift=='protocol':changed[changed.index('--max-new-tokens')+1]='2'
    elif drift=='runtime':monkeypatch.setattr(train,'source_identity',lambda:dict(commit='changed'))
    elif drift in ('device_name', 'numerics'):
        def changed_runtime(*a):
            settings = runtime(*a)
            if drift == 'device_name':
                settings['device_name'] = 'NVIDIA H200'
            else:
                settings['cuda_matmul']['allow_tf32'] = not settings['cuda_matmul']['allow_tf32']
            return settings
        monkeypatch.setattr(ev, 'evaluation_runtime', changed_runtime)
    elif drift=='policy':changed += ['--generation-strategy','full_prefix_recompute']
    elif drift=='data':
        replacement = tmp_path/'replacement'
        _write_supervised(replacement,[dict(task='mqar',input_ids=[i,i+1,i+2],
            labels=[-100,-100,i+2],query_indices=[2]) for i in (2,4,6)],
            vocab_size=16,provenance={})
        changed[changed.index('--data')+1] = str(replacement)
    else:
        cp=torch.load(path,weights_only=False);cp['step']=2;torch.save(cp,path)
    with pytest.raises(ValueError,match='identity'):ev.main(changed)
    assert (journal_path.read_bytes(), progress.read_bytes()) == committed
    assert not output.exists()
    monkeypatch.setattr(ev, 'evaluation_runtime', runtime)
    path.write_bytes(original_checkpoint)
    monkeypatch.setattr(train,'source_identity',lambda:dict(commit='fixture'))
    calls.clear()
    def counted(*a,**kw):calls.append(1);return forward(*a,**kw)
    monkeypatch.setattr(ev,'_forward',counted)
    ev.main(args);resumed=json.loads(capsys.readouterr().out)
    assert len(calls)==2 and json.loads(progress.read_text())['complete']
    ev.main(args[:-2]);fresh=json.loads(capsys.readouterr().out)
    assert resumed==fresh and len(calls)==5
    assert resumed['runtime'] == runtime('cpu', 'float32')


def test_verified_ssa_dispatch_resume_preserves_all_generated_tokens(tmp_path,monkeypatch):
    from test_slm_cached_decode import model
    from needle_task.slm import cached_decode
    m=model(bias=True,kv='bfloat16',window=1)
    rows=[dict(task='khop',input_ids=list(range(1,n+1))+[0]*13,
               labels=[-100]*n+[0]*13,prompt_length=n) for n in (7,8,9)]
    data=tmp_path/'data';_write_supervised(data,rows,vocab_size=31,provenance={})
    args=dict(metric='khop_whole_sequence_exact',max_new_tokens=13,context_limit=32,
              device='cpu',generation_length='reference_length')
    with EvaluationJournal(tmp_path/'reference.jsonl',{'decoder':'reference'},3) as j:
        baseline=ev.evaluate_prepared(m,data,**args,generation_strategy='full_prefix_recompute',journal=j)
        reference=[r['prediction'] for r in j.records]
    original=cached_decode.verified_cached_greedy_generate;calls=[]
    def interrupted(*a,**kw):
        if calls:raise RuntimeError('preempted')
        calls.append(1);return original(*a,**kw)
    monkeypatch.setattr(cached_decode,'verified_cached_greedy_generate',interrupted)
    with EvaluationJournal(tmp_path/'cached.jsonl',{'decoder':'verified'},3) as j:
        with pytest.raises(RuntimeError,match='preempted'):
            ev.evaluate_prepared(m,data,**args,generation_strategy='cached_verified',journal=j)
        assert len(j.records)==1
    monkeypatch.setattr(cached_decode,'verified_cached_greedy_generate',original)
    with EvaluationJournal(tmp_path/'cached.jsonl',{'decoder':'verified'},3) as j:
        result=ev.evaluate_prepared(m,data,**args,generation_strategy='cached_verified',journal=j)
        assert [r['prediction'] for r in j.records]==reference
        assert result['score']==baseline['score'] and result['generation_strategy']=='cached_verified'


def test_auto_policy_and_explicit_fail_closed():
    from dataclasses import replace
    from test_slm_cached_decode import model
    resolve = getattr(ev, 'resolve_generation_strategy', None)
    assert callable(resolve), 'Evaluation needs an explicit automatic strategy resolver'
    m = model()
    assert resolve(m, 'mkvt_answer_exact') == 'cached_verified'
    assert resolve(m, 'mqar_query_accuracy') == 'teacher_forced_next_token'
    assert resolve(model('transformer'), 'mkvt_answer_exact') == 'full_prefix_recompute'
    assert resolve(NextToken(), 'mkvt_answer_exact') == 'full_prefix_recompute'
    assert resolve(m, 'mkvt_answer_exact', 'full_prefix_recompute') == 'full_prefix_recompute'
    with pytest.raises(ValueError):
        resolve(m, 'mqar_query_accuracy', 'cached_verified')
    m.reader.cfg = replace(m.reader.cfg, position_mode='reindex')
    assert resolve(m, 'mkvt_answer_exact') == 'full_prefix_recompute'
    with pytest.raises(ValueError):
        resolve(m, 'mkvt_answer_exact', 'cached_verified')


def test_cli_rejects_raw_cached(capsys):
    with pytest.raises(SystemExit):
        ev.main(['task', '--checkpoint', 'unused', '--data', 'unused',
                 '--metric', 'mkvt_answer_exact', '--max-new-tokens', '1',
                 '--context-limit', '8', '--generation-length', 'reference_length',
                 '--device', 'cpu', '--generation-strategy', 'cached'])
    assert 'invalid choice' in capsys.readouterr().err


def test_auto_verified_statistics_survive_resume_and_preserve_modes(tmp_path):
    from test_slm_cached_decode import model
    m = model().train()
    m.scorer.eval()
    modes = [module.training for module in m.modules()]
    data = tmp_path/'data'
    _write_supervised(data, [dict(task='khop', input_ids=[1,2,3,4,5,6],
        labels=[-100,-100,-100,4,5,6], prompt_length=3)], vocab_size=31, provenance={})
    args = dict(metric='khop_whole_sequence_exact', max_new_tokens=3,
                context_limit=12, device='cpu', generation_length='reference_length')
    with EvaluationJournal(tmp_path/'auto.jsonl', {'run':'auto'}, 1) as j:
        result = ev.evaluate_prepared(m, data, **args, journal=j)
    assert [module.training for module in m.modules()] == modes
    assert result['generation_strategy'] == 'cached_verified'
    assert result['generation_policy'] == 'auto'
    assert result['verification']['method'] == 'native_same_padded_shape_argmax'
    assert result['verification']['native_verification_calls'] > 0
    with EvaluationJournal(tmp_path/'auto.jsonl', {'run':'auto'}, 1) as j:
        assert ev.evaluate_prepared(m, data, **args, journal=j) == result


def test_cli_no_progress_creates_only_result(tmp_path, monkeypatch):
    from dataclasses import asdict
    from needle_task.slm import train
    from needle_task.slm.models import LocalLM
    from needle_task.transformer import TransformerConfig
    cfg = dict(architecture='transformer', reader=asdict(TransformerConfig(
        vocab_size=16, max_seq_len=8, n_layers=1, d_model=8, n_heads=2, d_ff=16)))
    checkpoint = tmp_path/'checkpoint.pt'
    torch.save(dict(config=dict(model=cfg, precision='float32'), model=LocalLM(cfg).state_dict(),
                    step=1, tokens=12, identity='fixture', provenance={}), checkpoint)
    data = tmp_path/'data'
    _write_supervised(data, [dict(task='mqar', input_ids=[1,2,3],
        labels=[-100,-100,3], query_indices=[2])], vocab_size=16, provenance={})
    monkeypatch.setattr(train, 'source_identity', lambda: dict(commit='fixture'))
    output = tmp_path/'result.json'
    ev.main(['task', '--checkpoint', str(checkpoint), '--data', str(data),
        '--metric', 'mqar_query_accuracy', '--context-limit', '8',
        '--generation-length', 'fixed', '--device', 'cpu', '--output', str(output),
        '--no-progress'])
    assert output.is_file()
    assert not list(tmp_path.glob('result.json.journal*'))


def test_runtime_records_hardware_and_numerics_without_changing_settings(monkeypatch):
    runtime = getattr(ev, 'evaluation_runtime', None)
    assert callable(runtime), 'Evaluation needs a hardware and numerical runtime identity'
    before = torch.get_float32_matmul_precision()
    cpu = runtime('cpu', 'float32')
    assert cpu['device_name'] is None and cpu['cuda_capability'] is None
    assert cpu['precision'] == 'float32' and cpu['float32_matmul_precision'] == before
    assert cpu['cuda_matmul']['allow_tf32'] == torch.backends.cuda.matmul.allow_tf32
    assert cpu['cudnn']['version'] == torch.backends.cudnn.version()
    assert cpu['sdpa']['flash'] == torch.backends.cuda.flash_sdp_enabled()
    assert cpu['sdpa_math_reduced_precision'] == getattr(torch.backends.cuda,
        'fp16_bf16_reduction_math_sdp_allowed', lambda: None)()
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda device: 'NVIDIA H100')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    h100 = runtime('cuda:0', 'bfloat16')
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda device: 'NVIDIA H200')
    h200 = runtime('cuda:0', 'bfloat16')
    assert h100['cuda_capability'] == h200['cuda_capability'] == [9, 0]
    assert h100['device_name'] != h200['device_name']
    assert torch.get_float32_matmul_precision() == before


@pytest.mark.parametrize('metric', ['cued_recall_exact', 'selective_memory_exact'])
def test_established_exact_aliases_use_verified_generation(tmp_path, metric):
    from test_slm_cached_decode import model
    m = model()
    ids = [1, 2, 3]
    reference = ev.greedy_generate(m, [ids], max_new_tokens=3,
        context_limit=12, device='cpu')['sequences'][0, len(ids):].tolist()
    data = tmp_path/'data'
    _write_supervised(data, [dict(task=metric, input_ids=ids+reference,
        labels=[-100]*len(ids)+reference, prompt_length=len(ids))],
        vocab_size=31, provenance={})
    assert metric in ev.METRICS and metric in ev.EXACT_METRICS
    result = ev.evaluate_prepared(m, data, metric=metric, max_new_tokens=3,
        context_limit=12, device='cpu', generation_length='reference_length')
    assert result['score'] == 1.0 and result['score_scale'] == 'fraction'
    assert result['generation_policy'] == 'auto'
    assert result['generation_strategy'] == 'cached_verified'
    assert result['verification']['native_verification_calls'] > 0
    assert ev.score_predictions(metric, [[1, 2], [3, 4]], [[1, 2], [3, 5]]) == .5
