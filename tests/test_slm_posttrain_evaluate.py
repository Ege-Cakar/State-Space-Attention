"""Post-training evaluations enforce their declared limits and durable identity."""
import json
import os

import pytest
import torch

from needle_task.slm import evaluate
from needle_task.slm.config import fingerprint
from needle_task.slm.data import ExampleCorpus, TokenCorpus, file_hash, write_corpus
from needle_task.slm.models import make_model
from needle_task.slm.prepare import prepare_supervised_jsonl
from test_slm_models import tiny


def inputs(root):
    source = root/'rows.jsonl'
    source.write_text(json.dumps(dict(id='q',task='mqar',input_ids=list(range(1,9)),
        labels=[-100]*7+[8],query_indices=[7]))+'\n')
    data = root/'data'
    prepare_supervised_jsonl(source,data,format='tokens',tokenizer_name='symbols',
                            tokenizer_revision='v1',split='test',vocab_size=32)
    cfg = tiny('ssa'); cfg['reader']['max_seq_len'] = 4
    path = root/'latest.pt'
    payload = dict(config=dict(model=cfg,precision='float32'),model=make_model(cfg).state_dict(),
        step=1,tokens=8,identity='checkpoint-A',provenance=dict(source={'commit':'training-source'}))
    torch.save(payload,path)
    return path,data,payload


@pytest.mark.parametrize('limit',[0,4])
def test_mqar_rejects_invalid_or_exceeded_context_limit(tmp_path,limit):
    path,data,_ = inputs(tmp_path)
    model,_ = evaluate.load_checkpoint_model(path)
    with pytest.raises(ValueError,match='context'):
        evaluate.evaluate_prepared(model,data,metric='mqar_query_accuracy',max_new_tokens=1,
            context_limit=limit,device='cpu',generation_length='fixed')


@pytest.mark.parametrize('replace_during_load',[False,True])
def test_report_hash_stays_bound_to_loaded_checkpoint(tmp_path,monkeypatch,replace_during_load):
    path,_,payload = inputs(tmp_path)
    digest = file_hash(path)
    payload.update(identity='checkpoint-B',step=2)
    replacement = tmp_path/'replacement.pt'; torch.save(payload,replacement)
    if replace_during_load:
        original_load = torch.load
        def replace_after_read(*args,**kwargs):
            loaded = original_load(*args,**kwargs)
            os.replace(replacement,path)
            return loaded
        monkeypatch.setattr(torch,'load',replace_after_read)
    model,checkpoint = evaluate.load_checkpoint_model(path)
    if not replace_during_load:
        os.replace(replacement,path)
    report = evaluate.checkpoint_report(path,checkpoint,model)
    assert report['identity'] == 'checkpoint-A' and report['step'] == 1
    assert report['sha256'] == digest != file_hash(path)


def test_cli_records_protocol_evaluator_and_nonoverwriting_output(tmp_path,monkeypatch,capsys):
    path,data,_ = inputs(tmp_path)
    output = tmp_path/'evaluation.json'
    from needle_task.slm import train
    monkeypatch.setattr(train,'source_identity',lambda: dict(commit='evaluation-source',packages={'torch':'fixture'}))
    args = ['task','--checkpoint',str(path),'--data',str(data),'--metric','mqar_query_accuracy',
        '--max-new-tokens','3','--context-limit','8','--generation-length','fixed',
        '--no-skip-special-tokens','--device','cpu','--output',str(output)]
    evaluate.main(args)
    result = json.loads(capsys.readouterr().out)
    assert json.loads(output.read_text()) == result
    assert result['protocol'] == dict(max_new_tokens=3,context_limit=8,
        generation_length='fixed',skip_special_tokens=False)
    assert result['evaluator']['commit'] == 'evaluation-source'
    assert result['evaluator']['packages'] == {'torch':'fixture'}
    assert result['checkpoint']['source']['commit'] == 'training-source'
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate.main(args)
    assert output.read_bytes() == original
    evaluate.main(args[:-2])  # stdout remains usable without --output.
    assert json.loads(capsys.readouterr().out) == result
    output.unlink()
    original_evaluate = evaluate.evaluate_prepared
    def concurrent_writer(*args,**kwargs):
        evaluated = original_evaluate(*args,**kwargs)
        output.write_text('concurrent result')
        return evaluated
    monkeypatch.setattr(evaluate,'evaluate_prepared',concurrent_writer)
    with pytest.raises(FileExistsError):
        evaluate.main(args)
    assert output.read_text() == 'concurrent result'


@pytest.mark.parametrize('kind',['task','loss'])
@pytest.mark.parametrize('mismatch',[None,'config','step','data'])
def test_cli_runtime_identity_guards_precede_scoring_and_publication(tmp_path,monkeypatch,kind,mismatch):
    path,data,payload = inputs(tmp_path)
    if kind == 'loss':
        data = tmp_path/'language'
        write_corpus(data,[list(range(8))],vocab_size=32,provenance={'split':'test'})
        identity = TokenCorpus(data,verify=True).identity
        args = ['loss','--corpus',str(data),'--batch-rows','1','--context','8']
    else:
        identity = ExampleCorpus(data,verify=True).identity
        args = ['task','--data',str(data),'--metric','mqar_query_accuracy',
                '--max-new-tokens','1','--context-limit','8','--generation-length','fixed']
    output = tmp_path/'guarded.json'
    args += ['--checkpoint',str(path),'--device','cpu','--output',str(output),
        '--expected-config-identity','wrong' if mismatch=='config' else fingerprint(payload['config']),
        '--expected-step','2' if mismatch=='step' else '1',
        '--expected-data-identity','wrong' if mismatch=='data' else identity]
    if mismatch:
        def forbidden(*args,**kwargs):
            raise AssertionError('Mismatched input reached model scoring')
        monkeypatch.setattr(evaluate,'_forward',forbidden)
        with pytest.raises(ValueError,match={'config':'config','step':'step','data':'data'}[mismatch]):
            evaluate.main(args)
        assert not output.exists()
    else:
        evaluate.main(args)
        result = json.loads(output.read_text())
        assert result['checkpoint']['step'] == 1
        assert result['data_identity' if kind=='task' else 'corpus_identity'] == identity


@pytest.mark.parametrize('mismatch',[None,'parent','training_corpus'])
def test_same_config_checkpoint_swap_rejects_wrong_lineage(tmp_path,monkeypatch,mismatch):
    path,data,payload = inputs(tmp_path)
    payload['provenance'].update(parent={'sha256':'wrong' if mismatch=='parent' else 'a'*64},
        corpus='wrong' if mismatch=='training_corpus' else 'planned-training-corpus')
    torch.save(payload,path)
    output = tmp_path/'lineage.json'
    args = ['task','--checkpoint',str(path),'--data',str(data),'--metric','mqar_query_accuracy',
        '--max-new-tokens','1','--context-limit','8','--generation-length','fixed',
        '--device','cpu','--output',str(output),'--expected-config-identity',fingerprint(payload['config']),
        '--expected-step','1','--expected-data-identity',ExampleCorpus(data).identity,
        '--expected-parent-sha256','a'*64,
        '--expected-training-corpus-identity','planned-training-corpus']
    if mismatch:
        def forbidden(*args,**kwargs):
            raise AssertionError('Wrong checkpoint lineage reached model scoring')
        monkeypatch.setattr(evaluate,'_forward',forbidden)
        with pytest.raises(ValueError,match='parent' if mismatch=='parent' else 'training corpus'):
            evaluate.main(args)
        assert not output.exists()
    else:
        evaluate.main(args)
        assert output.exists()
