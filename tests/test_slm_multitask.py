"""Joint fine-tuning validates task coverage and retains exact training/resume semantics."""
import copy
import json

import pytest
import torch

from needle_task.slm.data import file_hash, write_corpus
from needle_task.slm.prepare import _write_supervised
from needle_task.slm.train import train, validate_run
from test_slm_train import run_config, ssa_policy


def config(root, architecture='transformer'):
    cfg = run_config(root, architecture)
    cfg.update(stage='finetune', family='multitask', total_tokens=None, max_steps=5,
               context=16, global_batch_tokens=32, protocol={'tasks': ['alpha', 'beta']})
    if architecture == 'ssa':
        from experiments.token_train import parse_args
        cfg['ssa_training'] = ssa_policy()
        recovery = vars(parse_args([]))
        recovery.update(recovery_defer=2, recovery_warmup=0, recovery_liveness_epochs=0,
                        trigger_mode='rank', recovery_frac=.5, search_rows=4,
                        recovery_weight=1., detach_scorer_emb=False)
        cfg['ssa_training']['recovery'] = recovery
    return cfg


def corpus(path, metadata=({'task': 'alpha'}, {'task': 'beta'})):
    examples = [dict(input_ids=list(range(10)), labels=[-100]*8+[8, 9]),
                dict(input_ids=list(range(13)), labels=[-100]*8+list(range(8, 13)))]
    return _write_supervised(path, zip(examples, metadata), vocab_size=32,
                             provenance={'fixture': True})


@pytest.mark.parametrize('tasks', [None, [], ['alpha'], ['alpha', 'alpha'],
                                  ['alpha', ''], ['alpha', '  '], ['alpha', 1], 'alpha,beta'])
def test_multitask_requires_explicit_unique_task_names(tmp_path, tasks):
    cfg = config(tmp_path); cfg['protocol'] = {'tasks': tasks}
    with pytest.raises(ValueError, match='task'):
        validate_run(cfg)


def test_multitask_rejects_pretraining(tmp_path):
    cfg = config(tmp_path); cfg.update(stage='pretrain', max_steps=None, total_tokens=100)
    with pytest.raises(ValueError, match='fine-tuning'):
        validate_run(cfg)


@pytest.mark.parametrize('metadata', [({'task': 'alpha'}, {'task': 'alpha'}),
    ({'task': 'alpha'}, {'task': 'gamma'}), ({'task': 'alpha'}, {}),
    ({'task': 'alpha'}, {'task': ['beta']}), ({'task': 'alpha'}, None)])
def test_multitask_rejects_wrong_coverage_before_loading_parent(tmp_path, metadata):
    cfg = config(tmp_path); corpus(cfg['data'], metadata)
    with pytest.raises(ValueError, match='task|object'):
        train(cfg, tmp_path/'run', device='cpu', init_checkpoint=tmp_path/'absent.pt')
    assert not (tmp_path/'run').exists()


def test_multitask_checks_record_hash_before_loading_parent(tmp_path):
    cfg = config(tmp_path); corpus(cfg['data'])
    records = tmp_path/'data/records.jsonl'
    records.write_text(records.read_text().replace('alpha', 'gamma'))
    with pytest.raises(ValueError, match='hash'):
        train(cfg, tmp_path/'run', device='cpu', init_checkpoint=tmp_path/'absent.pt')


def equal_state(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_state(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_state(x, y)
    else:
        assert a == b


@pytest.mark.parametrize('architecture', ['transformer', 'ssa'])
@pytest.mark.parametrize('reduction', ['global_supervised_token_mean', 'global_example_mean'])
def test_multitask_updates_both_examples_and_resumes_exactly(tmp_path, architecture, reduction):
    cfg = config(tmp_path, architecture); corpus(cfg['data'])
    cfg['protocol']['loss_reduction'] = reduction
    pre = copy.deepcopy(cfg)
    pre.update(stage='pretrain', family='language', total_tokens=100, max_steps=None,
               data=str(tmp_path/'language'), protocol={'fixture': True})
    write_corpus(pre['data'], [list(range(32))*4], vocab_size=32, provenance={})
    initial = train(pre, tmp_path/'pre', device='cpu')
    parent = tmp_path/'pre/latest.pt'
    full = train(cfg, tmp_path/'full', device='cpu', init_checkpoint=parent)
    cut = train(cfg, tmp_path/'cut', device='cpu', init_checkpoint=parent, stop_after=3)
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert full['examples'] == 10 and full['step'] == 5
    assert [row['targets'] for row in full['history']] == [7]*5
    assert [row['phase'] for row in full['history']] == ['soft', 'soft', 'hard', 'hard', 'hard']
    assert full['provenance']['parent']['sha256'] == file_hash(parent)
    assert any(not torch.equal(v, full['model'][k]) for k, v in initial['model'].items())
    if architecture == 'ssa':
        assert cut['rank_states'][0]['recovery_buffer']
    equal_state(full['model'], resumed['model'])
    equal_state(full['optimizer'], resumed['optimizer'])
    assert full['history'] == resumed['history']


@pytest.mark.parametrize('guard', ['expected_config_identity', 'expected_corpus_identity'])
def test_plan_identity_mismatch_fails_before_output(tmp_path, guard):
    cfg = run_config(tmp_path)
    write_corpus(cfg['data'], [list(range(32))*2], vocab_size=32, provenance={})
    with pytest.raises(ValueError, match='identity'):
        train(cfg, tmp_path/'run', device='cpu', **{guard: 'wrong'})
    assert not (tmp_path/'run').exists()


def test_parent_guard_requires_init_or_resume(tmp_path):
    with pytest.raises(ValueError, match='initialization|resume'):
        train(run_config(tmp_path), tmp_path/'run', device='cpu', expected_parent_sha256='wrong')


def parent_fixture(tmp_path):
    pre = run_config(tmp_path)
    write_corpus(pre['data'], [list(range(32))*2], vocab_size=32, provenance={})
    initial = train(pre, tmp_path/'pre', device='cpu')
    cfg = config(tmp_path); cfg['data'] = str(tmp_path/'tasks'); corpus(cfg['data'])
    return cfg, tmp_path/'pre/latest.pt', initial


def test_parent_identity_checks_init_and_resume(tmp_path):
    cfg, parent, _ = parent_fixture(tmp_path)
    digest = file_hash(parent)
    with pytest.raises(ValueError, match='SHA256'):
        train(cfg, tmp_path/'bad', device='cpu', init_checkpoint=parent,
              expected_parent_sha256='wrong')
    assert not (tmp_path/'bad').exists()
    train(cfg, tmp_path/'run', device='cpu', init_checkpoint=parent,
          expected_parent_sha256=digest, stop_after=2)
    before = file_hash(tmp_path/'run/latest.pt')
    with pytest.raises(ValueError, match='SHA256'):
        train(cfg, tmp_path/'run', device='cpu', resume=True, expected_parent_sha256='wrong')
    assert file_hash(tmp_path/'run/latest.pt') == before
    resumed = train(cfg, tmp_path/'run', device='cpu', resume=True, expected_parent_sha256=digest)
    assert resumed['step'] == 5 and resumed['provenance']['parent']['sha256'] == digest


def test_parent_digest_and_weights_share_open_file_on_replacement(tmp_path, monkeypatch):
    cfg, parent, initial = parent_fixture(tmp_path)
    digest = file_hash(parent)
    replacement = tmp_path/'replacement.pt'
    changed = copy.deepcopy(initial); changed['step'] = 999
    torch.save(changed, replacement)
    original = torch.load
    def replacing_load(source, *args, **kwargs):
        if getattr(source, 'name', None) == str(parent):
            replacement.replace(parent)
        return original(source, *args, **kwargs)
    monkeypatch.setattr(torch, 'load', replacing_load)
    result = train(cfg, tmp_path/'run', device='cpu', init_checkpoint=parent,
                   expected_parent_sha256=digest, stop_after=1)
    assert file_hash(parent) != digest
    assert result['provenance']['parent']['sha256'] == digest
    assert result['provenance']['parent']['step'] == initial['step']


def test_explicit_single_ruler_task_trains_and_checks_coverage(tmp_path):
    cfg, parent, _ = parent_fixture(tmp_path)
    cfg.update(family='ruler', protocol={'tasks': ['vt']}, data=str(tmp_path/'ruler'))
    corpus(cfg['data'], ({'task': 'vt'}, {'task': 'vt'}))
    result = train(cfg, tmp_path/'run', device='cpu', init_checkpoint=parent)
    assert result['step'] == 5 and result['history'][-1]['targets'] == 7
    cfg['protocol']['tasks'] = ['vt', 'cwe']
    with pytest.raises(ValueError, match='coverage|RULER'):
        train(cfg, tmp_path/'missing', device='cpu', init_checkpoint=parent)
    cfg['protocol']['tasks'] = ['not-ruler']
    with pytest.raises(ValueError, match='RULER'):
        validate_run(cfg)


def test_train_cli_accepts_explicit_argv_and_identity_guards(tmp_path):
    from needle_task.slm.config import fingerprint
    from needle_task.slm.data import TokenCorpus
    from needle_task.slm.train import main
    cfg = run_config(tmp_path)
    write_corpus(cfg['data'], [list(range(32))*2], vocab_size=32, provenance={})
    path = tmp_path/'config.json'; path.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit) as error:
        main(['--config', str(path), '--output', str(tmp_path/'run'), '--device', 'cpu',
              '--expected-config-identity', fingerprint(cfg), '--expected-corpus-identity',
              TokenCorpus(cfg['data']).identity, '--stop-after', '1'])
    assert error.value.code == 75
