import copy
import json

import pytest
import torch

from needle_task.slm.data import write_corpus, write_examples
from needle_task.slm.train import train, validate_run
from test_slm_models import tiny


def test_distillation_zero_mass_rows_are_independent_of_microbatch():
    from needle_task.slm.train import distillation_loss
    scores = torch.tensor([[[1., 3.]], [[2., 4.]]], requires_grad=True)
    candidates = torch.tensor([[[0, 1]], [[0, 1]]])
    mass = torch.tensor([[0., 0.], [1., 2.]])
    full = distillation_loss(scores, candidates, mass, 1.)
    split = sum(distillation_loss(scores[i:i+1], candidates[i:i+1], mass[i:i+1], 1.) for i in range(2))/2
    torch.testing.assert_close(full, split)
    gradient = torch.autograd.grad(full, scores)[0]
    assert not gradient[0].any() and gradient[1].abs().sum()>0


def run_config(root, architecture='transformer'):
    return dict(model=tiny(architecture), stage='pretrain', family='language', seed=7,
        data=str(root/'data'), context=8, total_tokens=50, max_steps=None,
        global_batch_tokens=16, soft_fraction=.4,
        optimizer=dict(lr=.001, betas=[.9,.95], weight_decay=.01, eps=1e-8,
                       warmup_steps=1, min_lr_ratio=0., clip_norm=1., decay='matrix'),
        precision='float32', micro_batch_size=1, grad_checkpoint=False,
        checkpoint_every=1, retain_checkpoints=False, ssa_training=None,
        data_order='stored', wandb=None, protocol={'fixture': True})


@pytest.mark.parametrize('commit_key', ['base_commit', 'commit', None])  # None: an archive without git
def test_packaged_source_can_train_and_checkpoint(tmp_path, monkeypatch, commit_key):
    import needle_task.slm.train as module
    source = tmp_path/'source'
    for name in ('needle_task/slm/train.py', 'experiments/diagnostics/quest_replay.py'):
        path = source/name; path.parent.mkdir(parents=True, exist_ok=True); path.touch()
    commit = '26a162b019b84dfd0f817083e7edd5eb068d3419' if commit_key else None
    if commit_key:
        (source/'.slm-source.json').write_text(json.dumps({commit_key: commit}))
    monkeypatch.setattr(module, '__file__', str(source/'needle_task/slm/train.py'))
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    checkpoint = train(run_config(tmp_path), tmp_path/'run', device='cpu')
    assert checkpoint['provenance']['source']['commit'] == commit
    assert checkpoint['tokens'] == 50 and checkpoint['step'] == 4


def ssa_policy():
    return dict(tau_min=.05, ghost_decay=0., gain_max=1., support=False,
                support_mode='cumulative', read_ste=True, ste_centered=True,
                detach_scorer_emb=False, sample_temp=1., sample_decay=.99,
                sample_decay_steps=1, recovery=None, distill_weight=1., distill_temp=1.)


def test_interrupted_resume_matches_uninterrupted(tmp_path):
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    cfg = run_config(tmp_path)
    full = train(cfg, tmp_path/'full', device='cpu')
    cut = train(cfg, tmp_path/'cut', device='cpu', stop_after=2)
    assert cut['tokens'] == 20 and cut['step'] == 2
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert resumed['tokens'] == 50 and resumed['step'] == 4
    assert full['history'] == resumed['history']
    for k, v in full['model'].items():
        torch.testing.assert_close(v, resumed['model'][k], rtol=0, atol=0)
    changed = copy.deepcopy(cfg); changed['seed'] = 8
    with pytest.raises(ValueError, match='identity'):
        train(changed, tmp_path/'cut', device='cpu', resume=True)


def test_initial_intent_survives_failure_before_first_checkpoint(tmp_path, monkeypatch):
    import needle_task.slm.train as module
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    cfg = run_config(tmp_path)
    original = module.make_model
    with monkeypatch.context() as patch:
        def fail(_):
            raise RuntimeError('setup failed')
        patch.setattr(module, 'make_model', fail)
        with pytest.raises(RuntimeError, match='setup failed'):
            train(cfg, tmp_path/'run', device='cpu')
    import json
    intent = json.loads((tmp_path/'run/intent.json').read_text())
    changed = copy.deepcopy(cfg); changed['seed'] += 1
    with pytest.raises(ValueError, match='identity'):
        train(changed, tmp_path/'run', device='cpu')
    ck = train(cfg, tmp_path/'run', device='cpu')
    assert ck['wandb_id'] == intent['wandb_id']


def test_tracking_only_receives_committed_history_and_closes_on_error(tmp_path, monkeypatch):
    import needle_task.slm.train as module
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    cfg = run_config(tmp_path)
    cfg['wandb'] = dict(project='test', entity='test', name='fixture', mode='offline')
    events = []
    class Tracker:
        def __init__(self, output, config, run_id, **kwargs):
            self.run_id = run_id; self.output = output
        def progress(self):
            pass
        def submit(self, history):
            committed = torch.load(self.output/'latest.pt', weights_only=False)['history']
            assert committed == history
            events.append(('history', len(history)))
        def close(self, **kwargs):
            events.append(('close', kwargs['completed']))
    monkeypatch.setattr(module, 'Tracking', Tracker)
    train(cfg, tmp_path/'run', device='cpu', stop_after=1)
    assert events[0] == ('history', 0) and events[-1] == ('close', False)
    events.clear()
    def fail(*_):
        raise RuntimeError('training failed')
    monkeypatch.setattr(module, 'sum_gradients', fail)
    with pytest.raises(RuntimeError, match='training failed'):
        train(cfg, tmp_path/'run', device='cpu', resume=True)
    assert events[-1] == ('close', False)


def test_finetune_requires_budget_and_separate_initialization(tmp_path):
    cfg = run_config(tmp_path); cfg.update(stage='finetune', family='mqar', total_tokens=None)
    with pytest.raises(ValueError, match='budget'):
        validate_run(cfg)
    cfg['max_steps'] = 5
    validate_run(cfg)
    write_examples(tmp_path/'data', [dict(input_ids=[1,2,3], labels=[-100,-100,3])],
                   vocab_size=32, provenance={})
    with pytest.raises(ValueError, match='pretrained'):
        train(cfg, tmp_path/'ft', device='cpu')


def test_accumulation_matches_full_batch(tmp_path):
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    a = run_config(tmp_path); b = copy.deepcopy(a); b['micro_batch_size'] = 2
    x, y = train(a, tmp_path/'a', device='cpu'), train(b, tmp_path/'b', device='cpu')
    for k, v in x['model'].items():
        torch.testing.assert_close(v, y['model'][k], rtol=1e-5, atol=1e-6)


def test_ssa_recovery_resume_and_finetune_biases(tmp_path):
    from experiments.token_train import parse_args
    write_corpus(tmp_path/'data', [list(range(32))*4], vocab_size=32, provenance={})
    cfg = run_config(tmp_path, 'ssa'); cfg.update(context=16, total_tokens=100, global_batch_tokens=32)
    cfg['ssa_training'] = ssa_policy()
    args = vars(parse_args([]))
    args.update(recovery_defer=3, recovery_warmup=0, recovery_liveness_epochs=0,
                trigger_mode='rank', recovery_frac=.5, search_rows=4, recovery_weight=1.,
                detach_scorer_emb=False, quest_shadow=True, quest_topk=2)
    cfg['ssa_training']['recovery'] = args
    full = train(cfg, tmp_path/'ssa_full', device='cpu')
    cut = train(cfg, tmp_path/'ssa_cut', device='cpu', stop_after=3)
    assert cut['rank_states'][0]['recovery_buffer']
    again = train(cfg, tmp_path/'ssa_cut', device='cpu', resume=True)
    for k, v in full['model'].items():
        torch.testing.assert_close(v, again['model'][k], rtol=0, atol=0)
    assert full['history'] == again['history']
    # Initialization preserves all model state, but starts a fresh schedule/optimizer.
    ft = copy.deepcopy(cfg); ft.update(stage='finetune', family='mkvt', max_steps=5, total_tokens=None)
    ft['data'] = str(tmp_path/'ft_data'); ft['ssa_training']['recovery'] = None
    write_examples(ft['data'], [dict(input_ids=list(range(16)), labels=[-100]*8+list(range(8,16)))],
                   vocab_size=32, provenance={})
    ft['optimizer']['lr'] = 1e-30
    tuned = train(ft, tmp_path/'ft_run', device='cpu', init_checkpoint=tmp_path/'ssa_full/latest.pt', stop_after=1)
    assert tuned['history'][0]['phase'] == 'soft' and tuned['step'] == 1
    torch.testing.assert_close(tuned['model']['reader.seg'], full['model']['reader.seg'], rtol=0, atol=0)


def distributed_worker(rank, cfg, output, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://'+rendezvous, rank=rank, world_size=2)
    try:
        train(cfg, output, device='cpu')
    finally:
        torch.distributed.destroy_process_group()


def test_two_process_matches_single_with_partial_rank(tmp_path):
    write_corpus(tmp_path/'data', [list(range(32))*2], vocab_size=32, provenance={})
    cfg = run_config(tmp_path)
    single = train(cfg, tmp_path/'single', device='cpu')
    torch.multiprocessing.spawn(distributed_worker,
        args=(cfg, str(tmp_path/'ddp'), str(tmp_path/'rendezvous')), nprocs=2, join=True)
    multi = torch.load(tmp_path/'ddp/latest.pt', weights_only=False)
    assert len(multi['rank_states']) == 2 and multi['tokens'] == 50
    for k, v in single['model'].items():
        torch.testing.assert_close(v, multi['model'][k], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('architecture', ['transformer', 'ssa'])
def test_content_budget_resume_counters_optimizer_and_final_eos(tmp_path, architecture, monkeypatch):
    from test_slm_data import write_content_fixture
    import needle_task.slm.train as module
    write_content_fixture(tmp_path/'data')
    cfg = run_config(tmp_path, architecture); cfg['protocol']['budget_unit'] = 'content_tokens'
    if architecture == 'ssa':
        cfg['ssa_training'] = ssa_policy()
    phases = []; original = module.phase_options
    def capture(*args):
        result = original(*args); phases.append(result)
        return result
    monkeypatch.setattr(module,'phase_options',capture)
    full = train(cfg, tmp_path/'full', device='cpu')
    if architecture == 'ssa':
        assert [phase['anneal'][0] for phase in phases[:2]] == [.65,1.]
        assert all(phase['anneal'] is None for phase in phases[2:])
    cut = train(cfg, tmp_path/'cut', device='cpu', stop_after=2)
    assert (cut['tokens'], cut['content_tokens'], cut['input_tokens']) == (20,20,23)
    assert (tmp_path/'cut/step-00000002.pt').exists()
    resumed = train(cfg, tmp_path/'cut', device='cpu', resume=True)
    assert (resumed['tokens'], resumed['content_tokens'], resumed['input_tokens'], resumed['step']) == (50,50,60,5)
    assert resumed['total_steps'] == 5
    assert [row['input_tokens'] for row in resumed['history']] == [16,23,39,55,60]
    assert [row['content_tokens'] for row in resumed['history']] == [13,20,32,46,50]
    assert [row['phase'] for row in resumed['history']] == ['soft','soft','hard','hard','hard']
    assert resumed['history'][-1]['targets'] == 4  # Includes the final EOS target.
    assert resumed['history'][-1]['content_targets'] == 3
    assert resumed['history'][-1]['content_language_loss'] > 0
    assert resumed['history'][-1]['lr'] == 0
    assert full['history'] == resumed['history']
    def equal(a, b):
        if torch.is_tensor(a):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        elif isinstance(a,dict):
            assert a.keys() == b.keys()
            for key in a:
                equal(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            assert len(a) == len(b)
            for x,y in zip(a,b):
                equal(x,y)
        else:
            assert a == b
    equal(full['model'],resumed['model']); equal(full['optimizer'],resumed['optimizer'])
    wrong = copy.deepcopy(cfg); wrong['total_tokens'] = 45
    with pytest.raises(ValueError,match='content'):
        train(wrong,tmp_path/'wrong',device='cpu')


def test_special_only_update_has_no_content_loss(tmp_path):
    from test_slm_data import write_content_fixture
    write_content_fixture(tmp_path/'data', [[30,31]*4, [30,1,2,3,4,5,31]])
    cfg = run_config(tmp_path); cfg.update(total_tokens=5, context=4, global_batch_tokens=8)
    cfg['protocol']['budget_unit'] = 'content_tokens'
    result = train(cfg,tmp_path/'run',device='cpu')
    first = result['history'][0]
    assert first['content_tokens'] == first['content_targets'] == 0
    assert first['content_language_loss'] is None and first['language_loss'] > 0


def test_two_process_content_budget_matches_single(tmp_path):
    from test_slm_data import write_content_fixture
    write_content_fixture(tmp_path/'data')
    cfg = run_config(tmp_path); cfg['protocol']['budget_unit'] = 'content_tokens'
    single = train(cfg,tmp_path/'single',device='cpu')
    torch.multiprocessing.spawn(distributed_worker,
        args=(cfg,str(tmp_path/'multi'),str(tmp_path/'rendezvous')),nprocs=2,join=True)
    multi = torch.load(tmp_path/'multi/latest.pt',weights_only=False)
    assert (multi['tokens'],multi['input_tokens'],multi['step']) == (50,60,5)
    assert [r['content_targets'] for r in multi['history']] == [r['content_targets'] for r in single['history']]
    for key,value in single['model'].items():
        torch.testing.assert_close(value,multi['model'][key],rtol=1e-5,atol=1e-6)


def test_content_phase_tail_backshift_preserves_resume_and_coverage(tmp_path):
    from test_slm_data import write_content_fixture
    documents = [[30]*13+list(range(1,21))+[31], [30]+list(range(1,16))*2+[31]]
    write_content_fixture(tmp_path/'data',documents)
    cfg = run_config(tmp_path); cfg['protocol']['budget_unit'] = 'content_tokens'
    full = train(cfg,tmp_path/'full',device='cpu')
    cut = train(cfg,tmp_path/'cut',device='cpu',stop_after=3)
    assert (cut['input_tokens'],cut['content_tokens']) == (33,20)
    resumed = train(cfg,tmp_path/'cut',device='cpu',resume=True)
    endpoints = [r['input_tokens'] for r in full['history']]
    assert endpoints == [16,31,33,49,64,66]
    assert [i for a,b in zip([0,*endpoints],endpoints) for i in range(a,b)] == list(range(66))
    assert all(r['targets'] > 0 for r in full['history'])
    assert resumed['history'] == full['history'] and resumed['identity'] == full['identity']
    for key,value in full['model'].items():
        torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0)
