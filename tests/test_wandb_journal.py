"""Crash/lag injection plus real trainer and offline SDK tests; no network access."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import random
import shlex
import subprocess
import sys

import pytest
import torch
import wandb

from needle_task import resume
from needle_task.wandb_journal import CheckpointedRun, journal_context


class Config(dict):
    def update(self, data, **kwargs):
        super().update(data)


class Cloud:
    def __init__(self, path):
        self.path, self.rows, self.sessions = path, [], []
        self.fail_step = self.fail_finish = None
        self.id = None

    def init(self, **kwargs):
        run_id = kwargs.get('id', 'stable-id')
        if self.id is None: self.id = run_id
        assert self.id == run_id
        run = Raw(self, kwargs)
        self.sessions.append(run)
        return run


class Raw:
    def __init__(self, cloud, config):
        self.cloud, self.id, self.step = cloud, cloud.id, len(cloud.rows)
        self.settings = SimpleNamespace(mode='online')
        self.config, self.summary = Config(config), Config()
        self.preempting = False
        self.exit_type = 'active'

    def __enter__(self): return self

    def __exit__(self, exc, *_):
        self.exit_type = exc
        if exc is None and self.cloud.fail_finish:
            raise RuntimeError('injected finish failure')

    def define_metric(self, *args, **kwargs): pass
    def mark_preempting(self): self.preempting = True

    def log(self, row, *, step, commit):
        # Assert the ACTUAL disk checkpoint already contains each row before upload.
        ck = torch.load(self.cloud.path, weights_only=False)
        history = ck['wandb_history']
        assert json.dumps(history['rows'][step - history['start_step']], sort_keys=True) == json.dumps(row, sort_keys=True)
        if step == self.cloud.fail_step:
            raise RuntimeError('injected upload failure')
        assert step == len(self.cloud.rows) and commit is True
        self.cloud.rows.append(deepcopy(row))
        self.step += 1
        random.random(); torch.rand(())  # Even an SDK consuming RNG must not change training.


def load(path): return torch.load(path, weights_only=False, map_location='cpu')


def test_checkpoint_first_lag_partial_upload_and_mutation(tmp_path):
    path = tmp_path/'run.resume.pt'; cloud = Cloud(path)
    raw = cloud.init(); run = CheckpointedRun(raw, None)
    row = {'global_step': 1, 'loss': [2.]}; run.log(row); row['loss'][0] = 100.
    assert not cloud.rows
    run.log({'global_step': 2, 'loss': 1.})
    cloud.fail_step = 1
    before = resume.rng_state()
    with pytest.raises(RuntimeError, match='upload'):
        run.checkpoint(path, {'epoch': 1, 'wandb_id': run.id})
    assert torch.equal(before['torch'], torch.get_rng_state())
    assert random.getstate() == before['python']
    assert len(cloud.rows) == 1 and cloud.rows[0]['loss'] == [2.]
    cloud.fail_step = None
    restarted = CheckpointedRun(cloud.init(id=run.id), load(path)); restarted.publish()
    assert len(cloud.rows) == 2
    restarted.publish(); assert len(cloud.rows) == 2
    # Acknowledged only into an SDK queue, then lost: server prefix can lag by many epochs.
    cloud.rows.clear()
    again = CheckpointedRun(cloud.init(id=run.id), load(path)); again.publish()
    assert len(cloud.rows) == 2
    again.log({'global_step': 3, 'loss': 0.})  # Interrupted work is never published.
    recovered = CheckpointedRun(cloud.init(id=run.id), load(path)); recovered.publish()
    assert len(cloud.rows) == 2


@pytest.mark.parametrize('failure', ['serialize', 'replace'])
def test_failed_checkpoint_keeps_previous_and_publishes_nothing(tmp_path, monkeypatch, failure):
    path = tmp_path/'run.resume.pt'; cloud = Cloud(path)
    run = CheckpointedRun(cloud.init(), None)
    run.checkpoint(path, {'epoch': 0})
    original = path.read_bytes(); run.log({'loss': 2.})
    def fail(*args, **kwargs): raise OSError('disk failure')
    with monkeypatch.context() as m:
        m.setattr(torch if failure == 'serialize' else os, 'save' if failure == 'serialize' else 'replace', fail)
        with pytest.raises(OSError): run.checkpoint(path, {'epoch': 1})
    assert path.read_bytes() == original and cloud.rows == []
    assert not path.with_name(path.name+'.tmp').exists()
    assert run.committed == 0


@pytest.mark.parametrize('step', [2, 9])
def test_cloud_outside_journal_refuses_silent_history_damage(step):
    raw = SimpleNamespace(step=step, settings=SimpleNamespace(mode='online'))
    with pytest.raises(RuntimeError, match='outside'):
        CheckpointedRun(raw, {'wandb_history': {'start_step': 3, 'rows': [{}]}})


def test_missing_legacy_history_refuses_silent_loss(tmp_path):
    raw = SimpleNamespace(step=7, id='test', settings=SimpleNamespace(mode='online', wandb_dir=tmp_path))
    with pytest.raises(RuntimeError, match='Cannot identify'):
        CheckpointedRun(raw, {'epoch': 4, 'loop': {'step': 10}})


def test_finish_retains_journal_actual_epoch_and_id(tmp_path):
    path = tmp_path/'run.resume.pt'; cloud = Cloud(path)
    with journal_context(cloud.init(), path, None) as run:
        run.log({'epoch': 2, 'final/accuracy': 1.})
        run.checkpoint(path, {'epoch': 2, 'wandb_id': run.id, 'model': torch.ones(3)},
                       training_complete=True, finished=True)
    ck = load(path)
    assert ck['done'] and ck['epoch'] == 2 and ck['wandb_id'] == run.id
    assert 'model' not in ck and ck['wandb_history']['finished']
    assert len(ck['wandb_history']['rows']) == 1


def test_preemption_marker_is_early_and_once(tmp_path, monkeypatch):
    path = tmp_path/'stop'; path.touch(); monkeypatch.setenv('SSA_STOP_FILE', str(path))
    raw = Cloud(tmp_path/'ck').init()
    count = []
    raw.mark_preempting = lambda: count.append(1)
    assert resume.observe_preemption(raw)
    assert resume.observe_preemption(raw)
    assert count == [1]


@pytest.fixture
def trainer(monkeypatch, tmp_path, request):
    import needle_task.train as tx
    import experiments.token_train as ssa
    from test_training_compatibility import COMMON, TOKEN
    torch.set_num_threads(1)
    module = ssa if request.param == 'ssa' else tx
    extra = ('--scorer-dim 16 --scorer-layers 1 --anneal-frac .25 --anneal-soft-eval '
             '--anneal-distill-weight 1 --quest-shadow --quest-topk 2 --trigger-mode rank '
             '--accept-alpha 0 --recovery-warmup 0 --recovery-defer 2 --search-rows 4 '
             '--no-cuda-graphs --max-head-frac 0') if request.param == 'ssa' else '--no-progress --log-every 1'
    args = shlex.split(COMMON + ' --task mqar --mqar-protocol zoology --mqar-vocab-size 128 '
                       '--mqar-pairs 8 --val-examples 3 --dropout .1 --grad-checkpoint ' + extra)
    dest = tmp_path/'run'; cloud = Cloud(dest/'check.resume.pt')
    monkeypatch.setattr(wandb, 'init', cloud.init)
    def launch(*extra_args, logged=True):
        resume._STOP.update(requested=False, why='')
        monkeypatch.setattr(sys, 'argv', ['train', *args, '--save-dir', str(dest), '--wandb-name', 'check',
                                         *(['--wandb'] if logged else []), *extra_args])
        module.main()
    return module, launch, cloud, dest


@pytest.mark.parametrize('trainer', ['tx', 'ssa'], indirect=True)
def test_real_trainers_resume_same_state_and_history(trainer):
    module, launch, cloud, dest = trainer
    launch('--exit-after-epoch', '0', logged=False)
    expected = load(dest/'check.pt')
    (dest/'check.resume.pt').unlink()
    # Die before any epoch checkpoint: epoch zero keeps the W&B id and RNG.
    log = CheckpointedRun.log
    def crash_first_row(self, data):
        log(self, data)
        raise RuntimeError('interrupted first epoch')
    with pytest.MonkeyPatch.context() as m:
        m.setattr(CheckpointedRun, 'log', crash_first_row)
        with pytest.raises(RuntimeError, match='first epoch'): launch()
    ck = load(cloud.path)
    assert ck['epoch'] == 0 and ck['wandb_id'] == cloud.id and not cloud.rows
    with pytest.raises(SystemExit) as exc: launch('--exit-after-epoch', '2')
    assert exc.value.code == 75 and cloud.sessions[-1].preempting
    before = len(cloud.rows)
    # Pretend the last two acknowledged SDK writes never reached the server.
    del cloud.rows[max(0, before-2):]
    launch()
    actual = load(dest/'check.pt')
    for key in ('model_state_dict', 'scorer_state_dict'):
        if key in expected:
            assert all(torch.equal(v, actual[key][k]) for k,v in expected[key].items())
    ck = load(cloud.path)
    assert ck['done'] and ck['epoch'] == 4
    assert [row['epoch'] for row in cloud.rows if 'epoch' in row] == [1,2,3,4]
    assert len(cloud.rows) == len(ck['wandb_history']['rows'])
    assert sum('final/generation_exact' in row for row in cloud.rows) == 1


@pytest.mark.parametrize('trainer', ['tx', 'ssa'], indirect=True)
@pytest.mark.parametrize('failure', ['final_save', 'finish'])
def test_real_finalization_restarts_without_training_or_duplicate_final_metrics(trainer, monkeypatch, failure):
    module, launch, cloud, dest = trainer
    save = module.save_resume
    def fail_final(path, payload):
        if path.name == 'check.pt': raise OSError('final save failure')
        return save(path, payload)
    with monkeypatch.context() as m:
        if failure == 'final_save': m.setattr(module, 'save_resume', fail_final)
        else: cloud.fail_finish = True
        with pytest.raises((OSError, RuntimeError)): launch()
    ck = load(cloud.path)
    assert ck['wandb_history']['training_complete'] and not ck.get('done')
    assert ck['wandb_history']['finished'] == (failure == 'finish')
    cloud.fail_finish = None
    launch()
    assert load(cloud.path)['done']
    assert [row['epoch'] for row in cloud.rows if 'epoch' in row] == [1,2,3,4]
    assert sum('final/generation_exact' in row for row in cloud.rows) == 1


@pytest.mark.parametrize('trainer', ['tx', 'ssa'], indirect=True)
def test_early_stop_commits_actual_epoch_before_finalization(trainer, monkeypatch):
    module, launch, cloud, dest = trainer
    name = "evaluate" if module.__name__.startswith("experiments") else "evaluate_teacher_forced"
    evaluate = getattr(module, name)
    def perfect(*args, **kwargs): return {**evaluate(*args, **kwargs), 'exact': 1.}
    monkeypatch.setattr(module, name, perfect)
    cloud.fail_finish = True
    with pytest.raises(RuntimeError, match='finish'):
        launch('--stop-at-exact', '.9', '--stop-patience', '1')
    ck = load(cloud.path); epoch = ck['epoch']
    assert epoch < 4 and ck['wandb_history']['training_complete']
    cloud.fail_finish = None
    launch('--stop-at-exact', '.9', '--stop-patience', '1')
    assert load(cloud.path)['epoch'] == epoch
    assert max(row['epoch'] for row in cloud.rows if 'epoch' in row) == epoch


def write_records(directory, run_id, rows):
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto.wandb_internal_pb2 import Record
    path = directory/f'run-20000101_000000-{run_id}'/f'run-{run_id}.wandb'
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = DataStore(); ds.open_for_write(str(path))
    for row in rows:
        rec = Record()
        for k,v in row.items(): rec.history.item.add(key=k, value_json=json.dumps(v))
        ds.write(rec)
    ds.close()
    return path


def test_legacy_recovery_excludes_tail_and_requires_cloud_rewind_if_ahead(tmp_path):
    from needle_task.wandb_journal import legacy_history
    write_records(tmp_path, 'stable-id', [
        {'_step': 0, 'global_step': 2, 'loss': 3.},
        {'_step': 1, 'global_step': 4, 'epoch': 1, 'loss': 2.},
        {'_step': 2, 'global_step': 5, 'loss': 1.},  # Half of epoch 2; no checkpoint.
    ])
    ck = {'epoch': 1, 'wandb_id': 'stable-id', 'loop': {'step': 4}}
    history = legacy_history(ck, tmp_path, 'stable-id')
    assert len(history['rows']) == 2
    raw = SimpleNamespace(step=3, id='stable-id', settings=SimpleNamespace(mode='online', wandb_dir=tmp_path))
    with pytest.raises(RuntimeError, match='outside'): CheckpointedRun(raw, ck)
    cloud = Cloud(tmp_path/'check.resume.pt')
    resume.save_resume(cloud.path, ck)
    raw = cloud.init(); raw.settings.wandb_dir = tmp_path
    with journal_context(raw, cloud.path, ck) as run:
        assert not cloud.rows
        run.checkpoint(cloud.path, ck)
    assert len(cloud.rows) == 2


@pytest.mark.parametrize('case', ['gap', 'regression', 'conflict'])
def test_ambiguous_legacy_history_requires_audit(tmp_path, case):
    from needle_task.wandb_journal import legacy_history
    rows = [{'_step': 0, 'global_step': 2}, {'_step': 1, 'global_step': 4, 'epoch': 1}]
    if case == 'gap': rows.pop(0)
    if case == 'regression': rows[0]['global_step'] = 5
    if case == 'conflict': rows.append({'_step': 0, 'global_step': 3})
    write_records(tmp_path, 'test', rows)
    with pytest.raises(RuntimeError):
        legacy_history({'epoch': 1, 'loop': {'step': 4}}, tmp_path, 'test')


def test_run_identity_survives_initialization_failure(tmp_path):
    from needle_task.wandb_journal import run_identity
    path = tmp_path/'check.resume.pt'
    first = run_identity(path, None, 'auto')
    assert first == run_identity(path, None, 'auto')
    assert first != run_identity(path, None, 'never')
    resume.save_resume(path, {'done': True, 'epoch': 3})
    assert first != run_identity(path, None, 'auto')
    assert run_identity(path, {'wandb_id': first}, 'auto') == first


def test_uncheckpointed_normal_exit_is_an_error(tmp_path):
    cloud = Cloud(tmp_path/'check.resume.pt')
    with pytest.raises(RuntimeError, match='Uncheckpointed'):
        with journal_context(cloud.init(), cloud.path, None) as run: run.log({'loss': 1.})
    assert not cloud.rows


def test_real_offline_sdk_replay_and_table(tmp_path):
    # A fresh process isolates SDK global state and guarantees that this stays offline.
    root = Path(__file__).resolve().parents[1]
    code = '''
from pathlib import Path
import os, torch, wandb
from needle_task.wandb_journal import journal_context, local_history
from needle_task.resume import save_resume
base=Path(os.environ['TEST_OUTPUT']); path=base/'check.resume.pt'
for i in range(2):
    folder=base/str(i); folder.mkdir()
    ck=torch.load(path, weights_only=False) if i else None
    raw=wandb.init(project='local-journal-test', id='offline1', mode='offline', dir=folder,
                   settings=wandb.Settings(console='off', x_disable_stats=True))
    try:
        with journal_context(raw,path,ck) as run:
            run.define_metric('global_step'); run.define_metric('*',step_metric='global_step')
            if not i:
                run.checkpoint(path,{'epoch':0,'wandb_id':raw.id})
                run.log({'global_step':4,'epoch':1,'val/acc':.5})
                run.checkpoint(path,{'epoch':1,'wandb_id':raw.id})
                run.log({'global_step':5,'loss':999.})
                run.mark_preempting()
                raise SystemExit(75)
            run.log({'global_step':8,'epoch':2,'val/acc':1.})
            table=wandb.Table(columns=['prompt','continuation'],data=[['hi','there']])
            run.log({'global_step':8,'final/lm_samples':table})
            save_resume(base/'final.pt',{'weights':torch.ones(1)})
            run.checkpoint(path,{'epoch':2,'wandb_id':raw.id},training_complete=True,finished=True)
    except SystemExit as e: assert e.code==75
    rows=local_history(folder/'wandb','offline1')
    assert [r['epoch'] for r in rows.values() if 'epoch' in r] == ([1] if i==0 else [1,2]),rows
    assert all(r.get('loss')!=999. for r in rows.values())
ck=torch.load(path,weights_only=False)
assert ck['done'] and ck['epoch']==2 and ck['wandb_id']=='offline1'
assert ck['wandb_history']['rows'][-1]['final/lm_samples']['_ssa_wandb_table']['data']==[['hi','there']]
'''
    env = {**os.environ, 'PYTHONPATH': str(root), 'TEST_OUTPUT': str(tmp_path),
           'WANDB_MODE': 'offline', 'WANDB_DIR': str(tmp_path), 'WANDB_API_KEY': '',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_scale20_checkpoint_upload_and_next_dropout_update(tmp_path):
    """Current 26.64M SSA shapes, B1/L512, two real optimizer updates on one CPU thread."""
    from needle_task.ssa_semi import build_semi_model
    from needle_task.mqar import generate_mqar
    from needle_task.train import causal_answer_loss, load_torch
    from test_ssa_dropout import read
    from test_ssa_semi_factory import exact
    torch.set_num_threads(1); load_torch(); torch.manual_seed(2)
    model, scorer = build_semi_model(vocab_size=8192, n_layers=6, d_model=512, n_heads=8,
        d_ff=1376, dropout=.1, chunk_size=8, mem_chunks=30, window_chunks=1,
        scorer_dim=320, scorer_layers=2, max_seq_len=512)
    assert sum(p.numel() for net in (model,scorer) for p in net.parameters()) == 26644352
    ids, targets, mask, _ = generate_mqar(8192, 1, 512, 64, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    def update():
        opt.zero_grad(set_to_none=True)
        logits, _ = read(model, ids, 'centered', checkpoint=True)
        loss = causal_answer_loss(logits, targets, mask)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        return loss.item()
    def state(epoch):
        return {'epoch': epoch, 'wandb_id': 'stable-id', 'model': model.state_dict(),
                'scorer': scorer.state_dict(), 'optimizer': opt.state_dict(), 'rng': resume.rng_state()}
    path = tmp_path/'check.resume.pt'; cloud = Cloud(path)
    run = CheckpointedRun(cloud.init(), None)
    loss = update(); run.log({'epoch': 1, 'loss': loss}); run.checkpoint(path, state(1))
    second = update(); expected = tmp_path/'expected.pt'; resume.save_resume(expected, state(2))
    ck = torch.load(path, weights_only=False, mmap=True)
    model.load_state_dict(ck['model']); scorer.load_state_dict(ck['scorer'])
    opt.load_state_dict(ck['optimizer']); resume.set_rng_state(ck['rng'])
    cloud.rows.clear(); resumed = CheckpointedRun(cloud.init(), ck); resumed.publish()
    assert update() == second
    target = torch.load(expected, weights_only=False, mmap=True)
    for key, value in state(2).items(): exact(value, target[key])
    assert len(cloud.rows) == 1


def test_audit_cli_is_read_only_and_checks_server_cursor(tmp_path):
    path = tmp_path/'check.resume.pt'
    data = write_records(tmp_path, 'audit', [{'_step': 0, 'global_step': 4, 'epoch': 1}])
    resume.save_resume(path, {'epoch': 1, 'wandb_id': 'audit', 'loop': {'step': 4}})
    before = path.read_bytes(), data.read_bytes(), data.stat().st_mtime_ns
    cmd = [sys.executable, '-m', 'needle_task.wandb_journal', '--checkpoint', str(path),
           '--wandb-dir', str(tmp_path), '--cloud-next-step']
    good = subprocess.run([*cmd, '0'], capture_output=True, text=True, timeout=20)
    assert good.returncode == 0 and '"missing_cloud_rows": 1' in good.stdout
    bad = subprocess.run([*cmd, '2'], capture_output=True, text=True, timeout=20)
    assert bad.returncode != 0 and 'outside' in bad.stderr
    assert before == (path.read_bytes(), data.read_bytes(), data.stat().st_mtime_ns)


def test_broken_wandb_marker_does_not_prevent_checkpoint_stop(tmp_path, monkeypatch, capsys):
    path = tmp_path/'stop'; path.touch(); monkeypatch.setenv('SSA_STOP_FILE', str(path))
    raw = Cloud(tmp_path/'check.resume.pt').init()
    def broken(): raise OSError('SDK disconnected')
    raw.mark_preempting = broken
    assert resume.observe_preemption(raw)
    assert resume.observe_preemption(raw)
    assert capsys.readouterr().out.count('still checkpointing') == 1


def test_run_identity_uses_an_id_generator_that_exists_in_wandb_0_27_and_0_30(tmp_path):
    """The launch of 2026-09-18 failed on every row: wandb.util.generate_id is
    absent in wandb 0.30.0 (native runtime). The identity must persist across a retry before epoch 1."""
    from needle_task.wandb_journal import run_identity
    path = tmp_path/'row.resume.pt'
    first = run_identity(path, None, 'auto')
    assert isinstance(first, str) and len(first) == 8 and (tmp_path/'row.resume.wandb-id.pt').exists()
    assert run_identity(path, None, 'auto') == first
    assert run_identity(path, {'wandb_id': 'fromckpt'}, 'auto') == 'fromckpt'
