"""experiments/run_config.py: one id namespace over configs/, dispatch to the backend that owns an id."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments import run_config as R

ROOT = Path(__file__).resolve().parents[1]
COST = sorted(p.stem for p in (ROOT/'configs/cost').glob('*.json'))


def cli(*argv):
    return subprocess.run([sys.executable, 'experiments/run_config.py', *argv], cwd=ROOT, capture_output=True, text=True)


def test_ids_are_the_prefixed_backend_ids_and_the_cli_lists_them():
    ids = R.ids()
    assert len(ids) == len(set(ids)) and {i.split('/', 1)[0] for i in ids} == {'small', '400m', 'cost'}
    assert [i for i in ids if i.startswith('small/')] == ['small/'+i for i in R.config_small.ids()]
    assert [i for i in ids if i.startswith('400m/')] == ['400m/'+i for i in R.config_400m.ids()]
    assert [i for i in ids if i.startswith('cost/')] == ['cost/'+i for i in COST] and len(COST) == 10
    out = cli('list')
    assert out.returncode == 0 and out.stdout.split() == ids


@pytest.mark.parametrize('group', ['small', '400m'])
@pytest.mark.parametrize('command', ['show', 'run'])
def test_dispatch_strips_the_prefix_and_forwards_every_option(group, command, monkeypatch):
    backend = {'small': R.config_small, '400m': R.config_400m}[group]
    id = backend.ids()[0]; seen = []
    monkeypatch.setattr(backend, 'main', lambda: seen.append(list(sys.argv)))
    monkeypatch.setattr(sys, 'argv', ['run_config'])
    R.main([command, f'{group}/{id}', '--data-dir', 'D', '--output-dir', 'O', '--dry-run'])
    assert seen == [[backend.__file__, command, id, '--data-dir', 'D', '--output-dir', 'O', '--dry-run']]


def test_pack_takes_small_prefixes_and_files_of_full_ids(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(R.config_small, 'main', lambda: seen.append(list(sys.argv)))
    R.main(['pack', 'small/suite_3m/', '--budget-gb', '40'])
    assert seen.pop() == [R.config_small.__file__, 'pack', 'suite_3m/', '--budget-gb', '40']
    ids = R.config_small.ids()[:2]; listed = tmp_path/'ids.txt'
    listed.write_text(''.join(f'small/{i}\n' for i in ids))
    R.main(['pack', str(listed), '--budget-gb', '40'])
    stripped = seen.pop()
    assert stripped[:2] == [R.config_small.__file__, 'pack'] and Path(stripped[2]).read_text().split() == ids
    for selection in ('suite_3m/', '400m/pretrain/'):
        with pytest.raises(SystemExit, match='not a small/ prefix'): R.main(['pack', selection])
    listed.write_text('400m/pretrain/ssa\n')
    with pytest.raises(SystemExit, match='not small/ ids'): R.main(['pack', str(listed)])


def test_run_chain_takes_a_400m_id_or_all(monkeypatch):
    seen = []
    monkeypatch.setattr(R.config_400m, 'main', lambda argv: seen.append(argv))
    id = R.config_400m.ids()[0]
    R.main(['run-chain', f'400m/{id}', '--data-dir', 'D', '--output-dir', 'O', '--dry-run'])
    R.main(['run-chain', 'all', '--data-dir', 'D', '--output-dir', 'O'])
    assert seen == [['run-chain', id, '--data-dir', 'D', '--output-dir', 'O', '--dry-run'],
                    ['run-chain', 'all', '--data-dir', 'D', '--output-dir', 'O']]
    for bad in (id, '400m/no/such', f'small/{R.config_small.ids()[0]}'):
        with pytest.raises(SystemExit, match='Unknown 400m config id'): R.main(['run-chain', bad])


@pytest.mark.parametrize('id', ['small/no-such-run', '400m/no/such', 'cost/no-such', 'other/x', 'suite_3m/x',
                                'small', ''])
def test_unknown_ids_are_refused(id):
    with pytest.raises(SystemExit, match='Unknown config id'):
        R.main(['run', id, '--data-dir', 'D', '--output-dir', 'O'])


@pytest.mark.parametrize('argv', [[], ['run'], ['build', 'small/x'], ['list-all']])
def test_malformed_commands_print_the_usage(argv):
    with pytest.raises(SystemExit) as stop:
        R.main(argv)
    assert stop.value.code == R.__doc__


def test_cost_dry_runs_print_the_command_and_run_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R.subprocess, 'run', lambda *a, **k: pytest.fail('a dry run executed its step'))
    for id in COST:
        cfg = json.loads((ROOT/f'configs/cost/{id}.json').read_text())
        R.main(['run', f'cost/{id}', '--output-dir', str(tmp_path), '--dry-run'])
        cells = ['--cells', ','.join(cfg['cells'])] if 'cells' in cfg else []
        assert capsys.readouterr().out == ' '.join(['$', *cfg.get('python', [sys.executable]), str(ROOT/cfg['entry']),
            *cfg['args'], *cells, '--output', str(tmp_path.resolve()/'cost'/id)])+'\n'
    assert not any(tmp_path.iterdir())
    R.main(['show', 'cost/train-400m-64k'])
    assert json.loads(capsys.readouterr().out)['cells'] == ['train-400m-t65536-full', 'train-400m-t65536-hard']
    with pytest.raises(SystemExit, match='need --output-dir'): R.main(['run', 'cost/train-grid', '--dry-run'])


def test_cli_dry_runs_reach_each_backend(tmp_path):
    D, O = tmp_path/'D', tmp_path/'O'
    small = cli('run', 'small/'+R.config_small.ids()[0], '--data-dir', str(D), '--output-dir', str(O), '--hola-root', str(tmp_path/'H'),
                '--dry-run')
    assert small.returncode == 0, small.stderr
    assert [s['argv'][0] for s in json.loads(small.stdout)][-1] == sys.executable
    large = cli('run', '400m/data/tinystories', '--data-dir', str(D), '--output-dir', str(O), '--dry-run')
    assert large.returncode == 0, large.stderr
    assert large.stdout.startswith('$ '+sys.executable+' '+str(ROOT/'experiments/config_400m.py')+' check-file ')
    cost = cli('run', 'cost/train-400m-64k', '--output-dir', str(O), '--dry-run')
    assert cost.returncode == 0 and cost.stdout == ' '.join(['$', sys.executable, str(ROOT/'experiments/diagnostics/cost_grid.py'),
        '--timeout', '1800', '--cells', 'train-400m-t65536-full,train-400m-t65536-hard', '--output', str(O.resolve()/'cost/train-400m-64k')])+'\n'
    assert not O.exists() and not D.exists()  # dry runs write nothing
