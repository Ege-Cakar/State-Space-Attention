"""Run any experiment in configs/ by its id: its path under configs/.

    python experiments/run_config.py list
    python experiments/run_config.py show ID
    python experiments/run_config.py run ID --data-dir D --output-dir O [options] [--dry-run]
    python experiments/run_config.py pack small/PREFIX|IDS_FILE --budget-gb N --data-dir D --output-dir O [options]
    python experiments/run_config.py run-chain 400m/ID|all --data-dir D --output-dir O [options] [--dry-run]

small/<suite>/<run> ids go to experiments/config_small.py, 400m/<id> ids to experiments/config_400m.py,
and speedbench/<size> ids (Table 20) run experiments/diagnostics/speedbench.py; `run ID --help` lists the
options of the backend that owns ID. `pack` runs many small/ configs at once, packed onto GPUs by their
recorded memory estimates; it takes an id prefix or a file of ids. `run-chain` runs a 400m/ config (or all
of them) after every config it depends on that is not yet complete; rerunning it resumes.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import config_400m, config_small  # noqa: E402

SPEEDBENCH = {c['id']: c for c in map(json.loads, (ROOT/'configs/speedbench.jsonl').read_text().splitlines())}


def ids():
    return [*('small/'+i for i in config_small.ids()), *('400m/'+i for i in config_400m.ids()),
            *('speedbench/'+i for i in SPEEDBENCH)]


def speedbench(argv):
    """run speedbench/<size> --output-dir O [--dry-run]: timings go to O/speedbench/speedbench_<size>.json."""
    command, id, *rest = argv
    if command == 'show': return print(json.dumps(SPEEDBENCH[id], indent=2))
    out = Path(rest[rest.index('--output-dir')+1]).resolve()/'speedbench'
    cfg = SPEEDBENCH[id]; step = [sys.executable, str(ROOT/cfg['entry']), *cfg['args'], '--out', str(out)]
    print('$', ' '.join(step), flush=True)
    if '--dry-run' not in rest: subprocess.run(step, cwd=ROOT, check=True)


def strip_group(selection, group):
    """A selection of full ids (prefix or file of ids) as the backend's ids, in a file when given one."""
    if not Path(selection).is_file():
        if not selection.startswith(group+'/'): raise SystemExit(f'{selection} is not a {group}/ prefix')
        return selection[len(group)+1:]
    lines = [line.strip() for line in Path(selection).read_text().splitlines() if line.strip()]
    wrong = [line for line in lines if not line.startswith(group+'/')]
    if wrong: raise SystemExit(f'not {group}/ ids: {wrong[:5]}')
    out = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False)
    out.write('\n'.join(line[len(group)+1:] for line in lines)+'\n'); out.close()
    return out.name


def main(argv=sys.argv[1:]):
    if argv[:1] == ['list']: return print('\n'.join(ids()))
    if argv[:1] == ['pack'] and len(argv) > 1:
        sys.argv = [config_small.__file__, 'pack', strip_group(argv[1], 'small'), *argv[2:]]
        return config_small.main()
    if argv[:1] == ['run-chain'] and len(argv) > 1:
        target = argv[1] if argv[1] == 'all' else argv[1].removeprefix('400m/')
        if target != 'all' and (not argv[1].startswith('400m/') or target not in config_400m.ids()):
            raise SystemExit(f'Unknown 400m config id {argv[1]}; see `list`')
        return config_400m.main(['run-chain', target, *argv[2:]])
    if len(argv) < 2 or argv[0] not in ('show', 'run'): raise SystemExit(__doc__)
    group, _, id = argv[1].partition('/')
    if group == 'speedbench' and id in SPEEDBENCH: return speedbench([argv[0], id, *argv[2:]])
    backend = {'small': config_small, '400m': config_400m}.get(group)
    if backend is None or id not in backend.ids(): raise SystemExit(f'Unknown config id {argv[1]}; see `list`')
    sys.argv = [backend.__file__, argv[0], id, *argv[2:]]
    backend.main()


if __name__ == '__main__':
    main()
