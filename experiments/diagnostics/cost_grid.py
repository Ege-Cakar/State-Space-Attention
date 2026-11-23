"""Training and inference cost of SSA against a full-attention Transformer of the same shape, by model size and
context length (appendix "Training and inference cost"). Random weights and random token ids; no checkpoint.

    python experiments/diagnostics/cost_grid.py --cells ID,ID,... --timeout SECONDS --output DIR

A cell id is train-<shape>-t<context>-<kind> or infer-fast-<shape>-t<context>-<kind>. Each cell runs in its own
process, so its peak memory is its own and an out-of-memory cell is recorded as `oom`; DIR gets one <id>.json and
<id>.log per cell and a summary.csv in cell order. Finished cells are skipped on restart.

Shapes (reader layers, width, heads, Transformer feed-forward width; parameters outside the 32,000-token
embedding table in the paper's labels): 3m 3M, 25m 25M, 85m 85M, 314m 315M, 1b 1.11B, 400m-16h 367M (heads of
dimension 64 at all of these), and 400m, the 400M models' layout of the 367M shape (4 heads of dimension 256).
SSA at every size: 34 chunks of 16 tokens, one window chunk and the current chunk (576 readable tokens); a
two-layer scorer whose width gives it the trained 400M SSA's share of the parameters (13,799,680 / 400,081,920);
the reader's feed-forward width reduced until SSA's total matches the Transformer's (the trained 400M pair is the
pretraining configs themselves).

Training cell (kinds full = Transformer, hard and soft = SSA without recovery): one complete update (forward,
backward, clipping at one, AdamW) on one sequence with a next-token loss at every position, bf16 autocast over
fp32 weights, gradient checkpointing, reader dropout 0.1; soft is the mid-anneal read over every earlier chunk
(lambda 0.5, tau sqrt(0.05)). The scorer's re-scoring pass over the recorded decisions runs in slices of 32
decisions (training code's default is 2,048), set in this process only. Two warm-up updates, then three timed;
peak memory covers the timed updates.
Inference cell (needle_task/slm/fast_decode.py, every switch on): kinds transformer (FastTransformerDecoder with a
key-value buffer for the context), ssa-one-pass (FastSSADecoder reading the prompt in one parallel pass) and
ssa-block32 (the prompt read 32 chunk steps at a time). The decoder's build time and the memory it holds from
construction, then one warm-up and three timed prompts of context - 256 tokens, each followed by 256 greedy
tokens; medians over the timed prompts.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SHAPES = {  # reader layers, width, heads, Transformer feed-forward width
    '3m': (4, 256, 4, 688), '25m': (8, 512, 8, 1376), '85m': (12, 768, 12, 2048), '314m': (16, 1280, 20, 3416),
    '400m': (24, 1024, 4, 3616), '1b': (22, 2048, 32, 5456), '400m-16h': (24, 1024, 16, 3616)}
CHUNK, MEMORY, WINDOW, VOCAB, NEW, SLICE = 16, 34, 1, 32000, 256, 32
SHARE = 13_799_680 / 400_081_920  # the trained 400M SSA: scorer parameters over the matched total
TEMPLATES = {'transformer': ROOT/'configs/400m/pretrain/transformer-2k.json', 'ssa': ROOT/'configs/400m/pretrain/ssa.json'}
BLOCK = {'transformer': None, 'ssa-one-pass': 0, 'ssa-block32': 32}  # inference kind -> chunk steps per prompt block
COLUMNS = {'train': ('id', 'status', 'gpu', 'parameters', 'scorer_share', 'scorer_width', 'slice', 'decisions',
                     'ms_per_1k_tokens', 'peak_allocated_gib'),
           'infer': ('id', 'status', 'gpu', 'parameters', 'scorer_share', 'build_seconds', 'prompt_seconds',
                     'ms_per_generated_token', 'decoder_held_mib', 'kv_state_mib', 'weight_copy_mib', 'prompt_peak_mib',
                     'generation_peak_mib')}
PRINTED = {'train': ('ms_per_1k_tokens', 'peak_allocated_gib'), 'infer': ('prompt_seconds', 'ms_per_generated_token')}
MIB = 2 ** 20


def parse(id):
    """The cell a cell id names."""
    mode, shape, context, kind = re.fullmatch(r'(train|infer-fast)-(.+?)-t(\d+)-(.+)', id).groups()
    assert shape in SHAPES and kind in (('full', 'hard', 'soft') if mode == 'train' else BLOCK), id
    return dict(id=id, mode=mode.split('-')[0], shape=shape, context=int(context), kind=kind)


def scorer_width(width, target):
    """Scorer width (a multiple of 4, for its four heads) whose parameter count is closest to `target`."""
    import torch
    from needle_task.ssa_parallel import TokenScorer
    shim = SimpleNamespace(d_model=width, mem_chunks=MEMORY, chunk_size=CHUNK, dropout=0.)

    def count(dim):
        with torch.device('meta'):
            return sum(p.numel() for p in TokenScorer(shim, dim=dim, layers=2).parameters())
    low, high = 1, 4 * width  # in units of 4; the count grows with the width
    while low < high:
        middle = (low + high) // 2
        low, high = (middle + 1, high) if count(4 * middle) < target else (low, middle)
    return min((4 * max(low - 1, 1), 4 * low), key=lambda dim: abs(count(dim) - target))


def configs(shape, context):
    """(Transformer, SSA) model settings for one size and context."""
    from needle_task.slm.models import parameter_count, solve_ff
    layers, width, heads, ff = SHAPES[shape]
    tx, ss = (json.loads(TEMPLATES[name].read_text())['config']['model'] for name in ('transformer', 'ssa'))
    common = dict(n_layers=layers, d_model=width, n_heads=heads, d_ff=ff, max_seq_len=context, vocab_size=VOCAB, dropout=.1)
    tx['reader'].update(common, attention_window=0)
    ss['reader'].update(common, chunk_size=CHUNK, mem_chunks=MEMORY, window_chunks=WINDOW)
    total = parameter_count(tx)['total']
    ss['scorer'].update(dim=scorer_width(width, SHARE * total), layers=2)
    return tx, solve_ff(ss, total, 16)


def train_cell(model, kind, context, device, warmup=2, steps=3):
    import torch
    import torch.nn.functional as F
    cuda = device.type == 'cuda'
    ids = torch.randint(1, VOCAB, (1, context), generator=torch.Generator().manual_seed(100)).to(device)
    phase = dict(ste_centered=True, sample_temp=1.)
    if kind == 'soft':
        phase.update(sample_temp=0., anneal=(.5, math.sqrt(.05), 0., 1., None, False))
    optimizer = torch.optim.AdamW(model.train().parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)

    def update():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            logits = model(ids, phase=phase, grad_checkpoint=True)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if cuda: torch.cuda.synchronize()

    for _ in range(warmup):
        update()
    for part in ('reader', 'scorer')[:2 if kind != 'full' else 1]:  # the update trains what it claims to
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in getattr(model, part).parameters()), part
    if cuda: torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(steps):
        start = time.perf_counter(); update(); seconds.append(time.perf_counter() - start)
    mean = statistics.mean(seconds)
    return dict(step_seconds=seconds, mean_seconds=mean, ms_per_1k_tokens=mean * 1e6 / context,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None)


def train_case(spec, device='cuda', **options):
    """A training cell with the scorer's re-scoring in slices of SLICE decisions (the name token_step looks up is
    replaced in this process only)."""
    import torch
    import experiments.token_train as token_train
    from needle_task.slm.models import make_model
    torch.set_num_threads(1); torch.manual_seed(100)
    device = torch.device(device)
    if device.type == 'cpu':  # tests only; GPU cells use the native Flex kernels
        from needle_task import ssa_parallel
        ssa_parallel.FLEX_ENABLED = False
    tx, ss = configs(spec['shape'], spec['context'])
    cfg = tx if spec['kind'] == 'full' else ss
    model = make_model(cfg).to(device)
    count = lambda module: sum(p.numel() for p in module.parameters())
    scorer = count(model.scorer) if cfg['architecture'] == 'ssa' else 0
    seen, original = {}, token_train.checkpointed_batched_scorer

    def sliced(scorer, feats, mem, cfg):
        seen['decisions'] = mem.E
        return original(scorer, feats, mem, cfg, max_batch_steps=SLICE)
    token_train.checkpointed_batched_scorer = sliced
    try:
        timed = train_cell(model, spec['kind'], spec['context'], device, **options)
    finally:
        token_train.checkpointed_batched_scorer = original
    return dict(spec=spec, config=cfg, parameters=count(model), scorer_parameters=scorer, scorer_share=scorer / count(model),
                scorer_width=cfg.get('scorer', {}).get('dim'), readable_tokens=(MEMORY + WINDOW + 1) * CHUNK,
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu', **timed,
                slice=SLICE if spec['kind'] != 'full' else None, **seen)


def copied_bytes(fast, model):
    """Bytes of the weights the decoder holds besides the model's own (its bf16 copies)."""
    own = {id(p) for p in model.parameters()}
    extra = {id(p): p for module in (fast.reader, getattr(fast, 'scorer', None)) if module is not None
             for p in module.parameters() if id(p) not in own}
    if id(fast.head) not in own:
        extra[id(fast.head)] = fast.head
    return sum(p.numel() * p.element_size() for p in extra.values())


def infer_case(spec, device='cuda', rows=3):
    import torch
    from needle_task.slm.fast_decode import FastSSADecoder, FastTransformerDecoder
    from needle_task.slm.models import make_model
    torch.set_num_threads(1); torch.manual_seed(100)
    device = torch.device(device); cuda = device.type == 'cuda'
    tx, ss = configs(spec['shape'], spec['context'])
    cfg, block = (tx if spec['kind'] == 'transformer' else ss), BLOCK[spec['kind']]
    model = make_model(cfg).to(device).eval()
    model.evaluation_precision = 'bfloat16' if cuda else 'float32'
    sync = lambda: torch.cuda.synchronize() if cuda else None
    used = lambda peak=False: (torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()) if cuda else 0
    generator, count = torch.Generator().manual_seed(100), lambda module: sum(p.numel() for p in module.parameters())
    scorer = count(model.scorer) if block is not None else 0
    with torch.no_grad():
        sync(); before, start = used(), time.perf_counter()
        fast = FastTransformerDecoder(model) if block is None else FastSSADecoder(model, block=block)
        sync(); build, held = time.perf_counter() - start, used() - before

        def row():
            ids = torch.randint(1, VOCAB, (1, spec['context'] - NEW), generator=generator).to(device)
            sync()
            if cuda: torch.cuda.reset_peak_memory_stats()
            base, start = used(), time.perf_counter()
            logits = fast.prefill(ids); sync()
            read, prompt_peak = time.perf_counter(), used(peak=True) - base
            if cuda: torch.cuda.reset_peak_memory_stats()
            for i in range(NEW):
                token = logits.argmax(-1, keepdim=True)
                if i + 1 < NEW: logits = fast.step(token)
            sync()
            return dict(prompt_seconds=read - start, ms_per_generated_token=(time.perf_counter() - read) * 1000 / (NEW - 1),
                        prompt_peak_mib=prompt_peak / MIB, generation_peak_mib=(used(peak=True) - base) / MIB)

        row()  # warm-up, discarded
        timed = [row() for _ in range(rows)]
    return dict(spec=spec, config=cfg, parameters=count(model), scorer_parameters=scorer, scorer_share=scorer / count(model),
                decoder=type(fast).__name__, block=block, switches=dict(graph=fast.graph, compiled=fast.compiled, flex=fast.flex),
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if cuda else 'cpu', build_seconds=build,
                decoder_held_mib=held / MIB, kv_state_mib=fast.kv.numel() * fast.kv.element_size() / MIB,
                weight_copy_mib=copied_bytes(fast, model) / MIB, rows=timed,
                **{key: statistics.median(r[key] for r in timed) for key in timed[0]})


def write(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(path)


def cell(spec, path):
    try:
        result = dict((train_case if spec['mode'] == 'train' else infer_case)(spec), status='ok')
    except Exception as error:
        status = 'oom' if 'out of memory' in str(error).lower() else 'failed'
        result = dict(spec=spec, status=status, error=f'{type(error).__name__}: {error}'[:2000])
        print(result['error'], flush=True)
    write(path, result)


def suite(out, cells, timeout):
    """Run every cell not yet finished, each in its own process, then write summary.csv in cell order."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (mode,) = {c['mode'] for c in cells}
    columns = COLUMNS[mode]
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for spec in cells:
        path = out / f"{spec['id']}.json"
        if not path.exists():  # otherwise it finished before a restart
            with (out / f"{spec['id']}.log").open('wb') as log:
                try:
                    code = subprocess.run([sys.executable, __file__, 'cell', json.dumps(spec), str(path)],
                                          stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    code = 'timeout'
            if not path.exists():
                write(path, dict(spec=spec, status='timeout' if code == 'timeout' else 'failed', returncode=code))
        result = json.loads(path.read_text())
        print(spec['id'], result['status'], *(result.get(c, '') for c in PRINTED[mode]), flush=True)
    with (out / 'summary.csv').open('w', newline='') as handle:
        table = csv.writer(handle); table.writerow(('commit', *columns))
        for spec in cells:
            result = json.loads((out / f"{spec['id']}.json").read_text())
            table.writerow((commit, spec['id'], *(result.get(column, '') for column in columns[1:])))


if __name__ == '__main__':
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TORCHINDUCTOR_COMPILE_THREADS='1')
    if sys.argv[1] == 'cell':
        cell(json.loads(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument('--cells', required=True, help='comma-separated cell ids, run in this order')
        parser.add_argument('--timeout', type=int, required=True, help='seconds per cell')
        parser.add_argument('--output', required=True)
        args = parser.parse_args()
        suite(args.output, [parse(id) for id in args.cells.split(',')], args.timeout)
