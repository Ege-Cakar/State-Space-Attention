"""The alias bimodality fix arms (2026-08-19): mixed chain length (a --chain-length range —
existing Range machinery) and the two-phase chain curriculum (E-ladder at chain 1, then one
stage per hop depth). Pins the ladder's endpoints and the guards."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from needle_task.config import DataConfig
from needle_task.data import generate_example
from needle_task.train import Curriculum


def _alias(**kw):
    base = dict(task="alias_chain", haystack="noise_text", alias_marker="abc", num_pairs=8,
                num_triggered=2, key_length=3, value_length=2, chain_length=3, hop_gap=(2, 6),
                pair_gap=(0, 8), query_predictability=1.0, train_examples=64, seed=11)
    return DataConfig(**{**base, **kw})


def test_mixed_chain_generator_draws_all_lengths():
    cfg = _alias(chain_length=(1, 3))
    lens = set()
    for i in range(200):
        ex = generate_example(cfg, random.Random(cfg.seed + i))
        hops = len(ex.answer) // cfg.key_length              # answer = chain of names
        lens.add(hops)
    assert lens == {1, 2, 3}, f"answer carries chain_length names; saw name-counts {lens}"
    print("mixed chain ok (range draws every depth; answers scale with depth)")


def test_chain_curriculum_ladder():
    cfg = _alias()
    cur = Curriculum.for_chain(cfg, 8, 16, 1, 0.8, 40)
    chains = [s["chain_length"] for s in cur.stages]
    assert chains[-2:] == [2, 3], "one stage per added hop, ending at the target depth"
    assert set(chains[:-2]) == {1}, "phase 1 runs entirely at chain length 1"
    pairs = [s.get("num_pairs") for s in cur.stages]
    assert pairs[-1] == 8 and pairs[-2] == 8, "depth stages run at the full pair count"
    assert all(p <= 8 for p in pairs[:-2]), "phase 1 is the E-ladder over pairs"
    for cur.stage in range(len(cur.stages)):
        assert cur.is_task_stage, "every chain-curriculum stage gates on the task metric"
    print(f"chain curriculum ladder ok: pairs {pairs[:-2]} @ chain 1, then chains {chains[-2:]}")


def test_guards():
    try:
        Curriculum.for_chain(_alias(task="khop", context_length=100, payload_vocab_size=4),
                             8, 16, 1, 0.8, 40)
        raise AssertionError("non-alias task must refuse")
    except ValueError:
        pass
    try:
        Curriculum.for_chain(_alias(chain_length=1), 8, 16, 1, 0.8, 40)
        raise AssertionError("target depth < 2 must refuse")
    except ValueError:
        pass
    from token_train import parse_args, validate_args
    saved, sys.argv = sys.argv, ["t", "--task", "khop", "--chain-curriculum"]
    try:
        try:
            validate_args(parse_args())
            raise AssertionError("token_train guard must refuse chain-curriculum off alias")
        except ValueError:
            pass
    finally:
        sys.argv = saved
    print("guards ok (task + depth + trainer)")


@pytest.mark.parametrize('task,options',[
    ('lm_text',['--curriculum']),('lm_vt',['--curriculum']),('ruler_vt',['--curriculum']),
    ('copy',['--curriculum','--no-curriculum-evict']),
    ('alias_chain',['--curriculum','--no-curriculum-evict','--chain-curriculum']),
    ('copy',['--curriculum-evict']),
])
def test_nominal_memory_pin_accepts_enabled_curriculum(task,options):
    from token_train import parse_args, validate_args
    args = parse_args(['--task',task,'--curriculum-mem-chunks','30','--mem-chunks','53',*options])
    validate_args(args)
    assert args.curriculum and args.curriculum_mem_chunks == 30 and args.mem_chunks == 53


@pytest.mark.parametrize('options,value,message',[
    (['--no-curriculum-evict'],'30','needs --curriculum'),
    (['--curriculum'],'0','must be positive'),
    (['--curriculum'],'-1','must be positive'),
])
def test_nominal_memory_pin_rejects_inactive_or_nonpositive(options,value,message):
    from token_train import parse_args, validate_args
    args = parse_args(['--task','lm_vt','--curriculum-mem-chunks',value,*options])
    with pytest.raises(ValueError,match=message):
        validate_args(args)


if __name__ == "__main__":
    test_mixed_chain_generator_draws_all_lengths()
    test_chain_curriculum_ladder()
    test_guards()
