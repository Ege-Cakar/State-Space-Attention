"""Killable / restartable training (every trainer must survive a
kill and continue as the SAME run).

Three pieces shared by experiments/token_train.py and needle_task/train.py:
  * periodic full-state checkpoints (every --ckpt-every epochs) written atomically to
    <save_dir>/<wandb_name>.resume.pt;
  * a graceful-stop request — SIGUSR1/SIGTERM delivered to the trainer, or the stop file named by
    the SSA_STOP_FILE env var: the trainer finishes the current epoch, checkpoints, marks the wandb
    run preempting and exits with EXIT_PREEMPTED, so no runner or generator mistakes it for a finished row;
  * --resume auto|never|must: auto picks the checkpoint up when present (and not a done-stub),
    restores every loop-carried state and rejoins the same wandb run id.
Exactness contract: a resumed run reproduces the uninterrupted run (tests/test_resume.py) — hence
the DataLoader shuffle generator and every RNG stream are part of the saved state."""

from __future__ import annotations

import os
import random
import signal
import sys
from pathlib import Path

EXIT_PREEMPTED = 75                      # EX_TEMPFAIL: "come back later" — never a finished row
_STOP = {"requested": False, "why": ""}


def install_stop_handlers() -> None:
    def handler(signum, frame):
        _STOP["requested"], _STOP["why"] = True, f"signal {signum}"
        print(f"[resume] {signal.Signals(signum).name} received: checkpoint at the end of this epoch, "
              f"then exit {EXIT_PREEMPTED}", flush=True)
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, handler)


def stop_requested() -> str | None:
    """Reason string when a graceful stop is pending (signal or stop file), else None."""
    if _STOP["requested"]:
        return _STOP["why"]
    f = os.environ.get("SSA_STOP_FILE")
    if f and Path(f).exists():
        return f"stop file {f}"
    return None


def resume_path(save_dir: str | None, name: str | None) -> Path | None:
    return Path(save_dir) / f"{name}.resume.pt" if save_dir and name else None


def rng_state() -> dict:
    import torch
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(st: dict) -> None:
    import torch
    random.setstate(st["python"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def loader_gen_state(loader):
    return loader.generator.get_state() if getattr(loader, "generator", None) is not None else None


def set_loader_gen_state(loader, st) -> None:
    if st is not None and getattr(loader, "generator", None) is not None:
        loader.generator.set_state(st)


def save_resume(path: Path, payload: dict) -> None:
    """Atomic: a kill mid-write leaves the previous checkpoint intact."""
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def load_resume(path: Path | None, mode: str) -> dict | None:
    """mode: never -> None; auto -> the checkpoint if present and not a done-stub; must -> error
    unless a live checkpoint exists."""
    import torch
    if mode == "never" or path is None:
        if mode == "must":
            raise FileNotFoundError("--resume must: no --save-dir/--wandb-name to locate a checkpoint")
        return None
    if not path.exists():
        if mode == "must":
            raise FileNotFoundError(f"--resume must: {path} not found")
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("done"):
        if mode == "must":
            raise RuntimeError(f"--resume must: {path} is a completed run's stub (epoch {ck.get('epoch')})")
        print(f"[resume] {path.name} marks a COMPLETED run (epoch {ck.get('epoch')}); starting fresh "
              "(a deliberate rerun never silently resumes a finished run)", flush=True)
        return None
    print(f"[resume] found {path.name} at epoch {ck['epoch']} (wandb id {ck.get('wandb_id')})", flush=True)
    return ck


def done_marker(path: Path) -> Path:
    """<save_dir>/<wandb_name>.done: a cheap launcher-side sign that this row finished."""
    return path.with_name(path.name.replace(".resume.pt", ".done"))


def mark_done(path: Path | None, epoch: int) -> None:
    """Drop optimizer/model tensors; retain the run identity and committed metric journal."""
    if path is not None and path.exists():
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        save_resume(path, {"done": True, "epoch": epoch,
                           **{k: ck[k] for k in ("wandb_id", "wandb_history") if k in ck}})
        done_marker(path).write_text(f"epoch {epoch}\n")


def observe_preemption(run) -> str | None:
    """Notice the launcher's stop file during an epoch; still stop only after checkpointing."""
    why = stop_requested()
    if why and run is not None and not getattr(run, "_ssa_preempting", False):
        try:
            run.mark_preempting()
        except Exception as e:
            print(f"[resume] W&B preemption marker failed ({e}); still checkpointing", flush=True)
        run._ssa_preempting = True
    return why


def finish_preempted(run, why: str) -> None:
    if run is not None:
        try:
            run.mark_preempting()
        except Exception as e:                                 # older wandb: fall through
            print(f"[resume] mark_preempting unavailable ({e})", flush=True)
    print(f"[resume] checkpointed; exiting {EXIT_PREEMPTED} ({why}) — resubmit resumes this run", flush=True)
    sys.stdout.flush()
    sys.exit(EXIT_PREEMPTED)
