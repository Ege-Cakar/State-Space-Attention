"""Checkpoint-backed W&B history. Only a committed checkpoint may publish metrics.

The full journal survives cloud lag and partial uploads. W&B's next internal step
selects the missing suffix on restart; global_step remains the training x-axis.
One process owns a run/checkpoint. Historical, pre-journal rows need a separate audit.
"""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import json

from .resume import mark_done, rng_state, save_resume, set_rng_state


def run_identity(path, checkpoint, mode):
    """Persist an identity even if initialization is interrupted before epoch zero."""
    import torch
    from wandb.sdk.lib import runid   # wandb.util.generate_id is gone in wandb 0.30 (native runtime)
    if checkpoint:
        return checkpoint.get("wandb_id")
    intent = path.with_suffix(".wandb-id.pt")
    if mode != "never" and not path.exists() and intent.exists():
        return torch.load(intent, weights_only=False)["wandb_id"]
    run_id = runid.generate_id()
    save_resume(intent, {"wandb_id": run_id})
    return run_id


def local_history(directory, run_id):
    """Read SDK records without modifying a run file or contacting W&B (SDK 0.27.2)."""
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto.wandb_internal_pb2 import Record
    rows = {}
    for path in sorted(Path(directory).glob(f"*-{run_id}/run-{run_id}.wandb")):
        ds = DataStore()
        # SDK open_for_scan uses r+b; explicitly open read-only instead.
        with path.open("rb") as f:
            ds._fp, ds._size_bytes, ds._opened_for_scan = f, path.stat().st_size, True
            ds._read_header()
            while ds._index < ds._size_bytes:
                data = ds.scan_data()
                if data is None:
                    break
                record = Record()
                record.ParseFromString(data)
                if not record.HasField("history"):
                    continue
                row = {i.key or ".".join(i.nested_key): json.loads(i.value_json)
                       for i in record.history.item}
                step = row.pop("_step")
                # W&B-owned timing is not training data and differs across resumed segments.
                row = {k: v for k, v in row.items() if not k.startswith("_")}
                if step in rows and json.dumps(rows[step], sort_keys=True) != json.dumps(row, sort_keys=True):
                    raise RuntimeError(f"Conflicting local W&B histories at step {step}; audit before resuming")
                rows[step] = row
    return rows


def legacy_history(checkpoint, directory, run_id):
    """Recover a provable committed prefix; refuse gaps or interrupted/repeated epochs."""
    rows = local_history(directory, run_id)
    epoch, global_step = checkpoint["epoch"], checkpoint["loop"]["step"]
    boundaries = [s for s, r in rows.items() if r.get("epoch") == epoch
                  and r.get("global_step") == global_step]
    if len(boundaries) != 1:
        raise RuntimeError("Cannot identify the checkpoint epoch in local W&B records; audit before resuming")
    end = boundaries[0] + 1
    if any(s not in rows for s in range(end)):
        raise RuntimeError("Local W&B history has gaps before the checkpoint; audit before resuming")
    prefix = [rows[s] for s in range(end)]
    steps = [r["global_step"] for r in prefix if "global_step" in r]
    if steps != sorted(steps):
        raise RuntimeError("Legacy W&B history repeats interrupted training; audit/rewind before resuming")
    print(f"[wandb] recovered {end} checkpoint-backed rows from local SDK files", flush=True)
    return {"start_step": 0, "rows": prefix}


@contextmanager
def preserve_rng():
    state = rng_state()
    try:
        yield
    finally:
        set_rng_state(state)


def snapshot(value):
    """Keep LM sample tables independent of W&B's temporary media files."""
    import wandb
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, wandb.Table):
        return {"_ssa_wandb_table": {"columns": deepcopy(value.columns), "data": deepcopy(value.data)}}
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(snapshot(v) for v in value)
    return deepcopy(value)


def materialize(value):
    if isinstance(value, dict):
        if set(value) == {"_ssa_wandb_table"}:
            import wandb
            return wandb.Table(**deepcopy(value["_ssa_wandb_table"]))
        return {k: materialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(materialize(v) for v in value)
    return deepcopy(value)


class CheckpointedRun:
    def __init__(self, raw, checkpoint):
        self.raw = raw
        self.epoch = (checkpoint or {}).get("epoch", 0)
        self.next_step = int(raw.step)
        self.history = deepcopy((checkpoint or {}).get("wandb_history"))
        if self.history is None:
            self.history = (legacy_history(checkpoint, raw.settings.wandb_dir, raw.id) if checkpoint
                            else {"start_step": 0, "rows": []})
        self.committed = len(self.history["rows"])
        start = self.history["start_step"]
        # Offline W&B starts a new local file; replay the whole committed journal.
        if raw.settings.mode == "offline":
            self.next_step = start
        if not start <= self.next_step <= start + self.committed:
            raise RuntimeError("W&B history is outside the checkpoint journal; audit/repair it before resuming")

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def log(self, data):
        self.history["rows"].append(snapshot(data))

    def publish(self):
        with preserve_rng():
            start = self.history["start_step"]
            while self.next_step < start + self.committed:
                self.raw.log(materialize(self.history["rows"][self.next_step - start]),
                             step=self.next_step, commit=True)
                self.next_step += 1

    def checkpoint(self, path, payload, *, training_complete=False, finished=False):
        history = {**self.history, "training_complete": training_complete, "finished": finished}
        save_resume(path, {**payload, "wandb_history": history})
        self.history = history
        self.committed = len(history["rows"])
        self.epoch = payload["epoch"]
        self.publish()


def checkpoint_training(path, payload, run, **status):
    if isinstance(run, CheckpointedRun):
        run.checkpoint(path, payload, **status)
    else:
        save_resume(path, payload)


@contextmanager
def journal_context(raw, path, checkpoint):
    with raw:
        run = CheckpointedRun(raw, checkpoint)
        if checkpoint and "wandb_history" in checkpoint:
            run.publish()
        yield run
        if len(run.history["rows"]) != run.committed:
            raise RuntimeError("Uncheckpointed W&B metrics at successful exit")
    if run.history.get("finished"):
        mark_done(path, run.epoch)


def main():
    """Read-only migration check; cloud_next_step is W&B's _step + 1, not global_step."""
    import argparse
    import torch
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--wandb-dir', required=True, type=Path)
    parser.add_argument('--cloud-next-step', type=int)
    args = parser.parse_args()
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if ck.get('done') and 'wandb_history' not in ck:
        parser.error('Legacy completed stub has no run identity/history; audit its SDK logs separately')
    history = ck.get('wandb_history')
    if history is None:
        history = legacy_history(ck, args.wandb_dir, ck['wandb_id'])
    end = history['start_step'] + len(history['rows'])
    if args.cloud_next_step is not None and not history['start_step'] <= args.cloud_next_step <= end:
        parser.error('Cloud history is outside the committed prefix; audit/rewind before resuming')
    print(json.dumps({'wandb_id': ck['wandb_id'], 'epoch': ck['epoch'],
                      'committed_next_step': end, 'rows': len(history['rows']),
                      'missing_cloud_rows': None if args.cloud_next_step is None else end - args.cloud_next_step}))


if __name__ == '__main__':
    main()
