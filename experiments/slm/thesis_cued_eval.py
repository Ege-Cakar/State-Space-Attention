"""Correct final cued-copy evaluations of completed FIFO/random checkpoints, without training."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from experiments import token_train
from experiments.slm.thesis_eval import data_config
from needle_task.data import CharTokenizer
from needle_task.ssa_semi import build_semi_model
from needle_task.train import Curriculum, final_generation_dataset, model_config


def evaluate_checkpoint(path, *, device, seed, expected_id, expected_sha256):
    path = Path(path)
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if digest != expected_sha256:
            raise ValueError('Checkpoint SHA256 differs from the preflight manifest')
        source.seek(0)
        ck = torch.load(source, map_location='cpu', weights_only=True)
    args = argparse.Namespace(**ck['args'])
    if args.wandb_name != path.stem or Path(args.save_dir).resolve() != path.parent.resolve():
        raise ValueError('Saved run name/directory differs from the checkpoint path')
    if (args.task != 'cued_copy' or args.scorer_mode != 'semi'
            or args.evict_mode not in ('recency', 'random')):
        raise ValueError('Require a cued-copy FIFO or random semi-reader checkpoint')
    if args.oracle_membership or args.no_flex:
        raise ValueError('Correction requires the selected non-oracle, automatic-reader policy')
    if not args.curriculum or not args.curriculum_evict or args.chain_curriculum:
        raise ValueError('Require the selected eviction curriculum')
    marker = path.with_suffix('.done')
    if not marker.exists():
        raise ValueError('Require a completed checkpoint with its durable journal')
    stub = torch.load(path.with_suffix('.resume.pt'), map_location='cpu', weights_only=True)
    history = stub['wandb_history']
    if stub['wandb_id'] != expected_id:
        raise ValueError('Journal identity differs from the preflight manifest')
    if not stub.get('done') or not history.get('finished'):
        raise ValueError('Require a completed checkpoint with its durable journal')
    if marker.read_text().strip() != f"epoch {stub['epoch']}":
        raise ValueError('Completion marker and journal disagree')
    rows = history['rows']
    final = [r for r in rows if 'final/generation_exact' in r][-1]
    terminal = [r for r in rows if r.get('epoch') == stub['epoch'] and 'train/stage' in r]
    if len(terminal) != 1:
        raise ValueError('Require one committed terminal curriculum-stage record')
    cfg = data_config(args)
    tok = CharTokenizer(cfg)
    cur = Curriculum.for_evictions(cfg, args.chunk_size,
        args.curriculum_mem_chunks or args.mem_chunks, args.window_chunks,
        args.stage_gate, args.stage_max_epochs)
    dataset = final_generation_dataset(cfg, cur, tok)
    if dataset.cfg.context_length != cfg.context_length:
        raise ValueError('Final curriculum stage disagrees with the requested context')
    if not 0 < args.generation_examples <= len(dataset):
        raise ValueError('Generation count must fit the validation split')
    model, scorer = build_semi_model(pad_id=tok.pad_id,
        score_ema=args.score_ema, score_norm=args.score_norm,
        scorer_dim=args.scorer_dim, scorer_layers=args.scorer_layers,
        scorer_age_gain=args.scorer_age_gain, scorer_pos_feats=args.scorer_pos_feats,
        **model_config(args, tok.vocab_size))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    scorer.load_state_dict(ck['scorer_state_dict'], strict=True)
    model.to(device).eval()
    mask = token_train.recency_mask_fn if args.evict_mode == 'recency' else token_train.random_mask_fn
    data_digest = hashlib.sha256()
    for i in range(args.generation_examples):
        item = dataset[i]
        data_digest.update(item['input_ids'].numpy().tobytes())
        data_digest.update(item['answer_mask'].numpy().tobytes())
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    start = time.monotonic()
    stats = {}
    exact = token_train.evaluate_generation(model, dataset, tok, device,
        args.generation_examples, lambda ids: mask(model, ids), stats=stats)
    metrics = dict(generation_exact=exact,
        generation_pos_acc=stats['pos_hit'] / stats['pos_n'],
        generation_pos_acc_live=stats['live_hit'] / stats['live_n'])
    snapshot = Path(__file__).resolve().parents[2] / 'SNAPSHOT.json'
    return dict(checkpoint=str(path.resolve()), checkpoint_sha256=digest,
        wandb_id=stub['wandb_id'], name=args.wandb_name, epoch=stub['epoch'],
        training_stage=terminal[0]['train/stage'], training_context=terminal[0]['train/stage_len'],
        target_stage=len(cur.stages)-1, dataset_config=asdict(dataset.cfg), split='val',
        dataset_sha256=data_digest.hexdigest(), examples=args.generation_examples,
        eviction_policy=args.evict_mode, evaluation_seed=seed, kv_dtype=args.kv_dtype,
        original_generation_exact=final['final/generation_exact'], metrics=metrics,
        position_counts=stats, elapsed_s=time.monotonic()-start,
        torch_version=torch.__version__, device=str(device),
        gpu=torch.cuda.get_device_name() if str(device).startswith('cuda') else None,
        evaluation_snapshot=json.loads(snapshot.read_text())['snapshot'] if snapshot.exists() else None,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--expected-id', required=True)
    p.add_argument('--expected-sha256', required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = evaluate_checkpoint(args.checkpoint, device=args.device, seed=args.seed,
        expected_id=args.expected_id, expected_sha256=args.expected_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
