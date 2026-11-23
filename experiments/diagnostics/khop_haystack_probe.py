"""What an SSA model trained on k-hop inside 8K inputs keeps in memory.

For the first --rows rows of each paired test set: one teacher-forced forward over prompt + reference answer in
evaluation mode (phase None, bf16 autocast, as evaluate._forward), reading the resident chunk ids (Membership.residents:
chunk step k reads residents[:, k]) at the 17 chunk steps that predict answer tokens (chunks 495-511 of 512). Per row:
block coverage (resident block chunks / block chunks) at the first answer step and over all 17, the resident chunk ids
at the first answer step, and, from the model's evaluation (--evaluation: the directory of its eval/haystack config),
whole-answer exact match and answer-token accuracy excluding the null symbol '~'. The summary splits that accuracy by
whether the whole block stayed resident at every answer step.

python experiments/diagnostics/khop_haystack_probe.py --checkpoint CK --test-start D --test-uniform D --evaluation E
    --tokenizer TOK [--rows 192] --output OUT
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
SPLITS, CHUNK, ANSWER, CONTEXT = ('test-start', 'test-uniform'), 16, 256, 8192
STEPS = range((CONTEXT-ANSWER-1)//CHUNK, CONTEXT//CHUNK)  # chunks holding the positions that predict answer tokens


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('checkpoint', 'test-start', 'test-uniform', 'evaluation', 'tokenizer', 'output'): p.add_argument('--'+name, required=True)
    p.add_argument('--rows', type=int, default=192)
    a = p.parse_args(argv)
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from needle_task.slm import evaluate
    from needle_task.slm.data import ExampleCorpus
    from needle_task.slm.khop_data import symbol_proof
    from needle_task.slm.launch import configure_kernel_cache
    configure_kernel_cache()
    null = symbol_proof(AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True))['mapping']['~']
    model, _ = evaluate.load_checkpoint_model(a.checkpoint, device='cuda', context_limit=CONTEXT)
    model.eval(); rows, summary = [], {}
    mean = lambda xs: sum(xs)/max(1, len(xs))
    for split in SPLITS:
        corpus = ExampleCorpus(getattr(a, split.replace('-', '_')), verify=True)
        with open(corpus.root/corpus.manifest['records']['path']) as f:
            meta = [json.loads(line)['haystack'] for _, line in zip(range(a.rows), f)]
        predictions = {r['index']: r for r in json.loads(Path(a.evaluation, f'{split}.json').read_text())['predictions']}
        for i in range(a.rows):
            start, stop = int(corpus.offsets[i]), int(corpus.offsets[i+1])
            ids = torch.as_tensor(np.asarray(corpus.tokens[start:stop], dtype=np.int64), device='cuda')[None]
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                _, mem, *_ = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool), phase=None, return_aux=True)
            h = meta[i]; block = set(range(h['block_offset']//CHUNK, (h['block_offset']+h['block_tokens']-1)//CHUNK+1))
            resident = [sorted(c for c in mem.residents[0, k].tolist() if c >= 0) for k in STEPS]
            cover = [len(block & set(r))/len(block) for r in resident]
            pred, ref = predictions[i]['prediction'], predictions[i]['reference']
            rows.append(dict(split=split, row=i, hops=h['hops'], block_chunks=sorted(block), exact=pred == ref,
                             nonnull_tokens=sum(b != null for b in ref), correct_nonnull_tokens=sum(x == b != null for x, b in zip(pred, ref)),
                             first_step_coverage=cover[0], mean_coverage=mean(cover), min_coverage=min(cover),
                             first_step_resident=resident[0]))
        part = [r for r in rows if r['split'] == split]
        accuracy = lambda rs: sum(r['correct_nonnull_tokens'] for r in rs)/max(1, sum(r['nonnull_tokens'] for r in rs))
        kept = [r for r in part if r['min_coverage'] == 1]; lost = [r for r in part if r['min_coverage'] < 1]
        summary[split] = dict(
            rows=len(part), exact=mean([r['exact'] for r in part]),
            first_step_coverage=mean([r['first_step_coverage'] for r in part]),
            full_block_resident_all_steps=mean([r['min_coverage'] == 1 for r in part]),
            coverage_when_correct=mean([r['mean_coverage'] for r in part if r['exact']]),
            coverage_when_wrong=mean([r['mean_coverage'] for r in part if not r['exact']]),
            resident_chunks=mean([len(r['first_step_resident']) for r in part]),
            resident_among_first_17_chunks=mean([sum(c < 17 for c in r['first_step_resident']) for r in part]),
            median_resident_chunk=mean([float(np.median(r['first_step_resident'])) for r in part]),
            nonnull_token_accuracy=accuracy(part), rows_block_kept=len(kept), nonnull_token_accuracy_block_kept=accuracy(kept),
            rows_block_lost=len(lost), nonnull_token_accuracy_block_lost=accuracy(lost))
        print(split, json.dumps(summary[split]), flush=True)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    Path(a.output, 'rows.json').write_text(json.dumps(rows)); Path(a.output, 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
