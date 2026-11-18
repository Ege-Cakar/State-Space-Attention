"""Materialize WikiText-103 (raw) into the <|endoftext|>-separated .txt the lm_text/lm_vt
loader already reads. Articles are split on level-1 headers ( = Title = ), filtered to
>= MIN_CHARS so every example fills its context at the lengths we train/eval (2.5k-10k) with
one real article — no packing. Run once locally and once on the cluster (HF download), or scp
the output. Doc-disjoint train/val/test split still happens in the loader (mod-10 by index).

    uv run --no-sync --with datasets python experiments/data_prep/prepare_wikitext.py [MIN_CHARS] [OUT]
"""
import re, sys
from pathlib import Path
from datasets import load_dataset

MIN_CHARS = int(sys.argv[1]) if len(sys.argv) > 1 else 2560
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/wikitext-103/wt103.txt")
hdr = re.compile(r" = [^=].* = \n")
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
arts, cur = [], []
for line in ds["text"]:
    if hdr.fullmatch(line):
        if cur: arts.append("".join(cur))
        cur = [line]
    else:
        cur.append(line)
if cur: arts.append("".join(cur))
kept = [a.strip() for a in arts if len(a) >= MIN_CHARS]
# DEDUP (order-preserving): WT-103 has duplicate article texts; without this, copies land in
# different mod-10 partitions and leak across the train/val/test split (found in the local smoke).
seen, uniq = set(), []
for a in kept:
    if a not in seen:
        seen.add(a); uniq.append(a)
dropped = len(kept) - len(uniq)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n<|endoftext|>\n".join(uniq), encoding="utf-8")
mb = OUT.stat().st_size / 2**20
print(f"wrote {len(uniq):,} unique articles (>= {MIN_CHARS} chars, dropped {dropped} dupes) -> {OUT}  ({mb:.0f} MB)")
