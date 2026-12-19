"""Paired inference for the frozen test panels and the complete-plasmid start panel.

Store threshold decisions for the shared decoder and two confidence tracks for
the upstream prokaryotic postprocessor. No reference labels enter inference.
"""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from genedetect.data import Corpus
from genedetect.engine import autocast, init, read_checkpoint, settings
from genedetect.evaluation import rows_for
from genedetect.infer import _windows
from genedetect.model import encode
from scripts.annotate import read_fasta

PANELS = ("random", "intact", "partial", "full")
MODELS = ("GENERanno", "run005", "run006")
GOLD = Path("data/external/starts101")
CONFIG = "configs/balanced_10e.json"


def records(corpus):
    cfg = settings(CONFIG)
    rows = list(rows_for(corpus, "test", PANELS))
    if any(corpus.parents[r["id"]]["group"] in cfg["exclude_groups"] for r in rows):
        raise ValueError("Reserved records found in test panel")
    gold = dict(read_fasta(GOLD / "plasmids.fasta"))
    if len(rows) != 19067 or len(gold) != 11:
        raise ValueError("Panel sizes changed")
    for key, seq in gold.items():
        rows.append(dict(id=key, panel="gold", start=0, length=len(seq)))
    return rows, gold


def plan(rows, pools, rank, limit=3_500_000):
    # A length-stratified split keeps the three panels and all long tails balanced.
    for panel in ("gold", *PANELS):
        idx = sorted(
            (i for i, r in enumerate(rows) if r["panel"] == panel), key=lambda i: -rows[i]["length"]
        )
        batch, n = [], 0
        for i in idx[rank::pools]:
            width = rows[i]["length"]
            if n + width > limit and batch:
                yield batch
                batch, n = [], 0
            batch.append(i)
            n += width
        if batch:
            yield batch


def sequence(corpus, row, gold):
    if row["panel"] == "gold":
        return gold[row["id"]], True
    p = corpus.parents[row["id"]]
    a = p["offset"] + row["start"]
    b = a + row["length"]
    if b > p["offset"] + p["length"]:
        raise ValueError("Nonlinear test window")
    return corpus.bases[a:b].tobytes().decode("ascii"), row["panel"] == "full" and p["circular"]


def layout(n, circular, width, overlap):
    # Generate the union of project windows and upstream (end-aligned, linear) windows.
    for indices in _windows(n, width, overlap, circular):
        if len(indices) > 1 and indices[0] > indices[-1]:
            yield indices, True, False
        elif n > width and len(indices) < width:
            yield indices, True, False
            yield np.arange(n - width, n), False, True
        else:
            yield indices, True, True


def load_models(corpus, root, device):
    cfg = settings(CONFIG)
    base = init(cfg, device).eval()
    models = [base]
    for name, alpha in zip(MODELS[1:], (0.2, 0), strict=True):
        model, ck = read_checkpoint(root / ("artifacts_" + name) / "best.pt", device, corpus=corpus)
        if ck["cfg"] != dict(cfg, alpha=alpha) or ck["step"] != 18500:
            raise ValueError("Unexpected checkpoint or decoder")
        if model.split != base.split or model.split != 26:
            raise ValueError("Incompatible frozen layers")
        models.append(model.eval())
    return models, cfg


@torch.inference_mode()
def infer(inputs, models, cfg, device, batch_tokens=262144):
    # Only the first 26 frozen layers are shared. Each model retains its own
    # trainable layers, norm and classifier. The original head contributes CDS only.
    ids = [np.asarray(encode(s), dtype=np.int64) for s, _ in inputs]
    sizes = [len(s) for s, _ in inputs]
    ends = np.cumsum([0, *sizes])
    buckets = defaultdict(list)
    for i, ((_, circular), n) in enumerate(zip(inputs, sizes, strict=True)):
        for idx, common, native in layout(n, circular, cfg["long_bp"], cfg["overlap"]):
            buckets[len(idx)].append((i, idx, common, native))
    channels = [2] + [5] * (len(models) - 1)
    shared = sum(channels)
    sums = np.zeros((ends[-1], shared + 2), dtype=np.float32)
    cnt = np.zeros((ends[-1], 2), dtype=np.int32)
    with autocast(device, cfg):
        for length, parts in sorted(buckets.items(), reverse=True):
            batch = max(1, min(512, batch_tokens // length))
            for a in range(0, len(parts), batch):
                part = parts[a : a + batch]
                x = np.stack([ids[i][idx] for i, idx, _, _ in part])
                h = models[0].frozen(torch.as_tensor(x, device=device))
                logits = torch.cat(
                    [m.from_frozen(h)[:, :, :c] for m, c in zip(models, channels, strict=True)], dim=2
                )
                scores = logits.float().sigmoid().cpu().numpy()
                del h, logits
                for p, (i, idx, common, native) in zip(scores, part, strict=True):
                    pos = idx + ends[i]
                    if common:
                        sums[pos, :shared] += p
                        cnt[pos, 0] += 1
                    if native:
                        sums[pos, shared:] += p[:, :2]
                        cnt[pos, 1] += 1
    if not cnt.all() or not np.isfinite(sums).all():
        raise ValueError("Incomplete or nonfinite predictions")
    sums[:, :shared] /= cnt[:, 0:1]
    sums[:, shared:] /= cnt[:, 1:2]
    if cfg["thresholds"] != [0.5] * 5 or cfg["refine"] != 0:
        raise ValueError("Packed format requires original thresholds and no refinement")
    masks = np.packbits(sums[:, :shared] > 0.5, axis=1)
    return masks, sums[:, shared:].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("qb4_runs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--pools", type=int, required=True)
    args = ap.parse_args()
    if not 0 <= args.rank < args.pools or torch.cuda.device_count() != 1:
        raise ValueError("Require one GPU per array element and a valid shard")
    args.out.mkdir(parents=True, exist_ok=False)
    corpus = Corpus("data/v1")
    rows, gold = records(corpus)
    models, cfg = load_models(corpus, args.root, "cuda")
    batches = list(plan(rows, args.pools, args.rank))
    done = 0
    print("Models", MODELS, "rank", args.rank, "batches", len(batches), flush=True)
    for b, idx in enumerate(batches):
        start = time.monotonic()
        inputs = [sequence(corpus, rows[i], gold) for i in idx]
        masks, conf = infer(inputs, models, cfg, "cuda")
        tmp = args.out / f"{b:03}.part"
        with tmp.open("wb") as f:
            np.savez(f, index=idx, masks=masks, confidence=conf)
        tmp.replace(tmp.with_suffix(".npz"))
        done += len(idx)
        print(
            f"{b + 1}/{len(batches)} {rows[idx[0]]['panel']} rows={len(idx)} total={done} "
            f"bp={len(masks)} seconds={time.monotonic() - start:.1f} peak_MiB={torch.cuda.max_memory_allocated() >> 20}",
            flush=True,
        )
    if done != sum(len(batch) for batch in batches):
        raise ValueError("Incomplete shard")
    print(f"rank={args.rank} verified_records={done}")


if __name__ == "__main__":
    main()
