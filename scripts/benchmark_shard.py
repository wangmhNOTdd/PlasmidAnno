"""Run only checkpoint inference on Qb4. Keep test annotations and scoring local."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch

from genedetect.data import Corpus
from genedetect.engine import read_checkpoint, settings
from scripts.bench_predict import CONFIG, records
from scripts.benchmark_reference import fingerprint


def write_shard(out, rank, pools, rows, gold, digest, stream):
    from scripts.benchmark import batches

    if not 0 <= rank < pools:
        raise ValueError("Invalid shard")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rank-{rank}.jsonl.gz"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".part")
    start = time.monotonic()
    with gzip.open(tmp, "xt", compresslevel=2) as f:
        print(
            json.dumps(
                dict(rank=rank, pools=pools, checkpoint=digest, inputs=fingerprint([rows, gold]))
            ),
            file=f,
        )
        iterator = iter(stream)
        n = 0
        for batch in batches(rows, pools, rank):
            for expected in batch:
                i, _, calls = next(iterator)
                if i != expected:
                    raise ValueError("Wrong input index")
                print(json.dumps([i, [[c["start"], c["end"], c["channel"]] for c in calls]]), file=f)
                n += 1
            print(
                f"rank={rank} panel={rows[batch[0]]['panel']} inputs={n} seconds={time.monotonic() - start:.1f}",
                flush=True,
            )
        if next(iterator, None) is not None or not n:
            raise ValueError("Unexpected number of predictions")
    tmp.replace(path)


def read_shards(root, rows, gold, digest, name):
    from scripts.benchmark import batches

    paths = list(root.glob("rank-*.jsonl.gz"))
    pools = len(paths)
    if not paths:
        raise ValueError("Missing predictions")
    inputs = fingerprint([rows, gold])
    for rank in range(pools):
        with gzip.open(root / f"rank-{rank}.jsonl.gz", "rt") as f:
            if json.loads(f.readline()) != dict(
                rank=rank, pools=pools, checkpoint=digest, inputs=inputs
            ):
                raise ValueError("Different checkpoint, inputs or shard count")
            for batch in batches(rows, pools, rank):
                for expected in batch:
                    i, calls = json.loads(f.readline())
                    if i != expected:
                        raise ValueError("Missing or reordered predictions")
                    yield i, name, [dict(start=a, end=b, channel=c) for a, b, c in calls]
            if f.read().strip():
                raise ValueError("Extra predictions")


def main():
    from scripts.benchmark import neural

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--pools", type=int, required=True)
    args = p.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one GPU per array element")
    corpus = Corpus("data/v1")
    rows, gold = records(corpus)
    model, ck = read_checkpoint(args.checkpoint, "cuda", corpus=corpus)
    if not set(settings(CONFIG)["exclude_groups"]) <= set(ck["cfg"].get("exclude_groups", [])):
        raise ValueError("Missing holdout groups")
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    print(f"step={ck['step']} checkpoint={digest} rank={args.rank}")
    stream = neural(
        corpus,
        rows,
        gold,
        model.eval(),
        ck["cfg"],
        "cuda",
        "checkpoint",
        rank=args.rank,
        pools=args.pools,
    )
    write_shard(args.out, args.rank, args.pools, rows, gold, digest, stream)
    print(f"peak_MiB={torch.cuda.max_memory_allocated() >> 20}")


if __name__ == "__main__":
    main()
