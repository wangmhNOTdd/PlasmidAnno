"""Train a five-channel coverage model. CUDA must be requested explicitly."""

import argparse
import json
import os
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from genedetect.data import Corpus
from genedetect.engine import (
    base_digest,
    init,
    make_sampler,
    optimizer,
    read_checkpoint,
    save,
    settings,
    update,
    validate,
)
from genedetect.evaluation import evaluate, summary, write_report
from genedetect.parallel import FrozenCache, world
from genedetect.validation import validate_full, validation_rows


def run(cfg, device, out, resume=False, until=None, prefetch=False):
    rank, size = world()
    if cfg["accumulate"] % size:
        raise ValueError("accumulate must be divisible by world size")
    validate(cfg)
    stop = cfg["steps"] if until is None else until
    if not 1 <= stop <= cfg["steps"]:
        raise ValueError("--until must be in [1, steps]")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this PyTorch installation")
    out = Path(out)
    last = out / "last.pt"
    corpus = Corpus(cfg["data"])
    sampler = make_sampler(corpus, cfg)
    full = cfg.get("sampler") == "coverage"
    if full:
        nval = len(validation_rows(corpus, cfg))
        if rank == 0:
            print(
                f"Full validation records={nval} each epoch, tiles={sampler.tiles} events={sampler.events}",
                flush=True,
            )
    if resume:
        model, ckpt = read_checkpoint(last, device, corpus=corpus)
        if ckpt["cfg"] != cfg:
            raise ValueError("Cannot resume with a different configuration")
        opt = optimizer(model, cfg)
        opt.load_state_dict(ckpt["optimizer"])
        start, best, base_hash = ckpt["step"], ckpt["best"], ckpt["base_hash"]
        del ckpt
        if start >= stop:
            raise ValueError("Run already at or past --until")
    else:
        if rank == 0 and out.exists() and any(out.iterdir()):
            raise ValueError("Run directory is not empty. Use --resume or a new --out.")
        out.mkdir(parents=True, exist_ok=True)
        base_hash = base_digest(cfg)
        model = init(cfg, device)
        opt = optimizer(model, cfg)
        start, best = 0, None
        if rank == 0:
            write_report(out / "config.json", cfg)
            write_report(
                out / "run.json",
                dict(
                    base_hash=base_hash,
                    corpus=corpus.digest,
                    torch=str(torch.__version__),
                    world_size=size,
                    prefetch=prefetch,
                    device=str(device),
                    parameters=sum(p.numel() for p in model.parameters()),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                ),
            )
    if size > 1:
        with torch.no_grad():
            for param in model.parameters():
                if param.requires_grad:
                    dist.broadcast(param, src=0)
    cache = None
    log_file = (out / "steps.jsonl").open("a", buffering=1) if rank == 0 else nullcontext()
    started = time.monotonic()
    with log_file as log:
        for step in range(start + 1, stop + 1):
            if prefetch and cache is None:
                end = (
                    min(stop, ((step - 1) // cfg["validate_every"] + 1) * cfg["validate_every"])
                    if full
                    else stop
                )
                cache = FrozenCache(model, sampler, cfg, device, end)
            features = cache.get(step) if cache else None
            stats = update(model, opt, corpus, sampler, cfg, device, step, features)
            validate_now = step % cfg["validate_every"] == 0 or step == cfg["steps"]
            if full and validate_now:
                # Release the training prefix cache on every rank before validation.
                features = cache = None
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
                t0 = time.monotonic()
                result = validate_full(model, corpus, cfg, device)
                stats["val_seconds"] = time.monotonic() - t0
            if rank:
                continue
            if validate_now:
                if full:
                    epoch = step // cfg["validate_every"]
                    result.update(step=step, epoch=epoch, corpus=corpus.digest)
                    stats["validation"] = result["summary"]
                    score = stats["validation"]["score"]
                    stats["epoch"] = epoch
                    save(
                        out / f"epoch-{epoch:02d}.pt",
                        model,
                        cfg,
                        corpus.digest,
                        base_hash,
                        step,
                        best=max(score, best) if best is not None else score,
                    )
                    write_report(out / f"val-{epoch:02d}.json", result)
                else:
                    result = evaluate(model, corpus, cfg, device, "val", ["monitor"])
                    stats["monitor"] = summary(result, cfg["tasks"])
                    score = stats["monitor"]["macro"]
                    write_report(out / f"monitor-{step}.json", result)
                if score is not None and (best is None or score > best):
                    best = score
                    save(out / "best.pt", model, cfg, corpus.digest, base_hash, step, best=best)
            if validate_now or step == stop or step % (250 if full else 50) == 0:
                save(last, model, cfg, corpus.digest, base_hash, step, opt, best)
            stats["seconds_per_update"] = (time.monotonic() - started) / (step - start)
            if torch.device(device).type == "cuda":
                stats["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
            text = json.dumps(stats, allow_nan=False)
            print(text, file=log)
            if validate_now or step == stop or step == 1 or step % (100 if full else 10) == 0:
                print(text, flush=True)

    if size > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v1.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--until", type=int, help="Stop early at this update, preserving the original schedule"
    )
    parser.add_argument("--alpha", type=float, help="Use 0 for matched supervised control")
    parser.add_argument("--tiny", action="store_true", help="Two-step random encoder check only")
    parser.add_argument("--prefetch", action="store_true", help="Batch the frozen prefix on CUDA")
    a = parser.parse_args()
    cfg = settings(a.config)
    if a.tiny and cfg.get("sampler") == "coverage":
        parser.error("Use a fixture data set and matching epoch size for coverage smoke tests")
    if a.tiny:
        cfg.update(
            base="tiny",
            unfreeze=2,
            long_bp=512,
            short_bp=[64, 128, 256],
            overlap=32,
            mix=[0, 0, 1],
            confidence=0.5,
            steps=2,
            warmup=1,
            accumulate=4 if cfg.get("sampler") == "balanced" else 3,
            validate_every=2,
            bf16=False,
        )
    if a.alpha is not None:
        cfg["alpha"] = a.alpha
    cuda = torch.device(a.device).type == "cuda"
    if a.prefetch and not cuda:
        parser.error("--prefetch requires CUDA")
    if "EXPECTED_WORKERS" in os.environ and os.getenv("WORLD_SIZE") != os.environ["EXPECTED_WORKERS"]:
        raise RuntimeError("Incomplete rendezvous")
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            a.device = "cuda"
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=30))
    try:
        run(cfg, a.device, a.out, a.resume, a.until, a.prefetch)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
