"""Train a five-channel coverage model. CUDA must be requested explicitly."""

import argparse
import json
from pathlib import Path

import torch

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


def run(cfg, device, out, resume=False, until=None):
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
        if out.exists() and any(out.iterdir()):
            raise ValueError("Run directory is not empty. Use --resume or a new --out.")
        out.mkdir(parents=True, exist_ok=True)
        base_hash = base_digest(cfg)
        model = init(cfg, device)
        opt = optimizer(model, cfg)
        start, best = 0, None
        write_report(out / "config.json", cfg)
        write_report(
            out / "run.json",
            dict(
                base_hash=base_hash,
                corpus=corpus.digest,
                torch=str(torch.__version__),
                device=str(device),
                parameters=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            ),
        )
    with (out / "steps.jsonl").open("a", buffering=1) as log:
        for step in range(start + 1, stop + 1):
            stats = update(model, opt, corpus, sampler, cfg, device, step)
            validate_now = step % cfg["validate_every"] == 0 or step == cfg["steps"]
            if validate_now:
                result = evaluate(model, corpus, cfg, device, "val", ["monitor"])
                stats["monitor"] = summary(result, cfg["tasks"])
                score = stats["monitor"]["macro"]
                write_report(out / f"monitor-{step}.json", result)
                if score is not None and (best is None or score > best):
                    best = score
                    save(out / "best.pt", model, cfg, corpus.digest, base_hash, step, best=best)
            if validate_now or step == stop or step % 50 == 0:
                save(last, model, cfg, corpus.digest, base_hash, step, opt, best)
            text = json.dumps(stats, allow_nan=False)
            print(text, file=log)
            if validate_now or step == stop or step == 1 or step % 10 == 0:
                print(text, flush=True)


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
    a = parser.parse_args()
    cfg = settings(a.config)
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
            accumulate=3,
            validate_every=2,
            bf16=False,
        )
    if a.alpha is not None:
        cfg["alpha"] = a.alpha
    run(cfg, a.device, a.out, a.resume, a.until)


if __name__ == "__main__":
    main()
