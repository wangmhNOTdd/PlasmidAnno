"""Offline CPU gate for a prepared GeneDetect working directory."""

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch

from genedetect import TASKS
from genedetect.data import Corpus, Window
from genedetect.engine import init, make_sampler, optimizer, read_checkpoint, save, settings, update
from genedetect.evaluation import rows_for, write_report
from genedetect.infer import predict
from scripts import fetch_model
from scripts.fetch_tables import sha256
from scripts.prepare import summarize


def require(status, message):
    if not status:
        raise RuntimeError(message)


def validate_data(corpus):
    for name, digest in corpus.manifest["files"].items():
        require(sha256(corpus.path / name) == digest, f"File mismatch: {name}")
    require(summarize(corpus.parents) == corpus.manifest["splits"], "Split counts differ")
    assignments = {}
    for key, p in corpus.parents.items():
        alias = key.removeprefix("COMPASS_").removeprefix("NZ_").split(".")[0]
        for kind, value in [("alias", alias)] + [(k, p[k]) for k in ("group", "digest", "primary")]:
            require(assignments.setdefault((kind, value), p["split"]) == p["split"], f"Leaked {kind}")
        arr = corpus.features(key)
        require(
            ((arr[:, 0] >= 0) & (arr[:, 0] < arr[:, 1]) & (arr[:, 1] <= p["length"])).all(),
            "Invalid reference interval",
        )
    snapshot = json.loads((corpus.path / "panels.json").read_text())
    for split, expected in snapshot["counts"].items():
        counts = Counter()
        for r in rows_for(corpus, split, list(expected)):
            counts[r["panel"]] += 1
            start = r["start"]
            end = start + r["length"]
            parent = corpus.parents[r["id"]]
            require(0 <= start < end <= parent["length"], "Invalid evaluation coordinate")
            if r["panel"] == "full":
                require(start == 0 and end == parent["length"], "Incomplete full entry")
            if "anchor" in r:
                a, b, c = r["anchor"]
                require(a < end and b > start and r["task"] == TASKS[c // 2], "Anchor not visible")
                require(
                    (start <= a and b <= end) == (r.get("condition", r["panel"]) == "intact"),
                    "Bad clipping",
                )
        require(counts == expected, "Panel totals differ")
    return snapshot["counts"]


def audit_schedule(corpus, cfg):
    sampler = make_sampler(corpus, cfg)
    mix, labels, widths = Counter(), Counter(), Counter()
    bases = 0
    n = cfg["steps"] * cfg["accumulate"]
    for i in range(n):
        event = sampler.sample(i)
        p = corpus.parents[event.main.id]
        require(p["split"] == "train", "Evaluation record in training")
        if event.short:
            require(
                (event.main.start + event.offset) % p["length"] == event.short.start, "Alignment error"
            )
            require(event.offset + event.short.length <= event.main.length, "Invalid short view")
            if i < 200:
                x = corpus.view(event.main)
                y = corpus.view(event.short)
                indices = slice(event.offset, event.offset + event.short.length)
                require(
                    x.sequence[indices] == y.sequence
                    and (x.labels[indices] == y.labels).all()
                    and (x.known[indices] == y.known).all(),
                    "Mismatched paired labels",
                )
        mix["paired" if event.short else "single"] += 1
        labels[TASKS[event.focus] if event.focus is not None else "random"] += 1
        for view in (event.main, event.short):
            if view:
                widths[
                    str(view.length) if view.length in [cfg["long_bp"], *cfg["short_bp"]] else "other"
                ] += 1
                bases += view.length
    return dict(events=n, views=dict(mix), targeted=dict(labels), lengths=dict(widths), bp=bases)


def real_check(corpus, cfg, long):
    from genedetect.model import encode

    fetch_model.fetch(Path(cfg["base"]), check=True)
    model = init(cfg, "cpu")
    out = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if long:
        key = next(
            k
            for k, p in corpus.parents.items()
            if p["split"] == "train"
            and p["group"] not in cfg.get("exclude_groups", ())
            and p["length"] >= 8192
        )
        t = time.monotonic()
        prob = predict(model, corpus.view(Window(key, 0, 8192)).sequence, "cpu")
        require(prob.shape == (8192, 5), "Long forward shape mismatch")
        out.update(long_shape=list(prob.shape), long_seconds=round(time.monotonic() - t, 2))
    # One temporary update, with one paired training example per task.
    demo = dict(
        cfg,
        long_bp=512,
        short_bp=[128],
        overlap=32,
        mix=[0, 0, 1],
        focus_fraction=1.0,
        tasks=list(TASKS),
        alpha=0.2,
        confidence=0.8,
        edge=8,
        accumulate=4 if cfg.get("sampler") == "balanced" else 3,
        steps=2,
        warmup=1,
        bf16=False,
    )
    sampler = make_sampler(corpus, demo)
    bank = {}
    for i in range(100):
        event = sampler.sample(i)
        if event.short and not any("N" in corpus.view(w).sequence for w in (event.main, event.short)):
            bank.setdefault(event.focus if event.focus is not None else 0, event)
        if len(bank) == 3:
            break
    require(len(bank) == 3, "Cannot find paired train examples covering all tasks")

    class Fixed:
        def sample(self, i):
            return bank[i]

    opt = optimizer(model, demo)
    before = model.head.weight.detach().clone()
    plan = sampler if cfg.get("sampler") == "balanced" else Fixed()
    out["temporary_update"] = update(model, opt, corpus, plan, demo, "cpu", 1)
    require(all(out["temporary_update"]["known"].values()), "Missing supervision")
    require(out["temporary_update"]["softened"] > 0, "No aligned targets")
    require((model.head.weight != before).any(dim=1).all(), "Inactive head channel")
    require(all(p.grad is None for p in model.parameters() if not p.requires_grad), "Frozen gradient")
    ids = torch.tensor([encode("ACGTN" * 12)])
    with torch.inference_mode():
        ref = model(ids, torch.ones_like(ids))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.pt"
        save(path, model, demo, corpus.digest, fetch_model.SHA256["model.safetensors"], 1)
        del opt, model
        restored, _ = read_checkpoint(path, "cpu", corpus=corpus)
        with torch.inference_mode():
            check = restored(ids, torch.ones_like(ids))
        torch.testing.assert_close(ref, check, rtol=0, atol=0)
    out["checkpoint_exact"] = True
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/v1.json")
    p.add_argument("--out", default="runs/preflight.json")
    p.add_argument("--long", action="store_true", help="Also run a full 8192-position CPU forward pass")
    args = p.parse_args()
    cfg = settings(args.config)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    corpus = Corpus(cfg["data"])
    report = dict(
        corpus=corpus.digest,
        torch=str(torch.__version__),
        panels=validate_data(corpus),
        schedule=audit_schedule(corpus, cfg),
        real_cpu=real_check(corpus, cfg, args.long),
    )
    write_report(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
