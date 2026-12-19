import json
from collections import Counter

import numpy as np
import pytest

from genedetect.data import Corpus, CoverageSampler, Window
from genedetect.engine import init, make_sampler, settings
from genedetect.infer import predict
from genedetect.parallel import rank_events
from genedetect.validation import (
    Scores,
    aggregate,
    batch_predict,
    batches,
    validate_full,
    validation_rows,
)
from scripts import panels, train
from scripts.audit_coverage import audit_epoch
from scripts.check_coverage_run import verify
from tests.test_data import _fixture_build, _fixtures


def build_tiny(path):
    _fixtures(path)
    data = path / "v1"
    _fixture_build(path, data)
    old = panels.WIDTHS
    try:
        panels.WIDTHS = (16, 32, 64)
        panels.freeze(data)
    finally:
        panels.WIDTHS = old
    corpus = Corpus(data)
    cfg = settings("configs/coverage.json")
    held = next(p["group"] for p in corpus.parents.values() if p["split"] == "train" and p["counts"][1])
    counts = json.loads((data / "panels.json").read_text())["counts"]["val"]
    counts.pop("monitor", None)
    cfg.update(
        data=str(data),
        base="tiny",
        long_bp=64,
        short_bp=[16, 32],
        overlap=8,
        warmup=1,
        unfreeze=1,
        exclude_groups=[held],
        bf16=False,
        epochs=2,
        validation_counts=counts,
    )
    sam = CoverageSampler(corpus, cfg["seed"], 64, [16, 32], 8, [held], cfg["paired_fraction"])
    cfg.update(steps=2 * sam.events // 4, validate_every=sam.events // 4)
    audit = dict(corpus=corpus.digest, epochs=[audit_epoch(sam, j) for j in range(2)])
    return corpus, cfg, audit


def test_all_tiles_rank_assignment_and_resume(tmp_path):
    c, cfg, audit = build_tiny(tmp_path)
    s = make_sampler(c, cfg)
    allowed = {
        k
        for k, p in c.parents.items()
        if p["split"] == "train" and p["group"] not in cfg["exclude_groups"]
    }
    assert set(s.parents) == allowed
    assert audit["epochs"][0]["sha256"] != audit["epochs"][1]["sha256"]
    for epoch in [1, 0]:
        seen = {k: np.zeros(c.parents[k]["length"], bool) for k in allowed}
        for step in reversed(
            range(epoch * cfg["validate_every"] + 1, (epoch + 1) * cfg["validate_every"] + 1)
        ):
            assigned = [e for rank in range(4) for e in rank_events(s, cfg, step, rank, 4)]
            assert Counter(assigned) == Counter(s.sample((step - 1) * 4 + i) for i in range(4))
            for e in assigned:
                w = e.main
                if w.length == 64:
                    seen[w.id][(w.start + np.arange(w.length)) % len(seen[w.id])] = True
                if e.short:
                    assert (
                        c.view(w).sequence[e.offset : e.offset + e.short.length]
                        == c.view(e.short).sequence
                    )
        assert all(x.all() for x in seen.values())
    with pytest.raises(ValueError, match="schedule"):
        make_sampler(c, dict(cfg, validate_every=cfg["validate_every"] + 1))
    out = tmp_path / "train"
    train.run(cfg, "cpu", out, until=5)
    train.run(cfg, "cpu", out, resume=True)
    verify(out, cfg, audit, 1)
    a = json.loads((out / "val-01.json").read_text())
    assert a["records"] == sum(cfg["validation_counts"].values())
    # Both strands in this fixture cross a masked N. Do not fabricate edges.
    assert a["by_panel"]["full"]["tasks"]["CDS"]["merged_exact"]["recall"] is None
    audit["epochs"][0]["update_digest"] = "invalid"
    with pytest.raises(ValueError, match="Actual events"):
        verify(out, cfg, audit, 1)


def test_full_validation_matches_serial_and_checks_shards(tmp_path):
    c, cfg, _ = build_tiny(tmp_path)
    model = init(cfg, "cpu").eval()
    rows = validation_rows(c, cfg)
    assert {r["panel"] for r in rows} == {"full", "intact", "random", "partial"}
    with pytest.raises(ValueError, match="incomplete"):
        validation_rows(c, dict(cfg, validation_counts={}))
    shards = [i for rank in range(4) for batch in batches(rows, rank, 4, 128) for i in batch]
    assert sorted(shards) == list(range(len(rows)))
    with pytest.raises(ValueError, match="missing or repeated"):
        aggregate(rows, [(shards[:-1] + shards[:1], {})])
    inputs = [("ACTG" * 35, True), ("AACG" * 35, False), ("ACGT" * 9, True), ("AT" * 16, False)]
    for pred, (seq, circ) in zip(batch_predict(model, inputs, cfg, "cpu", 128), inputs, strict=True):
        ref = predict(model, seq, "cpu", 64, 8, circ)
        np.testing.assert_allclose(pred, ref, rtol=1e-5, atol=1e-6)
    out = validate_full(model, c, cfg, "cpu")
    assert not model.training
    assert {k: v["records"] for k, v in out["by_panel"].items()} == cfg["validation_counts"]
    scores = Scores()
    key = rows[0]["id"]
    view = c.view(Window(key, 0, c.parents[key]["length"]))
    view.known[:, :2] = True
    view.intervals.append(dict(start=2, end=18, channel=0))  # nested same-strand instance
    scores.add({"panel": "full"}, view, False, view.labels.astype(float), cfg)
    rep = scores.report()["tasks"]["CDS"]
    assert rep["merged_exact"]["recall"] == 1
    assert rep["exact"]["recall"] < 1
