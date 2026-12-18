import json

import pytest
import torch

from genedetect.data import Corpus
from genedetect.engine import masked_loss, mixed_targets, read_checkpoint, settings
from genedetect.evaluation import rows_for
from scripts import panels, train
from tests.test_data import _fixture_build, _fixtures


def test_no_teacher_gradient_or_edge_pseudo_labels():
    teacher = torch.tensor([4.0, 4.0, -4.0, 0.0, 4.0, 4.0], requires_grad=True)
    labels = torch.ones_like(teacher)
    known = torch.tensor([True, True, True, True, False, True])
    y, use = mixed_targets(labels, known, teacher, 0.2, 0.8, 1)
    assert use.tolist() == [False, True, False, False, False, False]
    assert not y.requires_grad
    assert 0.8 < y[1] < 1
    assert y[~use].eq(1).all()
    torch.testing.assert_close(mixed_targets(labels, known, teacher, 0.0, 0.8, 1)[0], labels)


def test_equal_task_normalization():
    logits = torch.zeros(3, 5, requires_grad=True)
    known = torch.ones_like(logits, dtype=torch.bool)
    known[:, 2:4] = False
    y = torch.zeros_like(logits)
    loss, counts = masked_loss(logits, y, known, ["CDS", "tRNA", "array"])
    assert counts.tolist() == [6, 0, 3]
    loss.backward()
    assert not logits.grad[:, 2:4].any()
    torch.testing.assert_close(logits.grad[:, :2].sum(), logits.grad[:, 4].sum())
    assert masked_loss(logits, y, ~torch.ones_like(known), ["CDS"])[0].item() == 0


def test_resume_roundtrip_and_frozen_panels(tmp_path, monkeypatch):
    _fixtures(tmp_path)
    data = tmp_path / "v1"
    _fixture_build(tmp_path, data)
    monkeypatch.setattr(panels, "WIDTHS", (16, 32, 64))
    monkeypatch.setattr(
        panels,
        "monitor",
        lambda corpus, samples, seed: (
            dict(row, panel="monitor") for row in samples if row["panel"] == "intact"
        ),
    )
    panels.freeze(data)
    c = Corpus(data)
    for r in rows_for(c, "val", ["monitor"]):
        assert c.parents[r["id"]]["split"] == "val"
    cfg = settings("configs/v1.json")
    cfg.update(
        base="tiny",
        data=str(data),
        long_bp=64,
        overlap=8,
        short_bp=[24, 32],
        steps=2,
        warmup=1,
        accumulate=2,
        validate_every=2,
        mix=[0, 0, 1],
        confidence=0.5,
        edge=2,
    )
    train.run(cfg, "cpu", tmp_path / "A")
    train.run(cfg, "cpu", tmp_path / "B", until=1)
    train.run(cfg, "cpu", tmp_path / "B", resume=True)
    a, info = read_checkpoint(tmp_path / "A" / "last.pt", "cpu", corpus=c)
    b, _ = read_checkpoint(tmp_path / "B" / "last.pt", "cpu", corpus=c)
    assert info["step"] == 2 and info["best"] is not None
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k])
    logs = [json.loads(r) for r in (tmp_path / "B" / "steps.jsonl").read_text().splitlines()]
    assert all(r["softened"] > 0 and r["paired"] == 2 for r in logs)
    with pytest.raises(ValueError, match="different configuration"):
        train.run(dict(cfg, alpha=0.0), "cpu", tmp_path / "B", resume=True)
    with pytest.raises(ValueError, match="not empty"):
        train.run(cfg, "cpu", tmp_path / "B")
    with (data / "val.jsonl").open("a") as f:
        print("{}", file=f)
    with pytest.raises(ValueError, match="manifest mismatch"):
        list(rows_for(c, "val", ["monitor"]))
