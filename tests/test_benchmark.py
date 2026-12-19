import numpy as np
import torch

from genedetect.engine import init, settings
from genedetect.infer import predict
from scripts.bench_predict import infer, layout, plan


def test_window_layout():
    for n in [1, 4, 8, 9, 13, 14, 15, 16, 20, 21, 26]:
        parts = list(layout(n, True, 8, 2))
        for col in [1, 2]:
            assert set(np.concatenate([p[0] for p in parts if p[col]])) == set(range(n))
        native = [p[0] for p in parts if p[2]]
        assert np.array_equal(native[-1], np.arange(max(0, n - 8), n))
        assert all(len(p) == min(8, n) for p in native)
        assert parts[-1][1:] == ((True, False) if n > 1 else (True, True))


def test_paired_inference():
    cfg = dict(
        settings("configs/balanced_10e.json"), base="tiny", long_bp=32, overlap=4, unfreeze=1, bf16=False
    )
    models = [init(cfg, "cpu").eval() for _ in range(3)]
    with torch.no_grad():
        for i, m in enumerate(models):
            m.head.bias.add_(0.1 * i)
    inputs = [("ATGCTTAC" * 14, True), ("ATCGTCAG" * 4, False), ("AGGTC", True)]
    masks, conf = infer(inputs, models, cfg, "cpu", 64)
    actual = np.unpackbits(masks, axis=1, count=12)
    a = 0
    for seq, circular in inputs:
        truth = np.concatenate(
            [predict(m, seq, "cpu", 32, 4, circular)[:, :c] for m, c in zip(models, [2, 5, 5])], axis=1
        )
        assert np.array_equal(actual[a : a + len(seq)], truth > 0.5)
        if len(seq) <= 32:
            np.testing.assert_allclose(
                conf[a : a + len(seq)], predict(models[0], seq, "cpu", 32, 4)[:, :2], atol=1e-6
            )
        a += len(seq)


def test_disjoint_complete():
    rows = [
        {"panel": p, "length": i + 1}
        for p in ("full", "gold", "partial", "intact", "random")
        for i in range(11)
    ]
    all_rows = [i for r in range(3) for batch in plan(rows, 3, r, 15) for i in batch]
    assert sorted(all_rows) == list(range(len(rows)))
