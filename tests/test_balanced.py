import pytest
import torch

from genedetect import TASKS
from genedetect.data import Corpus
from genedetect.engine import init, make_sampler, masked_loss, optimizer, settings, update
from genedetect.parallel import fill, rank_events
from tests.test_data import _fixture_build, _fixtures


@pytest.fixture
def small(tmp_path):
    _fixtures(tmp_path)
    data = tmp_path / "v1"
    _fixture_build(tmp_path, data)
    c = Corpus(data)
    cfg = settings("configs/balanced.json")
    held = next(p["group"] for p in c.parents.values() if p["split"] == "train" and p["counts"][1])
    cfg.update(
        data=str(data),
        long_bp=64,
        short_bp=[16, 32],
        overlap=8,
        mix=[0, 0, 1],
        unfreeze=1,
        base="tiny",
        bf16=False,
        exclude_groups=[held],
    )
    return c, cfg


def test_no_replacement_exclusion_and_seek(small):
    c, cfg = small
    s = make_sampler(c, cfg)
    eligible = {
        k
        for k, p in c.parents.items()
        if p["split"] == "train" and p["group"] not in cfg["exclude_groups"]
    }
    assert {s._draw(None, j)[0] for j in range(len(eligible))} == eligible
    for task in [1, 2]:
        n = sum(c.parents[k]["counts"][task] for k in eligible)
        assert len({s._draw(task, j) for j in range(n)}) == n == s.sizes[task]
    for i in range(120):
        e = s.sample(i)
        assert e.main.id in eligible
        if e.focus:
            v = c.view(e.short)
            assert (v.labels & v.known)[:, 2 * e.focus : 2 * e.focus + 2].any()
    other = make_sampler(c, dict(cfg, alpha=0))
    assert [s.sample(i) for i in reversed(range(120))] == [other.sample(i) for i in reversed(range(120))]
    with pytest.raises(ValueError, match="Unknown"):
        make_sampler(c, dict(cfg, exclude_groups=["bad"]))


def test_loss_hard_weights_and_mask():
    logits = torch.zeros(3, 5, requires_grad=True)
    hard = torch.zeros_like(logits)
    hard[0, 2] = hard[2, 2] = 1
    known = torch.ones_like(logits, dtype=torch.bool)
    known[2, 2] = False
    y = hard * 0.8 + 0.1
    loss, counts = masked_loss(logits, y, known, TASKS, 4, hard)
    loss.backward()
    assert counts.tolist() == [6, 5, 3]
    assert logits.grad[2, 2] == 0
    torch.testing.assert_close(logits.grad[0, 2], -4 * logits.grad[1, 2])
    torch.testing.assert_close(logits.grad[:, :2].abs().sum(), logits.grad[:, 2:4].abs().sum())


def test_cached_update_and_partition(small):
    c, cfg = small
    s = make_sampler(c, cfg)
    ref = init(cfg, "cpu")
    model = init(cfg, "cpu")
    events = rank_events(s, cfg, 1, 0, 1)
    for size in (2, 4):
        all_events = [e for i in range(size) for e in rank_events(s, cfg, 1, i, size)]
        assert sorted(events, key=repr) == sorted(all_events, key=repr)
    windows = dict.fromkeys(w for e in events for w in (e.main, e.short) if w)
    cache = fill(model, c, windows, "cpu", False, 512)
    assert all(not v.requires_grad for v in cache.values())
    a = update(ref, optimizer(ref, cfg), c, s, cfg, "cpu", 1)
    b = update(model, optimizer(model, cfg), c, s, cfg, "cpu", 1, cache)
    assert a["known"] == b["known"] and a["loss"] == pytest.approx(b["loss"])
    for x, y in zip(ref.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("size", [2, 4])
def test_rank_rotation_is_seekable_and_preserves_pairs(small, size):
    c, cfg = small
    sampler = make_sampler(c, cfg)
    events = [sampler.sample(i) for i in range(cfg["accumulate"])]

    class Repeat:
        def sample(self, index):
            return events[index % len(events)]

    # Repeating the same four inputs should give every rank every event
    # exactly once in a cycle, including when starting in the middle.
    for rank in range(size):
        assigned = []
        for step in reversed(range(12, 12 + size)):
            assigned.extend(rank_events(Repeat(), cfg, step, rank, size))
        assert sorted(assigned, key=repr) == sorted(events, key=repr)


def test_frozen_storage_reuse_and_recovery(small, monkeypatch):
    from genedetect.parallel import FrozenCache

    corpus, cfg = small
    sampler = make_sampler(corpus, cfg)
    model = init(cfg, "cpu")
    weight = model.encoder.embed_tokens.weight
    cache = FrozenCache(model, sampler, cfg, "cpu", 70)
    # A transient zero budget must only skip a short interval. Once there
    # is capacity, a single allocation should span many refill boundaries.
    reserve = 12 << 30
    budgets = iter([reserve, reserve + 512 * weight.size(1) * weight.element_size()])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (next(budgets), 80 << 30))
    for func in ("empty_cache", "synchronize", "memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, func, lambda: 0)
    assert cache.get(1) == {} and cache.until == 32
    ref = init(cfg, "cpu")
    opt, ref_opt = optimizer(model, cfg), optimizer(ref, cfg)
    storage = None
    boundaries = set()
    for step in range(33, 43):
        features = cache.get(step)
        assert features
        if storage is None:
            storage = cache.storage
        assert storage is cache.storage
        boundaries.add(cache.until)
        events = rank_events(sampler, cfg, step, 0, 1)
        assert all(w in features for e in events for w in (e.main, e.short) if w)
        a = update(model, opt, corpus, sampler, cfg, "cpu", step, features)
        b = update(ref, ref_opt, corpus, sampler, cfg, "cpu", step)
        assert a["loss"] == pytest.approx(b["loss"])
    assert len(boundaries) >= 3
    for x, y in zip(ref.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)


def test_ten_epoch_config():
    cfg = settings("configs/balanced_10e.json")
    assert cfg["steps"] * cfg["accumulate"] == 10 * 9822
    assert cfg == dict(settings("configs/balanced.json"), steps=24555, warmup=1228)
