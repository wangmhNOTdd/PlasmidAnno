from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from genedetect.benchmark import counts, decode, paired_differences, rates, targets
from scripts.benchmark import Benchmark, batches
from scripts.benchmark_reference import eligible, extract, ref_for


def feature(t, start, end, strand=1, **qualifiers):
    part = SimpleNamespace(start=start, end=end, strand=strand, ref=None)
    return SimpleNamespace(type=t, qualifiers=qualifiers, location=SimpleNamespace(parts=[part]))


def annotations():
    return SimpleNamespace(
        id="NC_123456.1",
        seq=b"AAAARAAAAAA",
        features=[
            feature("gene", 0, 2, pseudo=[""], locus_tag=["z"]),
            feature("CDS", 0, 2, locus_tag=["z"], product=["Named protein"]),
            feature("CDS", 0, 3, product=["Conserved Hypothetical protein"]),
            feature("CDS", 0, 4, pseudogene=["unknown"], product=["Name"]),
            feature("CDS", 1, 2),
            feature("CDS", 2, 6, -1, product=["Named protein"]),
            feature("CDS", 5, 8, -1, product=["Named protein"]),
            feature("tRNA", 7, 9, -1),
            feature("repeat_region", 7, 11, rpt_family=["CRISPR"]),
            feature("repeat_region", 2, 5, rpt_type=["direct"]),
        ],
    )


def test_filter_before_clipping_and_merge():
    r = extract(annotations(), b"AAAANAAAAAA")
    assert r["tier"] == "RefSeq"
    assert r["stats"] == dict(
        CDS_raw=6,
        CDS_kept=2,
        CDS_hypothetical=1,
        CDS_pseudo=2,
        CDS_missing_product=1,
        iupac_to_n=1,
        tRNA_raw=1,
        tRNA_kept=1,
        array_raw=1,
        array_kept=1,
    )
    y = targets(r, 1, 8)
    assert y.sum(axis=0).tolist() == [0, 6, 0, 2, 2]
    # Excluded CDS remain background, except where retained CDS overlap.
    pred = np.zeros(8, dtype=bool)
    pred[:3] = True
    known = np.ones(8, dtype=bool)
    stats = counts(pred, y[:, 0], known)
    assert stats["predicted_bp"] == 3 and rates(stats)["base_precision"] == 0
    assert rates(stats)["exact_recall"] is None
    assert counts(y[:, 1], y[:, 1], known)["exact_hits"] == 1
    with pytest.raises(ValueError, match="Sequence mismatch"):
        extract(annotations(), b"AAAATAAAAAA")


def test_boundary_is_not_continuity_or_biological_start():
    y = np.array([1, 1, 1, 1, 1, 1], bool)
    p = np.array([1, 1, 0, 0, 1, 1], bool)
    r = rates(counts(p, y, np.ones_like(y)))
    assert r["boundary_recall"] == 1 and r["boundary_precision"] == 0
    assert r["start_recall"] == r["end_recall"] == 1
    assert r["exact_recall"] == r["exact_precision"] == 0
    assert r["base_precision"] == 1 and r["base_recall"] == pytest.approx(2 / 3)
    mask = np.array([1, 1, 1, 0, 1, 1], bool)
    c = counts(p, y, mask)
    assert c["reference_runs"] == 0 and c["reference_bp"] == 5
    assert rates(c)["exact_recall"] is None


def test_whole_plasmids_only_for_gold_and_missing_tasks_unknown():
    rows = [
        dict(
            panel=p,
            id="g" if p == "gold" else "COMPASS_x",
            length=6 if p in ("gold", "full") else 5,
            start=0,
        )
        for p in ("full", "gold", "random", "partial", "intact")
    ]
    ref = dict(length=6, gold=False, stats={"CDS_raw": 1}, intervals=[], tier="GenBank")
    labels = {"x": ref, "g": dict(ref, gold=True)}
    assert eligible(labels, rows, "CDS") == {1, 2, 3, 4}
    assert not eligible(labels, rows, "tRNA")
    assert sorted(i for batch in batches(rows) for i in batch) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="outside"):
        ref_for(labels, rows[0])
    with pytest.raises(ValueError, match="mismatch"):
        ref_for(labels, dict(rows[1], id="x"))
    c = SimpleNamespace(
        parents={"COMPASS_x": dict(group="x", offset=0, length=6, circular=False)},
        bases=np.frombuffer(b"AAAAAA", dtype=np.uint8),
    )
    b = Benchmark(c, rows, {"g": "AAAAAA"}, labels)
    with pytest.raises(ValueError, match="Incomplete"):
        b.add({"model": ("CDS",)}, [(1, "model", [])])
    with pytest.raises(ValueError, match="repeated"):
        b.add({"model": ("CDS",)}, [(2, "model", [])] * 2)
    with pytest.raises(ValueError, match="Unexpected"):
        b.add({"model": ("CDS",)}, [(0, "model", [])])


def test_wrap():
    calls = [dict(channel=0, start=4, end=8)]
    with pytest.raises(ValueError):
        decode(calls, 6, False)
    assert decode(calls, 6, True)[:, 0].tolist() == [True, True, False, False, True, True]


def test_paired_refseq_only_and_reference_check():
    groups = {}
    for method, matched in [("a", 4), ("b", 2)]:
        groups["random", "RefSeq", "all", "CDS", method] = {
            "parent": Counter(
                reference_bp=4,
                predicted_bp=4,
                matched_bp=matched,
                reference_runs=1,
                predicted_runs=1,
                exact_hits=0,
            )
        }
    groups["partial", "RefSeq", "all", "CDS", "c"] = {}
    result = paired_differences(groups, {"a"}, draws=15)
    assert result[0]["difference"] == result[0]["lo"] == result[0]["hi"] == 0.5
    groups["random", "RefSeq", "all", "CDS", "a"]["parent"]["reference_bp"] = 5
    with pytest.raises(ValueError, match="denominators"):
        paired_differences(groups, {"a"}, draws=15)


def test_baseline_and_checkpoint_respect_fixed_panels():
    from genedetect.engine import init, settings
    from genedetect.infer import postprocess, predict
    from scripts.bench_decode import NATIVE, SHARED
    from scripts.benchmark import neural

    cfg = dict(
        settings("configs/coverage.json"), base="tiny", unfreeze=1, long_bp=32, overlap=4, bf16=False
    )
    model = init(cfg, "cpu").eval()
    seq = "ACGT" * 12
    c = SimpleNamespace(
        parents={"p": dict(offset=0, length=48, circular=True)},
        bases=np.frombuffer(seq.encode(), dtype=np.uint8),
    )
    rows = [
        dict(panel=p, id="g" if p == "gold" else "p", start=0, length=40 if p == "random" else 48)
        for p in ("full", "random", "gold")
    ]
    for name in (None, "new"):
        result = {(i, m): v for i, m, v in neural(c, rows, {"g": seq}, model, cfg, "cpu", name)}
        assert {i for i, _ in result} == {1, 2}
        assert {m for _, m in result} == ({SHARED, NATIVE} if name is None else {name})
        for i in (1, 2):
            n = rows[i]["length"]
            scores = predict(model, seq[:n], "cpu", 32, 4, i == 2)
            expected = postprocess(scores, circular=i == 2)
            track = slice(2) if name is None else slice(5)
            assert np.array_equal(
                decode(expected, n, i == 2)[:, track],
                decode(result[i, name or SHARED], n, i == 2)[:, track],
            )


def test_default_test_entry_and_validation_are_separate(monkeypatch, tmp_path):
    from scripts import benchmark, evaluate

    calls = []
    monkeypatch.setattr(benchmark, "run", lambda path, **kw: calls.append((path, kw)))
    out = tmp_path / "result.json"
    args = ["evaluate", "--checkpoint", "epoch-01.pt", "--split", "test", "--out", str(out)]
    monkeypatch.setattr("sys.argv", args)
    evaluate.main()
    assert len(calls) == 1 and calls[0][0] == out and calls[0][1]["checkpoint"].name == "epoch-01.pt"
    monkeypatch.setattr("sys.argv", args + ["--panels", "full"])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert len(calls) == 1


def test_single_input_piler_reports(tmp_path):
    import json

    from scripts.bench_classic import piler_intervals, read_tools

    empty = "input: 0 putative CRISPR arrays found.\n"
    hit = "input: 1 putative CRISPR arrays found.\nArray 1\nSUMMARY BY POSITION\n1 w1 3 17\n"
    rows = [dict(length=20), dict(length=23)]
    assert piler_intervals(empty, "w0") == []
    with pytest.raises(ValueError, match="Unexpected"):
        piler_intervals(hit, "w0")
    (tmp_path / "piler.json").write_text(json.dumps({"w0": empty, "w1": hit}))
    assert read_tools(tmp_path, rows, None, "PILER-CR", indices={0, 1}) == {
        0: [],
        1: [dict(start=2, end=19, channel=4)],
    }
    with pytest.raises(ValueError, match="Incomplete"):
        read_tools(tmp_path, rows, None, "PILER-CR", indices={1})


def test_checkpoint_shards_match_direct_and_reject_changed_inputs(tmp_path):
    from genedetect.engine import init, settings
    from scripts.benchmark import neural
    from scripts.benchmark_shard import read_shards, write_shard

    cfg = dict(
        settings("configs/coverage.json"), base="tiny", unfreeze=1, long_bp=32, overlap=4, bf16=False
    )
    model = init(cfg, "cpu").eval()
    seq = "ACGT" * 12
    c = SimpleNamespace(
        parents={"p": dict(offset=0, length=48, circular=True)},
        bases=np.frombuffer(seq.encode(), dtype=np.uint8),
    )
    rows = [
        dict(panel=p, id="g" if p == "gold" else "p", start=0, length=40 if p == "random" else 48)
        for p in ("full", "random", "gold", "random", "random", "random")
    ]
    gold = {"g": seq}

    def stream(rank, pools):
        return neural(c, rows, gold, model, cfg, "cpu", "current", rank=rank, pools=pools)

    direct = {
        i: decode(calls, rows[i]["length"], rows[i]["panel"] == "gold") for i, _, calls in stream(0, 1)
    }
    for rank in range(3):
        write_shard(tmp_path, rank, 3, rows, gold, "frozen", stream(rank, 3))
    out = list(read_shards(tmp_path, rows, gold, "frozen", "current"))
    assert sorted(i for i, _, _ in out) == [1, 2, 3, 4, 5]
    for i, m, calls in out:
        assert m == "current" and np.array_equal(
            direct[i], decode(calls, rows[i]["length"], rows[i]["panel"] == "gold")
        )
    for d, seqs in [("frozen", {"g": seq[::-1]}), ("other", gold)]:
        with pytest.raises(ValueError):
            list(read_shards(tmp_path, rows, seqs, d, "current"))
    (tmp_path / "rank-2.jsonl.gz").unlink()
    with pytest.raises(ValueError):
        list(read_shards(tmp_path, rows, gold, "frozen", "current"))
