from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_classic import read_tools
from scripts.bench_decode import edge, generanno, read_block, starts
from scripts.bench_pairs import cut_types, paired, paired_matrix
from scripts.bench_score import FIELDS, overlap_checks, summarize


def test_stair_thresholds_and_minimum_length():
    p = np.zeros((32, 2), np.float32)
    p[3:11, 0] = [0.48, 0.49, 0.51, 0.75, 0.7, 0.66, 0.55, 0.45]
    p[0:3, 1] = 0.9
    p[-4:, 1] = 0.8
    calls = generanno(p)
    assert [(r["channel"], r["start"], r["end"]) for r in calls] == [(0, 3, 11), (1, 28, 32)]
    q = np.array([0.75, 0.6, 0.1, 0.1, 0.1, 0.1, 0.99, 0.05], np.float32)
    assert edge(q, 0, 1) == 1
    assert edge(q[::-1], len(q) - 1, -1) == 6


def test_start_coordinate_wrap_both_strands():
    calls = [dict(start=90, end=112, channel=c) for c in [0, 1, 3]]
    assert starts("x", 100, calls) == {("x", "+", 90), ("x", "-", 11)}


def test_allow_offset_only_on_clipped_end_and_reject_wrong_strand():
    r = dict(start=50, length=100, anchor=[35, 78, 1])
    assert overlap_checks(r, [dict(start=0, end=28, channel=0)]) == (0, 0)
    assert overlap_checks(r, [dict(start=2, end=28, channel=1)]) == (1, 1)
    assert overlap_checks(r, [dict(start=2, end=29, channel=1)]) == (1, 0)
    assert overlap_checks(r, [dict(start=0, end=100, channel=1)]) == (0, 0)
    assert overlap_checks(dict(r, anchor=[50, 78, 1]), [dict(start=2, end=28, channel=1)]) == (1, 0)


def test_cut_side_respects_strand_and_does_not_invent_array_orientation():
    r = dict(start=50, length=100, task="CDS")
    assert cut_types(dict(r, anchor=[30, 150, 0])) == ("one", "5p")
    assert cut_types(dict(r, anchor=[30, 150, 1])) == ("one", "3p")
    assert cut_types(dict(r, task="tRNA", anchor=[50, 151, 3])) == ("one", "5p")
    assert cut_types(dict(r, task="array", anchor=[30, 150, 4])) == ("one",)
    assert cut_types(dict(r, task="array", anchor=[30, 151, 4])) == ("both",)
    with pytest.raises(ValueError, match="clipped"):
        cut_types(dict(r, anchor=[50, 150, 1]))


def test_tool_coords_and_negative_strand(tmp_path):
    corpus = SimpleNamespace(parents={"p": {"counts": [2, 1, 1]}})
    rows = [dict(panel="partial", id="p", length=100)]
    (tmp_path / "aragorn_linear.txt").write_text(
        ">w0\n1 gene found\n1 tRNA-Thr c[-2,75] 34 (ggt)\n>end\n"
    )
    (tmp_path / "aragorn_circular.txt").write_text(">end\n")
    (tmp_path / "trnascan.out").write_text("Sequence\nName\n---\nw0 1 75 1 X Y 0 0 80\n")
    (tmp_path / "piler.out").write_text("Array 1\nSUMMARY BY POSITION\n>w0\n1 w0 4 87 3\n")
    (tmp_path / "minced.gff").write_text("w0\tMinCED\trepeat_region\t4\t90\t4\t.\t.\tID=1\n")
    for name in ["ARAGORN", "tRNAscan-SE"]:
        assert read_tools(tmp_path, rows, corpus, name)[0] == [dict(start=0, end=75, channel=3)]
    for name in ["PILER-CR", "MinCED"]:
        assert read_tools(tmp_path, rows, corpus, name)[0] == [dict(start=3, end=90, channel=4)]


def test_checks_incomplete_or_reordered_blocks(tmp_path):
    f = tmp_path / "part.npz"
    np.savez(f, index=[1, 0], masks=np.zeros((5, 2), np.uint8), confidence=np.ones((5, 2), np.float32))
    rows = [dict(length=2), dict(length=3)]
    assert [len(m) for i, m, _ in read_block(f, [1, 0], rows)] == [3, 2]
    with pytest.raises(ValueError, match="indices"):
        list(read_block(f, [0, 1], rows))
    with pytest.raises(ValueError, match="Bad probability"):
        list(read_block(f, [1, 0], [dict(length=1), dict(length=3)]))


def test_group_bootstrap_uses_paired_groups():
    empty = np.zeros(len(FIELDS), dtype=np.int64)
    assert summarize(empty)["exact_f1"] is None
    x = empty.copy()
    x[FIELDS.index("known_bases")] = 10
    x[FIELDS.index("known_negatives")] = 5
    x[FIELDS.index("decoded_base_tp")] = 3
    y = x.copy()
    y[FIELDS.index("decoded_base_fp")] = 3
    table = {
        ("random", "all", "CDS", method): {"a": v, "b": v * 2}
        for method, v in (("run006", x), ("run005", y))
    }
    diff = next(v for v in paired(table, draws=10) if v["metric"] == "decoded_base_f1")
    assert diff["difference"] == diff["lo"] == diff["hi"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="Group ids"):
        paired_matrix(["m", "n"], {"m": {"a": x}, "n": {"b": x}})
