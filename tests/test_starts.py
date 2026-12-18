import pytest

from scripts.score_starts import read_predictions, report


def test_strand_wrap_and_edge(tmp_path):
    path = tmp_path / "calls"
    path.write_text(
        "seqid\ttask\tstrand\tstart\tend\tpart\n"
        "A\tCDS\t+\t90\t100\t1/2\nA\tCDS\t+\t0\t13\t2/2\n"
        "A\tCDS\t-\t94\t100\t1/2\nA\tCDS\t-\t0\t15\t2/2\n"
        "A\ttRNA\t+\t1\t9\t1/1\n"
    )
    ref = {("A", "+", 90), ("A", "-", 14)}
    assert read_predictions(path, "genedetect", {"A": 100}) == ref
    path.write_text(
        "A\ttool\tCDS\t91\t98\t.\t+\t0\tID=1\n"
        "A\ttool\tCDS\t1\t15\t.\t-\t0\tID=2\n"
        "A\ttool\tCDS\t1\t48\t.\t+\t0\tstart_type=Edge;\n"
    )
    assert read_predictions(path, "prodigal", {"A": 100}) == ref
    with pytest.raises(ValueError, match="accessions"):
        read_predictions(path, "prodigal", {"A": 100, "B": 45})
    r = report(ref, {("A", "+", 90), ("A", "+", 14)})
    assert r["recall"] == 0.5 and "precision" not in r
