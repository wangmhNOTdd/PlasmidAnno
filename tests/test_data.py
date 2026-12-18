"""Small offline fixtures exercise the full preparation, masking and sampling path."""

import csv
import io
import random
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from genedetect.data import Corpus, Sampler, Window, anchor_range, project
from scripts import prepare


def _table(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def _fixtures(raw):
    # Ten distinct full-task groups support every split. Include partial supervision
    # and three intentionally discarded metadata/annotation cases.
    seqs, meta, proteins, rnas, arrays = {}, [], [], [], []
    rng = random.Random(32)
    with tarfile.open(raw / prepare.fasta.NAME, "w:gz") as archive:
        for i in range(14):
            key = f"COMPASS_TOY{i:02}.1"
            sequence = "".join(rng.choices("ACTG", k=72))
            seqs[key] = sequence = sequence[:10] + "N" + sequence[11:]
            blob = f">{key}\n{sequence[:27]}\n{sequence[27:]}\n".encode()
            member = tarfile.TarInfo(f"COMPASS/fasta/{key}.fasta")
            member.size = len(blob)
            archive.addfile(member, io.BytesIO(blob))
            meta.append(
                [
                    key,
                    72,
                    "linear" if i % 2 else "circular",
                    "incomplete" if i == 11 else "complete",
                    "synthetic vector" if i == 12 else "example",
                    f"group{i}",
                ]
            )
            if i == 13:
                continue
            for a, b, strand in [(1, 20, "+"), (8, 28, "-"), (1, 20, "+")]:
                proteins.append([key, "x", "x", "x", a, b, strand, "-"])
            # Unsupported labels should not set a task's supervision mask.
            rnas.append([key, "tmRNA", 30, 40, "forward", "-"])
            if i < 10:
                reverse = sequence[29:37][::-1].translate(str.maketrans("ACGT", "TGCA"))
                rnas += [
                    [key, "tRNA-toy", 30, 37, "reverse", reverse],
                    [key, "tRNA-toy", 42, 49, "forward", sequence[41:49]],
                ]
                arrays += [[key, 60, 72], [key, 60, 72]]
    _table(
        raw / "COMPASS.plasmid_list.download.tsv",
        ["Plasmid_ID", "Size (bp)", "Topology", "Completeness", "Host", "Primary_Cluster_ID"],
        meta,
    )
    _table(
        raw / "COMPASS.protein_list.tsv",
        ["Plasmid_ID", "ID", "Source", "Field", "Start", "End", "Strand", "Extra"],
        proteins,
    )
    _table(
        raw / "ALL.trna_list.tsv",
        ["Plasmid_ID", "tRNA Type", "Start", "End", "Strand", "Sequence"],
        rnas,
    )
    _table(raw / "ALL.CRISPR-Cas_list.tsv", ["Plasmid_ID", "CRISPR_start", "CRISPR_end"], arrays)
    return seqs


def _fixture_build(raw, directory):
    directory.mkdir()
    # Replace only the source hashes. The real verifier, FASTA parser and
    # preparation pipeline still run, with no network or user data.
    hashes = {name: {"sha256": prepare.sha256(raw / name)} for name in prepare.TABLES}
    with (
        patch.dict(prepare.TABLES, hashes, clear=True),
        patch.object(prepare.fasta, "SHA256", prepare.sha256(raw / prepare.fasta.NAME)),
        redirect_stdout(io.StringIO()),
    ):
        prepare.build(raw, directory, seed=15)


class AnchorTests(unittest.TestCase):
    def test_exhaustive_linear_starts(self):
        for n in range(1, 14):
            for a in range(n):
                for b in range(a + 1, n + 1):
                    for width in range(1, n + 1):
                        target = set(range(a, b))
                        wanted = {"intersect": [], "intact": [], "partial": []}
                        for i in range(n - width + 1):
                            visible = target.intersection(range(i, i + width))
                            if visible:
                                wanted["intersect"].append(i)
                                wanted["intact" if visible == target else "partial"].append(i)
                        for mode, starts in wanted.items():
                            ranges = anchor_range(n, a, b, width, mode)
                            observed = [j for lo, hi in ranges for j in range(lo, hi + 1)]
                            self.assertEqual(observed, starts, (n, a, b, width, mode))

    def test_clipping_both_ends_and_wrap(self):
        features = np.array([[3, 9, 1]], dtype=np.int32)
        labels, known, refs = project(features, (1, 0, 0), 4, 3, 10)
        self.assertTrue(labels[:, 1].all())
        self.assertTrue(known[:, :2].all())
        self.assertFalse(known[:, 2:].any())
        self.assertEqual(refs, [dict(channel=1, start=0, end=3, clipped_left=True, clipped_right=True)])
        labels, _, refs = project(features, (1, 0, 0), 5, 10, 10)
        self.assertEqual(np.flatnonzero(labels[:, 1]).tolist(), [0, 1, 2, 3, 8, 9])
        self.assertEqual(
            refs,
            [
                dict(channel=1, start=0, end=4, clipped_left=True, clipped_right=False),
                dict(channel=1, start=8, end=10, clipped_left=False, clipped_right=True),
            ],
        )


class SplitTests(unittest.TestCase):
    def test_connected_aliases_clusters_digests_and_neighbors(self):
        keys = ["COMPASS_A.1", "COMPASS_NZ_A.2", "B", "C", "D", "E", "F"]
        keys += [f"independent{i}" for i in range(15)]
        items = {k: dict(primary="-", digest=k, counts=[1, 0, 0]) for k in keys}
        items[keys[1]]["primary"] = items["B"]["primary"] = "cluster"
        items["C"]["digest"] = items["B"]["digest"]
        items["F"]["primary"] = "NA"
        edges = [("C", "D"), ("E", "D")]
        self.assertEqual(prepare.assign_split(items, edges, seed=2), 2)
        self.assertEqual(len({items[k]["group"] for k in keys[:6]}), 1)
        self.assertEqual(len({items[k]["split"] for k in keys[:6]}), 1)
        self.assertEqual(len({r["group"] for r in items.values()}), len(keys) - 5)
        self.assertEqual({r["split"] for r in items.values()}, {"train", "val", "test"})
        alternate = {
            k: {a: r[a] for a in ["primary", "digest", "counts"]} for k, r in reversed(items.items())
        }
        prepare.assign_split(alternate, reversed(edges), seed=2)
        self.assertEqual(items, alternate)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.raw = Path(folder.name)
        self.seqs = _fixtures(self.raw)
        _fixture_build(self.raw, self.raw / "snapshot")
        self.corpus = Corpus(self.raw / "snapshot")

    def test_build_and_known_task_masks(self):
        c = self.corpus
        self.assertEqual(len(c.parents), 11)
        self.assertEqual(c.manifest["trna_checked"], 20)
        self.assertEqual(c.manifest["excluded"], {"metadata": 2, "no_labels": 1})
        self.assertEqual(c.manifest["ambiguous"], 11)
        for name, digest in c.manifest["files"].items():
            self.assertEqual(prepare.sha256(c.path / name), digest)
        key = "COMPASS_TOY00.1"
        self.assertEqual(
            c.features(key).tolist(), [[0, 20, 0], [7, 28, 1], [29, 37, 3], [41, 49, 2], [59, 72, 4]]
        )
        full = c.view(Window(key, 0, 72))
        self.assertEqual(full.sequence, self.seqs[key])
        self.assertEqual(full.labels.sum(axis=0).tolist(), [20, 21, 8, 8, 13])
        self.assertTrue(full.labels[10, 0] and full.labels[10, 1])
        self.assertFalse(full.known[10].any())  # ambiguity masks all tasks, including covered bases
        self.assertEqual(int(full.known.sum()), 71 * 5)
        partial = c.view(Window("COMPASS_TOY10.1", 30, 12))
        self.assertTrue(partial.known[:, :2].all())  # within-task background
        self.assertFalse(partial.known[:, 2:].any())  # absent task stays unknown
        self.assertFalse(partial.labels.any())

    def test_wrapped_read_and_illegal_windows(self):
        key = "COMPASS_TOY00.1"
        view = self.corpus.view(Window(key, 68, 16))
        self.assertEqual(view.sequence, self.seqs[key][-4:] + self.seqs[key][:12])
        self.assertTrue(view.labels[:4, 4].all())
        self.assertFalse(view.labels[4:, 4].any())
        self.assertTrue(view.labels[4:, 0].all())
        self.assertFalse(view.known[14].any())
        for window in [
            Window(key, 0, 73),
            Window(key, 0, 0),
            Window(key, -1, 2),
            Window(key, 72, 1),
            Window("COMPASS_TOY01.1", 68, 16),
        ]:
            with self.assertRaises(ValueError):
                self.corpus.view(window)

    def test_paired_alignment_and_indexed_sampling(self):
        c = self.corpus
        seen = set()
        for fraction in (0.0, 1.0):
            sampler = Sampler(c, 83, 49, (7, 13, 23), (0, 0, 1), fraction)
            copy = Sampler(c, 83, 49, (7, 13, 23), (0, 0, 1), fraction)
            events = [sampler.sample(i) for i in range(180)]
            for i in reversed(range(len(events))):
                event = events[i]
                self.assertEqual(event, copy.sample(i))
                long, short, j = event.main, event.short, event.offset
                self.assertEqual(long.id, short.id)
                parent = c.parents[long.id]
                self.assertEqual(parent["split"], "train")
                self.assertEqual((long.start + j) % parent["length"], short.start)
                self.assertTrue(0 <= j <= long.length - short.length)
                seq, target = c.view(long), c.view(short)
                idx = slice(j, j + short.length)
                self.assertEqual(seq.sequence[idx], target.sequence)
                np.testing.assert_array_equal(seq.labels[idx], target.labels)
                np.testing.assert_array_equal(seq.known[idx], target.known)
                seen.add((parent["circular"], short.start + short.length > parent["length"]))
                if fraction:
                    self.assertIn(event.focus, [span["channel"] // 2 for span in target.intervals])
        self.assertEqual(seen, {(False, False), (True, False), (True, True)})

    def test_preparation_rejects_wrong_rna_sequence(self):
        path = self.raw / "ALL.trna_list.tsv"
        text = path.read_text()
        bad = self.seqs["COMPASS_TOY00.1"][41:49]
        path.write_text(text.replace(bad, "NNNNNNNN", 1))
        with self.assertRaisesRegex(ValueError, "tRNA mismatch"):
            _fixture_build(self.raw, self.raw / "broken")


if __name__ == "__main__":
    unittest.main()
