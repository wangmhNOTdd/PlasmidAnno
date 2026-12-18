"""CPU-only annotation tests with a deterministic five-channel toy checkpoint."""

import csv
import gzip
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from genedetect import engine
from scripts.annotate import annotate, main, read_fasta


class AnnotationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.fasta, self.tsv, self.gff = root / "in.fa", root / "calls.tsv", root / "calls.gff3"
        self.ckpt = root / "model.pt"
        cfg = engine.settings(Path(__file__).resolve().parents[1] / "configs/v1.json")
        cfg.update(
            base="tiny",
            long_bp=8,
            overlap=2,
            tasks=["tRNA", "array"],
            thresholds=[0.5, 0.5, 0.95, 0.5, 0.5],
            min_gap=[2] * 5,
            min_len=[4] * 5,
        )
        model = engine.init(cfg, "cpu")
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(1)
        engine.save(self.ckpt, model, cfg, "toy", engine.base_digest(cfg), 1)

    def _rows(self):
        with self.tsv.open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def test_cli_multirecord_fasta(self):
        gz = self.fasta.with_suffix(".fa.gz")
        with gzip.open(gz, "wt") as stream:
            stream.write(">first/a note\nactgryn\nttt\n>second\ntgca\n")
        self.assertEqual(list(read_fasta(gz)), [("first/a", "ACTGNNNTTT"), ("second", "TGCA")])
        with redirect_stdout(io.StringIO()):
            main(
                [
                    "--checkpoint",
                    str(self.ckpt),
                    "--fasta",
                    str(gz),
                    "--out",
                    str(self.tsv),
                    "--gff3",
                    str(self.gff),
                ]
            )
        calls = self._rows()
        self.assertEqual(len(calls), 4)
        self.assertEqual({(r["task"], r["strand"]) for r in calls}, {("tRNA", "-"), ("array", ".")})
        self.assertEqual([r["end"] for r in calls], ["10", "10", "4", "4"])
        self.assertTrue(all(r["start"] == "0" and r["edge_right"] == "1" for r in calls))
        self.assertIn("first%2Fa\tGeneDetect\tregion\t1\t10\t", self.gff.read_text())

    def test_same_id_for_origin_crossing(self):
        self.fasta.write_text(">toy\nACGTACGTAA\n")
        probs = np.zeros((10, 5))
        probs[[8, 9, 0, 1], 4] = 0.9
        with patch("scripts.annotate.predict", return_value=probs) as predict:
            count = annotate(self.ckpt, self.fasta, self.tsv, gff3=self.gff, circular=True)
            self.assertEqual(predict.call_args.args[-3:], (8, 2, True))
        self.assertEqual(count, (1, 1))
        first, last = self._rows()
        self.assertEqual((first["id"], last["id"]), ("gd1", "gd1"))
        self.assertEqual((first["part"], last["part"]), ("1/2", "2/2"))
        self.assertEqual(
            (first["start"], first["end"], last["start"], last["end"]), ("8", "10", "0", "2")
        )
        self.assertEqual((first["edge_right"], last["edge_left"]), ("0", "0"))
        gff = self.gff.read_text()
        self.assertEqual(gff.count("ID=gd1;"), 2)
        self.assertIn("\tregion\t9\t10\t", gff)
        self.assertIn("\tregion\t1\t2\t", gff)

    def test_invalid_record_preserves_existing_output(self):
        self.tsv.write_text("previous")
        self.fasta.write_text(">a\nACTG\n>a\nTT\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            annotate(self.ckpt, self.fasta, self.tsv, gff3=self.gff)
        self.assertEqual(self.tsv.read_text(), "previous")
        self.assertFalse(self.gff.exists())
        with self.assertRaisesRegex(ValueError, "distinct"):
            annotate(self.ckpt, self.fasta, self.fasta)
        for malformed in ("AGTC", ">a\n", ">a\nAC-G", ">\nGT", ""):
            self.fasta.write_text(malformed)
            with self.assertRaises(ValueError):
                list(read_fasta(self.fasta))
