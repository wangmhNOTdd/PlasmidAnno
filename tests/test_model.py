"""CPU checks. The fixed public checkpoint test is skipped on a clean checkout."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genedetect import CHANNELS
from genedetect.model import PAD_ID, build_model, encode
from scripts import fetch_model

FOLDER = Path(__file__).resolve().parents[1] / "artifacts/generanno"


class ModelTest(unittest.TestCase):
    def test_encoding(self):
        self.assertEqual(CHANNELS, ("CDS+", "CDS-", "tRNA+", "tRNA-", "array"))
        self.assertEqual(PAD_ID, 3)
        self.assertEqual(encode("AcgTNr-"), [32, 33, 34, 40, 37, 37, 37])
        self.assertEqual(encode(""), [])

    def test_freezing_and_backward(self):
        model = build_model("tiny", 1)
        ids = torch.tensor([encode("AGTNC")])
        y = model(ids, ids != PAD_ID)
        self.assertEqual(y.shape, (1, 5, 5))
        y.square().mean().backward()
        for name, p in model.named_parameters():
            expected = name.startswith(("head.", "encoder.layers.1.", "encoder.norm."))
            self.assertEqual(p.requires_grad, expected, name)
            self.assertEqual(p.grad is not None, expected, name)
            if expected:
                self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_invalid_depth_and_length(self):
        for n in (-1, 3):
            with self.assertRaises(ValueError):
                build_model("tiny", n)
        model = build_model("tiny", 0)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        for length in (0, 8193):
            ids = torch.ones((1, length), dtype=torch.long)
            with self.assertRaises(ValueError):
                model(ids, ids != PAD_ID)

    @torch.no_grad()
    def test_padding_and_bidirectional_context(self):
        model = build_model("tiny", 0).eval()
        ids = torch.tensor([encode("ATC"), encode("AGG")])
        y = model(ids, torch.ones_like(ids))
        self.assertFalse(torch.equal(y[0, 0], y[1, 0]))
        padded = torch.nn.functional.pad(ids, (0, 2), value=PAD_ID)
        mask = padded != PAD_ID
        padded[:, -1] = 32  # masked key values must not affect valid rows
        torch.testing.assert_close(y, model(padded, mask)[:, :3])

    @unittest.skipUnless((FOLDER / "model.safetensors").exists(), "fetch_model.py required")
    @torch.no_grad()
    def test_offline_cds_parity(self):
        # Recorded from the original f82bd1f7 GenerannoForTokenClassification
        # (transformers 4.56.0, FP32 CPU SDPA, no BOS/EOS). Its per-sample output
        # packs all + positions before - positions, followed by any padding.
        seqs = ["ACGNTTACG", "TANCT"]
        expected = [
            [
                [-4.808218, -4.827645],
                [-4.781918, -4.833513],
                [-4.867865, -5.014951],
                [-4.983644, -5.091764],
                [-5.174048, -4.860241],
                [-5.345026, -4.849909],
                [-5.348219, -4.683359],
                [-5.377681, -4.641520],
                [-5.382401, -4.627027],
            ],
            [
                [-8.150991, -4.447548],
                [-8.209791, -4.502663],
                [-8.223214, -4.660955],
                [-8.454190, -4.711952],
                [-8.437760, -4.568389],
            ],
        ]
        model = build_model(FOLDER, 2).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 35238405)
        ids = torch.tensor([encode(seqs[0]), encode(seqs[1]) + [PAD_ID] * 4])
        out = model(ids, ids != PAD_ID)
        for row, reference in zip(out, expected):
            torch.testing.assert_close(
                row[: len(reference), :2], torch.tensor(reference), atol=1e-4, rtol=0.0
            )


class ModelDownloadTest(unittest.TestCase):
    def test_checksum_failure_and_offline_verification(self):
        good = b"verified"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(fetch_model, "SHA256", {"dummy": hashlib.sha256(good).hexdigest()}),
            patch.object(
                fetch_model, "urlopen", side_effect=[io.BytesIO(b"bad"), io.BytesIO(good)]
            ) as request,
        ):
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                fetch_model.fetch(folder)
            self.assertEqual(list(folder.iterdir()), [])
            fetch_model.fetch(folder)
            fetch_model.fetch(folder, check=True)
            self.assertEqual(request.call_count, 2)
            self.assertEqual((folder / "dummy").read_bytes(), good)
