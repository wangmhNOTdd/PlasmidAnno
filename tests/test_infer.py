import json
import unittest

import numpy as np
import torch

from genedetect.infer import postprocess, predict
from genedetect.metrics import Metrics
from genedetect.model import encode


class PositionModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, input_ids, attention_mask):
        assert not self.training and not torch.is_grad_enabled()
        assert attention_mask.bool().all()
        self.calls.append(input_ids[0].tolist())
        logits = torch.arange(input_ids.size(1), dtype=torch.float32)
        return logits[None, :, None].expand(1, -1, 5)


class InferenceTest(unittest.TestCase):
    def test_window_probability_mean(self):
        model = PositionModel()
        seq = "ACGTACG"
        result = predict(model, seq, "cpu", 4, 2)
        self.assertTrue(model.training)
        self.assertEqual(model.calls, [encode(seq[i : i + 4]) for i in [0, 2, 4]])
        a, b, c, d = torch.arange(4).float().sigmoid().tolist()
        expected = [a, b, (c + a) / 2, (d + b) / 2, (c + a) / 2, (d + b) / 2, c]
        np.testing.assert_allclose(result[:, 0], expected, atol=1e-7)
        self.assertEqual(result.shape, (7, 5))

    def test_short_circle_rotated_once(self):
        model = PositionModel().eval()
        probs = predict(model, "ACG", "cpu", 8, 2, circular=True)
        self.assertFalse(model.training)
        self.assertEqual(model.calls, [encode("ACG"), encode("GAC")])
        a, b, c = torch.arange(3).float().sigmoid().tolist()
        np.testing.assert_allclose(probs[:, 4], [(a + b) / 2, (b + c) / 2, (c + a) / 2])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            predict(PositionModel(), "A", "cpu", 1, 1)
        with self.assertRaises(ValueError):
            predict(PositionModel(), "", "cpu")
        for bad in [np.full((2, 5), np.nan), np.ones((2, 7)), np.full((1, 5), 1.1)]:
            with self.assertRaises(ValueError):
                postprocess(bad)

    def test_per_channel_cleanup_and_thresholds(self):
        probs = np.zeros((10, 5))
        probs[[1, 2, 4, 5, 9], 0] = 0.8
        probs[:5, 2] = 0.5
        calls = postprocess(probs, [0.5, 0.5, 0.4, 0.5, 0.5], min_len=5, min_gap=2)
        self.assertEqual([(r["start"], r["end"], r["channel"]) for r in calls], [(0, 5, 2), (1, 6, 0)])
        self.assertAlmostEqual(calls[1]["score"], 4 * 0.8 / 5)
        self.assertTrue(calls[0]["edge_left"])
        self.assertFalse(calls[0]["edge_right"])
        self.assertEqual(len(postprocess(probs, min_gap=1, min_len=1)), 3)

    def test_origin_gap_and_full_circle(self):
        probs = np.zeros((10, 5))
        probs[[7, 8, 9, 1, 2], 1] = 1
        probs[1:, 4] = 1
        calls = postprocess(probs, circular=True, min_gap=2)
        self.assertEqual([(r["channel"], r["start"], r["end"]) for r in calls], [(4, 0, 10), (1, 7, 13)])
        self.assertFalse(any(r["edge_left"] or r["edge_right"] for r in calls))
        self.assertAlmostEqual(calls[1]["score"], 5 / 6)
        self.assertFalse(postprocess(np.zeros((1, 5)), min_len=1, circular=True))

    def test_optional_outward_shift_only_for_cds(self):
        p = np.array([0.05, 0.39, 0.48, 0.56, 0.8, 0.6, 0.54, 0.47, 0.38, 0.03])
        probs = np.broadcast_to(p[:, None], (10, 5))

        def spans(**kwargs):
            return [(r["channel"], r["start"], r["end"]) for r in postprocess(probs, **kwargs)]

        self.assertEqual(spans(), [(i, 3, 7) for i in range(5)])
        self.assertEqual(spans(refine=1)[:2], [(0, 2, 8), (1, 2, 8)])
        self.assertEqual(spans(refine=128), [(0, 1, 9), (1, 1, 9), (2, 3, 7), (3, 3, 7), (4, 3, 7)])
        # Refinement occurs before removal of short runs.
        self.assertEqual(spans(refine=2, min_len=8), [(0, 1, 9), (1, 1, 9)])
        for bad in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                spans(refine=bad)

    def test_refinement_on_circles_is_rotation_equivariant(self):
        p = np.array([0.02, 0.49, 0.57, 0.65, 0.6, 0.49, 0.05, 0.02])
        probs = np.zeros((len(p), 5))
        for shift in range(len(p)):
            probs[:, 1] = np.roll(p, shift)
            (call,) = postprocess(probs, circular=True, min_gap=1, refine=128)
            start = (1 + shift) % len(p)
            self.assertEqual((call["start"], call["end"]), (start, start + 5))
            self.assertFalse(call["edge_left"] or call["edge_right"])

    def test_refinement_ties_and_neighboring_run(self):
        probs = np.zeros((6, 5))
        probs[:, 0] = [0.625, 0.375, 0.125, 0.25, 0.94, 0.01]
        calls = postprocess(probs, min_len=1, min_gap=1, refine=128)
        # Equal drops at 0→1 and 1→2 keep the first run's edge. The large drop
        # at 4→5 belongs to a different run and cannot pull the first run over.
        self.assertEqual([(r["start"], r["end"]) for r in calls], [(0, 1), (4, 5)])


class MetricTest(unittest.TestCase):
    def test_original_instances_and_visible_clip(self):
        labels = np.zeros((10, 5))
        labels[2:8, 0] = labels[:5, 1] = 1
        ref = [
            dict(channel=0, start=2, end=6),
            dict(channel=0, start=5, end=8),
            dict(channel=1, start=0, end=5, clipped_left=True),
        ]
        m = Metrics()
        m.update(labels, labels, np.ones_like(labels), postprocess(labels), ref)
        task = m.compute()["tasks"]["CDS"]
        self.assertEqual(task["base"]["f1"], 1)
        self.assertEqual(task["exact"]["fp"], 1)
        self.assertEqual(task["exact"]["fn"], 2)
        self.assertEqual(task["interior_exact"]["tp"], 0)
        self.assertEqual(task["edge_exact"]["tp"], 1)
        self.assertEqual(task["clipped_recall"], 1)

    def test_unknowns_and_empty_denominators(self):
        probs = np.zeros((8, 5))
        probs[:, 0] = probs[:4, 4] = 1
        mask = np.zeros_like(probs, dtype=bool)
        mask[:5, 0] = True
        targets = np.where(mask, 1, -1)
        m = Metrics()
        m.update(probs, targets, mask, postprocess(probs), [dict(channel=0, start=0, end=5)])
        report = m.compute()
        self.assertEqual(report["micro"]["known_bases"], 5)
        self.assertEqual(report["micro"]["ignored_predictions"], 2)
        self.assertEqual(report["micro"]["base"]["recall"], 1)
        self.assertIsNone(report["micro"]["base"]["precision"])
        self.assertIsNone(report["tasks"]["array"]["base"]["f1"])
        self.assertIsNone(report["tasks"]["array"]["exact"]["recall"])
        json.dumps(report, allow_nan=False)

    def test_circular_duplicate_calls_and_record_scope(self):
        target = np.zeros((9, 5))
        target[[7, 8, 0, 1], 4] = 1
        known = np.ones_like(target)
        calls = postprocess(target, circular=True)
        m = Metrics()
        m.update(target, target, known, calls * 2, circular=True)
        m.update(target * 0, target, known, [], circular=True)
        report = m.compute()
        self.assertEqual(report["records"], 2)
        task = report["tasks"]["array"]
        self.assertEqual(task["exact"]["tp"], 1)
        self.assertEqual(task["exact"]["fp"], 1)
        self.assertEqual(task["exact"]["fn"], 1)
        self.assertEqual(task["decoded_base"]["fn"], 4)
        self.assertEqual(task["edge_exact"]["tp"], 0)

    def test_bad_reference_is_not_scored(self):
        x = np.zeros((10, 5))
        m = Metrics()
        with self.assertRaises(ValueError):
            m.update(x, x, x, [], [dict(start=4, end=11, channel=0)])
        self.assertEqual(m.compute()["records"], 0)
