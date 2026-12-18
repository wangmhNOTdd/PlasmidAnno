"""Invariance and candidate generation checks on synthetic strings."""

import itertools
import random
import unittest

from genedetect.grouping import Sketch, _minimal_rotation, fingerprint, near_pairs, sketch


def reverse_complement(s):
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def random_input(n):
    return "".join(random.Random(n).choices("ACGT", k=n))


class GroupingTests(unittest.TestCase):
    def test_fallback_matches_exhaustive_rotations(self):
        for n in range(1, 9):
            for letters in itertools.product(b"AC", repeat=n):
                s = bytes(letters)
                expected = min(s[i:] + s[:i] for i in range(n))
                self.assertEqual(_minimal_rotation(s), expected)

    def test_exact_and_sketch_invariance(self):
        examples = [
            "A",
            "c",
            "N",
            "AAAAA",
            "ACGT" * 20,
            "ACGT" * 20 + "C",
            "G" * 49 + "ACGT" + "T" * 60,
            "ACGT" + "A" * 60 + "ACGT" + "A" * 60 + "G",
            random_input(192) + "N",
            random_input(15360),
        ]
        for s in examples:
            exact, sample = fingerprint(s), sketch(s)
            for seq in (s.upper(), reverse_complement(s.upper())):
                offsets = range(len(s)) if len(s) < 200 else (0, 3, 57, 8383)
                for i in offsets:
                    shifted = seq[i:] + seq[:i]
                    self.assertEqual(fingerprint(shifted), exact)
                    self.assertEqual(sketch(shifted), sample)
        self.assertNotEqual(fingerprint("ACGT" * 20), fingerprint("ACGT" * 19 + "ACGN"))
        with self.assertRaises(ValueError):
            fingerprint("")

    def test_near_pairs(self):
        s = random_input(30_000)
        changed = ("C" if s[0] == "A" else "A") + s[1:]
        self.assertNotEqual(fingerprint(s), fingerprint(changed))
        m = {
            "original": sketch(s),
            "edit": sketch(reverse_complement(changed)),
            "other": sketch(random_input(30_001)),
            "shorter": sketch(s[:20_000]),
            "low1": sketch("ACGT" * 500),
            "low2": sketch("ACGT" * 500),
        }
        self.assertEqual(list(near_pairs(m)), [("edit", "original")])

    def test_prefix_filter_equals_all_pairs(self):
        rng = random.Random(42)
        sample = [i.to_bytes(8, "little") for i in range(110)]
        m = {
            str(i): Sketch(rng.randint(950, 1020), frozenset(rng.sample(sample, rng.randint(81, 96))))
            for i in range(60)
        }
        expected = set()
        for a, b in itertools.combinations(sorted(m), 2):
            n, x = m[a]
            k, y = m[b]
            if min(n, k) / max(n, k) >= 0.95 and len(x & y) / max(len(x), len(y)) >= 0.85:
                expected.add((a, b))
        self.assertTrue(expected)
        self.assertEqual(set(near_pairs(m)), expected)
        self.assertEqual(list(near_pairs(m)), list(near_pairs(dict(reversed(m.items())))))


if __name__ == "__main__":
    unittest.main()
