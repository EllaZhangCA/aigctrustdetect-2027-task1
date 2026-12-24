"""CPU tests for Guard14 voting and document independence."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v45_main"))
from guard14 import MANIFEST, decide, family, get, resolve
import numpy as np


class GuardTests(unittest.TestCase):
    def test_support_and_veto(self):
        base = np.array([0, 0, 2, 2, 1, 0, 2, 0])
        proposal = np.array([2, 2, 0, 0, 2, 1, 2, 2])
        covered = np.ones(8, dtype=bool)
        covered[-1] = False
        p = np.tile([0.91, 0.91, 0.41, 0.41, 0.95, 0.95, 0.01, 0.99], (6, 1))
        p[0, :4] = 0.6
        p[1, [1, 3]] = 0.6
        np.testing.assert_array_equal(resolve(base, proposal, covered, p), [2, 0, 0, 2, 1, 0, 2, 0])

    def test_thresholds_are_strict(self):
        base = np.array([0, 2, 0])
        p = np.tile([2 / 3, 0.5, 0.99], (6, 1))
        p[0, 2] = np.nan
        np.testing.assert_array_equal(resolve(base, 2 - base, np.ones(3, dtype=bool), p), base)

    def test_script_coverage(self):
        self.assertEqual(family("1234"), "")
        self.assertEqual(family("Русский текст"), "CYRILLIC")
        self.assertEqual(family("文言文"), "CJK")
        self.assertEqual(family("عربي"), "ARABIC")

    def test_single_document(self):
        spec = get(MANIFEST)
        rng = np.random.default_rng(81)
        texts = ["text", "文", "عربي", "Русский", "!"] * 10
        n = len(texts)
        x, y = rng.normal(size=(2, n, 3))
        raw = rng.normal(size=(n, 7, 3))
        out = decide(texts, x, y, raw, spec)
        for i, t in enumerate(texts):
            j = slice(i, i + 1)
            self.assertEqual(out[i], decide([t], x[j], y[j], raw[j], spec)[0])


if __name__ == "__main__":
    unittest.main()
