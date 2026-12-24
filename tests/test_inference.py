"""Small CPU checks for the document interface and scoring rules."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "v45_main"), str(ROOT / "v41_six")]
from records import get, load_rows, write_predictions
from t4_release import classify
from q45 import slices
from inference41 import Local
import numpy as np


class DocumentTests(unittest.TestCase):
    def test_windows(self):
        for n in (1, 95, 96, 512, 513, 928, 929, 1803):
            parts = list(slices(np.arange(n)))
            rebuilt = np.concatenate([row[96:] if j else row for j, (row, _) in enumerate(parts)])
            np.testing.assert_array_equal(rebuilt, np.arange(n))
            self.assertAlmostEqual(sum(w for _, w in parts), 1)

    def test_calibration_is_per_document(self):
        params = get(ROOT / "v45_main/t4_release.json")["calibration"]
        raw = np.array([[0.1, 0.0, 0.2], [-100.0, -70.0, 0.0], [0.0, -20.0, -5.0]])
        p = classify(raw, params)
        np.testing.assert_allclose(p.sum(1), 1)
        for row, expected in zip(raw, p, strict=True):
            np.testing.assert_allclose(classify(row[None], params)[0], expected)

    def test_labels_preserve_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            rows = [dict(id=1, text="abc"), dict(id="1", text="def")]
            path.write_text(json.dumps(rows))
            write_predictions(Path(d), load_rows(path), [2, 0])
            self.assertEqual(
                get(Path(d) / "prediction.json"), [dict(id=1, label=2), dict(id="1", label=0)]
            )
            path.write_text(json.dumps(rows * 2))
            with self.assertRaises(RuntimeError):
                load_rows(path)

    def test_local_review_abstains(self):
        local = Local.__new__(Local)
        local.sig = np.zeros((2, 2, 2))
        for base in (0, 1, 2):
            self.assertEqual(local.decide(base, np.zeros(8), np.full((2, 1), np.nan)), base)
        local.sig[0, :, -1] = 1
        for base in (0, 2):
            self.assertEqual(local.decide(base, np.zeros(8), np.ones((2, 1))), base)


if __name__ == "__main__":
    unittest.main()
