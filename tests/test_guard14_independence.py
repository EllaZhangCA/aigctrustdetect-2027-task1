"""Exercise the released decision with fixed scores. No model files are loaded."""

import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v45_main"))
import guard14 as guard
import numpy as np


class IndependenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = guard.get(guard.MANIFEST)
        rng = np.random.default_rng(451222)
        cls.rows = np.arange(263)
        cls.x, cls.y = rng.normal(size=(2, len(cls.rows), 3)) * 4
        cls.raw = rng.normal(size=(len(cls.rows), 7, 3)) * 4
        # Give the auxiliary channels a reason to challenge both directions.
        sign = np.sign(cls.x[:, 2] - cls.x[:, 0])[:, None]
        cls.raw[:, :, 2] -= 6 * sign
        cls.raw[:, :, 0] += 6 * sign
        cls.texts = np.resize(["Latin text " * 60, "文" * 300, "عربي " * 90], len(cls.rows))
        cls.base = guard.linear(guard.feats(cls.x), cls.spec["primary"]).argmax(1)

    def score(self, idx):
        return guard.decide(
            self.texts[idx], self.x[idx], self.y[idx], self.raw[idx], self.spec
        )

    def test_batches_and_order(self):
        expected = self.score(self.rows)
        changed = self.base != expected
        self.assertEqual(set(zip(self.base[changed], expected[changed])), {(0, 2), (2, 0)})
        order = np.random.default_rng(81).permutation(self.rows)
        for size in [1, 7, 127, 128, 129]:
            with self.subTest(size=size):
                result = np.concatenate(
                    [self.score(order[j : j + size]) for j in range(0, len(order), size)]
                )
                np.testing.assert_array_equal(result[np.argsort(order)], expected)

    def test_replace_and_duplicate_neighbors(self):
        expected = self.score(self.rows)
        for i in np.flatnonzero(expected != self.base):
            idx = np.full(129, (i + 1) % len(self.rows))
            idx[64] = i
            np.testing.assert_array_equal(self.score(idx), expected[idx])
        duplicate = np.repeat(self.rows, 1 + self.rows % 5)
        np.testing.assert_array_equal(self.score(duplicate), expected[duplicate])
        # Change only the text, keeping all scores that previously caused a reversal.
        result = guard.decide(["Русский"] * len(self.rows), self.x, self.y, self.raw, self.spec)
        np.testing.assert_array_equal(result, self.base)

    def test_boundaries_and_vetoes(self):
        for base, threshold, side in [(0, 2 / 3, 1.0), (2, 0.5, 0.0)]:
            for count in (4, 5):
                with self.subTest(base=base, votes=count):
                    p = np.full((6, 5), threshold)
                    p[:count] = np.nextafter(threshold, side)
                    p[-1, 4] = np.inf
                    before = np.array([base, base, 1, base, base])
                    after = np.array([2 - base, 2 - base, 2 - base, 1, 2 - base])
                    permit = np.array([True, False, True, True, True])
                    expected = before.copy()
                    if count == 5:
                        expected[0] = 2 - base
                    np.testing.assert_array_equal(guard.resolve(before, after, permit, p), expected)

    def test_nonfinite_channels(self):
        for k in range(3):
            for value in [np.nan, np.inf, -np.inf]:
                with self.subTest(channel=k, value=value):
                    scores = [a.copy() for a in (self.x, self.y, self.raw)]
                    scores[k].flat[-1] = value
                    with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
                        guard.decide(self.texts, *scores, self.spec)

    def test_stage_passes_only_text_to_reader(self):
        reader = Mock(return_value=np.zeros((5, 3)))
        stubs = {
            "device41": SimpleNamespace(init=lambda: None),
            "channels": SimpleNamespace(Small=lambda: reader, Reader=None),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, stubs):
            source, output = Path(tmp) / "rows.json", Path(tmp) / "scores.npy"
            source.write_text(json.dumps([{"id": "sentinel", "text": "plain text"}]))
            argv = [guard.__file__, str(source), str(output), "--stage", "small"]
            with patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()):
                runpy.run_path(guard.__file__, run_name="__main__")
            reader.assert_called_once_with("plain text")

    def test_id_only_used_for_serialization(self):
        stages = {"small": self.raw[:, :5], "8": self.raw[:, 5], "14": self.raw[:, 6],
                  "q14": self.x, "q4": self.y}

        def run(command, check):
            # Stub network scores at the subprocess boundary.
            source, dest, _, stage = command[-4:]
            self.assertEqual([r["text"] for r in guard.load_rows(Path(source))], self.texts.tolist())
            np.save(dest, stages[stage])

        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, "verify"), patch.object(
            guard.subprocess, "run", side_effect=run
        ):
            for j, ids in enumerate([self.rows.tolist(), [f"z{n}" for n in self.rows[::-1]]]):
                src, dest = Path(tmp) / "input.json", Path(tmp) / str(j)
                src.write_text(json.dumps([dict(id=i, text=t) for i, t in zip(ids, self.texts)]))
                with patch.object(guard, "decide", wraps=guard.decide) as decide:
                    guard.predict(src, dest)
                    self.assertEqual(decide.call_args.args[0], self.texts.tolist())
                rows = guard.get(dest / "prediction.json")
                self.assertEqual([r["id"] for r in rows], ids)
                np.testing.assert_array_equal([r["label"] for r in rows], self.score(self.rows))
