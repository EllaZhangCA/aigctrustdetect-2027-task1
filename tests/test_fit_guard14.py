"""CPU regression tests for Guard14 calibration panel validation."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v45_main"))
import fit_guard14 as fit14
import numpy as np


class PanelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(81)
        n = 180
        groups = np.arange(n) // 3
        self.panel = dict(
            q14=rng.normal(size=(n, 3)),
            q4=rng.normal(size=(n, 3)),
            raw=rng.normal(size=(n, 7, 3)),
            lengths=np.arange(1, n + 1),
            scripts=np.repeat("LATIN", n),
            labels=np.arange(n) % 3,
            groups=groups,
            proxy=groups % 6,
        )

    def test_missing_proxy_and_bad_lengths_fail_before_fitting(self):
        proxy = self.panel["proxy"]
        for key, value in (
            ("proxy", np.where(proxy == 5, np.nan, proxy)),
            ("proxy", np.where(proxy == 5, " ", proxy.astype(str))),
            ("groups", np.where(proxy == 5, np.inf, self.panel["groups"])),
            ("lengths", np.ones((len(proxy), 2))),
            ("lengths", np.full(len(proxy), -1)),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                fit14.fit(**(self.panel | {key: value}))

    def test_bad_metadata_never_reaches_crossfit(self):
        n = len(self.panel["labels"])
        invalid = [(k, self.panel[k][:, None]) for k in
                   ("labels", "lengths", "scripts", "groups", "proxy")]
        for key in ("groups", "proxy"):
            for x in (np.nan, np.inf, -np.inf, "", " \t", b" ", "\u3000"):
                invalid.append((key, np.full(n, x)))
        invalid.extend(("lengths", np.full(n, x)) for x in (np.nan, np.inf, -1, "4"))
        invalid.extend([("proxy", self.panel["proxy"] % 5), ("labels", np.zeros(n))])
        with patch.object(fit14, "crossfit") as cf:
            for key, value in invalid:
                with self.subTest(key=key, dtype=value.dtype), self.assertRaises(RuntimeError):
                    fit14.fit(**(self.panel | {key: value}))
            for key in ("q14", "q4", "raw"):
                for bad in (np.inf, np.nan):
                    values = self.panel[key].copy()
                    values.flat[0] = bad
                    with self.assertRaises(RuntimeError):
                        fit14.fit(**(self.panel | {key: values}))
            cf.assert_not_called()

    def test_omit_entire_linked_source(self):
        groups, proxy = self.panel["groups"], self.panel["proxy"]
        proxy[0] = 1  # Source zero now spans proxies zero and one.
        with patch.object(fit14, "crossfit", wraps=fit14.crossfit) as cf:
            spec = fit14.fit(**self.panel)
        self.assertEqual(cf.call_count, 12)
        for i, call in enumerate(cf.call_args_list):
            omitted = set(groups[proxy == i // 2])
            self.assertEqual(set(call.args[2]), set(groups) - omitted)
        self.assertEqual([len(h["mean"]) for h in spec["reviewers"]], [23] * 6)


if __name__ == "__main__":
    unittest.main()
