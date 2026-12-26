"""Regression tests against stored CPU fixtures and archived XNysTrace-Results records."""

from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import paired, statistics
from experiments.operators.common import results_dir
from paper import tables as paper_tables
from verification import records
from xnystrace import estimate, repair
from xnystrace.certificates import witness_bounds
from xnystrace.estimators import gram_matrices, loo_terms, variance_estimates


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=5e-13)


class ReferenceFixtureRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = Path(__file__).parent / "fixtures" / "paired_reference.npz"
        with np.load(fixture, allow_pickle=False) as data:
            cls.ref = dict(data)

    def test_variances_and_cancellation_rescue(self):
        ref = self.ref
        g, y = ref["G"], ref["Y"]
        _, n, m = g.shape
        d = n - m + 1
        terms = loo_terms(g, y, *gram_matrices(g, y, np, require_dot_range=True), np)
        v = variance_estimates(terms.z, terms.delta, d)
        native = (d * terms.z - terms.q).var(axis=1, ddof=1) / m
        np.testing.assert_array_equal(terms.rescue, ref["rescue"])
        for ref_key, actual in zip(
            ("T", "V0", "U", "Lw", "Lite"),
            (terms.trace, native, v.marginal, v.leading, v.rational),
        ):
            with self.subTest(field=ref_key):
                _assert_close(actual, ref[ref_key])

    def test_witness_bounds_and_selection(self):
        ref = self.ref
        for i, (g, y, dy) in enumerate(zip(ref["G"], ref["Y"], ref["dy"])):
            with self.subTest(sketch=i):
                raw = estimate(g, y)
                _assert_close(raw.interval, ref["endpoints"][i, 0, 4, 0])
                candidates = witness_bounds(raw, dg=0.0, dy=dy)
                _assert_close(candidates, ref["floors"][i])
                self.assertEqual(int(np.argmax(candidates)), int(ref["pick"][i]))
                _assert_close([candidates[0], max(candidates)], ref["floor"][i])

    def test_repaired_endpoints(self):
        ref = self.ref
        actual = np.empty_like(ref["endpoints"])
        z = NormalDist().inv_cdf(0.975)
        for i, t in enumerate(ref["T"]):
            for j, bound in enumerate(ref["floor"][i]):
                for k, key in enumerate(("V0", "V0", "U", "Lw", "Lite")):
                    q = ref["quantiles"][i, k] if k == 1 else z
                    h = q * np.sqrt(ref[key][i])
                    actual[i, j, k, 0] = (t - h, t + h)
                    for r, method in enumerate(("cut", "move", "expand"), 1):
                        out = repair(t, t - h, t + h, bound, method=method)
                        self.assertEqual(out.flag, bound > ref["endpoints"][i, j, k, 0, 1])
                        actual[i, j, k, r] = out.interval
        _assert_close(actual, ref["endpoints"])

    def test_ill_conditioned_stress_sketch(self):
        g, y = self.ref["stress_G"], self.ref["stress_Y"]
        grams = gram_matrices(g[None], y[None], np, require_dot_range=True)
        terms = loo_terms(g[None], y[None], *grams, np)
        self.assertGreater(terms.condition[0], 2e6)
        self.assertTrue(bool(terms.rescue[0]))
        raw = estimate(g, y)
        self.assertTrue(np.isfinite(raw.variance) and raw.variance >= 0.0)
        self.assertTrue(raw.interval[0] <= raw.trace <= raw.interval[1])
        truth = 4 + (len(g) - 4) * 2.0**-26
        cands = witness_bounds(raw, dg=0.0, dy=0.0)
        self.assertTrue(cands)
        self.assertTrue(0.0 <= min(cands) <= max(cands) <= truth)

    def test_batch_evaluate_consistency(self):
        ref = self.ref
        batch = paired.evaluate_batch(ref["G"], ref["Y"], ref["dy"], np)
        field_pairs = (
            ("trace", "T"),
            ("native", "V0"),
            ("marginal", "U"),
            ("leading", "Lw"),
            ("rational", "Lite"),
            ("bound", "floor"),
            ("candidate_bounds", "floors"),
            ("endpoints", "endpoints"),
            ("quantiles", "quantiles"),
        )
        for new_key, old_key in field_pairs:
            with self.subTest(field=new_key):
                _assert_close(batch[new_key], ref[old_key])
        np.testing.assert_array_equal(batch["rescue"], ref["rescue"])
        np.testing.assert_array_equal(batch["selected_witness"], ref["pick"])


class HistoricalBlockTests(unittest.TestCase):
    def test_initial_block_only_sweep_fields_merge_cleanly(self):
        case = dict(name="test_case", m=2, paths=2, block=1)
        with TemporaryDirectory() as tmp:
            blk_dir = Path(tmp) / "blocks" / case["name"]
            blk_dir.mkdir(parents=True)
            base = dict(
                id=np.array([0], dtype=np.int64),
                trace=np.array([1.0]),
                bound=np.zeros((1, 2)),
                endpoints=np.ones((1, 2, 5, 4, 2)),
            )
            np.savez(blk_dir / "000000.npz", **base, sweep_H=np.eye(2)[None], sweep_bound=np.zeros((1, 7, 4)))
            base2 = dict(base, id=np.array([1], dtype=np.int64))
            np.savez(blk_dir / "000001.npz", **base2)
            loaded = records.read_case_blocks(case, Path(tmp), allow_legacy=True)
            merged = records.build_case_record(case, loaded, allow_legacy=True)
        np.testing.assert_array_equal(merged.arrays["id"], [0, 1])
        self.assertNotIn("sweep_H", merged.arrays)
        self.assertNotIn("sweep_bound", merged.arrays)


def _has_historical_wine():
    try:
        return (records.default_paired_dir(results_dir()) / "plan.json").is_file()
    except FileNotFoundError:
        return False


@unittest.skipUnless(_has_historical_wine(), "Requires XNysTrace-Results archive")
class ArchivedResultsAndHeterogeneityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paired_root = records.default_paired_dir(results_dir())
        cls.plan, _ = records.read_study_plan(cls.paired_root, allow_legacy=True)
        cls.inv = records.collect_study_blocks(
            cls.plan,
            cls.paired_root,
            allow_legacy=True,
            require_witnesses=False,
            require_complete=True,
        )
        cls.case = cls.inv.case_records["wine_m11_b30"]
        cls.summary = statistics.summarize_study(
            cls.plan["cases"], cls.inv.case_blocks, cls.inv.case_records
        )

    def test_archived_wine_counts_and_sketches(self):
        totals, _ = records.trace_sketches(self.case, [])
        self.assertEqual(
            totals,
            {
                "paths": 4096,
                "raw_hits": 3412,
                "expanded_hits": 4043,
                "flags": 643,
                "recovered": 631,
                "recovered_with_flag": 619,
                "recovered_without_flag": 12,
                "flagged_misses": 24,
            },
        )

        _, rows = records.trace_sketches(self.case, [1, 43, 206])
        self.assertEqual(
            [(r["block"], r["offset"], r["flag"], r["recovered"]) for r in rows],
            [
                ("000000.npz", 1, True, True),
                ("000000.npz", 43, True, False),
                ("000128.npz", 78, False, True),
            ],
        )
        for row in rows:
            with np.load(self.paired_root / "blocks" / "wine_m11_b30" / row["block"], allow_pickle=False) as blk:
                norm = records.normalize_arrays(dict(blk))
                idx = row["offset"]
                self.assertEqual(row["id"], int(norm["id"][idx]))
                self.assertEqual(row["B"], float(norm["bound"][idx, 1]))
                for tag, m_idx in (("raw", 0), ("expanded", 3)):
                    np.testing.assert_array_equal(
                        [row[f"{tag}_lower"], row[f"{tag}_upper"]],
                        norm["endpoints"][idx, 1, 4, m_idx],
                    )

        _, boundary_rows = records.trace_sketches(self.case, [128, 127])
        self.assertEqual(
            [(r["block"], r["offset"]) for r in boundary_rows],
            [("000128.npz", 0), ("000000.npz", 127)],
        )
        for invalid_id in (-1, 4096):
            with self.assertRaises(ValueError):
                records.trace_sketches(self.case, [invalid_id])

    def test_full_paired_table_and_section6_heterogeneity_claims(self):
        # Full paired table: 26 * 97 = 2,522 rows, including 26 * 15 = 390 witness contrasts.
        self.assertEqual(len(self.summary.paired), 2522)
        self.assertEqual(sum(1 for r in self.summary.paired if r["comparison"] == "witness"), 390)

        het_rows = paper_tables.heterogeneity_rows(self.summary, self.inv.case_records)
        het_sum = {r["contrast"]: r for r in paper_tables.heterogeneity_summary_rows(het_rows)}

        lvm = het_sum["leading_vs_marginal"]
        self.assertEqual((lvm["mean_lower"], lvm["ci_below_zero"], lvm["ci_above_zero"]), (16, 13, 5))
        self.assertAlmostEqual(lvm["median_rel_pct"], -3.81, places=2)

        rvm = het_sum["rational_vs_marginal"]
        self.assertEqual((rvm["mean_lower"], rvm["ci_below_zero"], rvm["ci_above_zero"]), (19, 15, 2))
        self.assertEqual((rvm["holm_lower"], rvm["holm_higher"]), (12, 2))
        self.assertAlmostEqual(rvm["median_rel_pct"], -6.28, places=2)

        rvl = het_sum["rational_vs_leading"]
        self.assertEqual((rvl["mean_lower"], rvl["ci_below_zero"], rvl["ci_above_zero"]), (19, 7, 2))
        self.assertEqual((rvl["holm_lower"], rvl["holm_higher"]), (7, 1))
        self.assertAlmostEqual(rvl["median_rel_pct"], -0.05, places=2)
        self.assertAlmostEqual(rvl["median_abs_rel_pct"], 1.63, places=2)
        self.assertEqual((rvl["abs_rel_gt_5pct"], rvl["abs_rel_gt_10pct"]), (11, 6))
        self.assertEqual((rvl["raw_to_expand_reversals"], rvl["unflagged_reversals"]), (9, 4))

        self.assertEqual(
            rvl["reversal_cases"].split(";"),
            [
                "wine_m10_b30",
                "wine_m11_b30",
                "wine_m11_b20",
                "ridge_e6",
                "ridge_e11",
                "digits_m8_sd64",
                "digits_m8_sd128",
                "grid_s256_w25",
                "grid_s512_w25",
            ],
        )
        self.assertEqual(
            rvl["unflagged_reversal_cases"].split(";"),
            ["digits_m8_sd64", "digits_m8_sd128", "grid_s256_w25", "grid_s512_w25"],
        )


if __name__ == "__main__":
    unittest.main()
