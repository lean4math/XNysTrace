"""Tests for projector/non-projector studies, algebraic identities, integrity audits, and resume protocol."""

from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import design, followup, nonprojectors, paired, projectors, statistics, weak_tail
from experiments.operators.common import CONFIG_DIR, DATA_DIR
from experiments.sampling import diag, projector_batches, read_csv, spectral_batch, tr, write_csv
from paper import build as paper_build, tables as paper_tables
from verification import bounds, certificates, records as ver_records, reproduce


class ProjectorAndIdentityTests(unittest.TestCase):
    def test_exact_and_recurrent_beta_mixture_series(self):
        n, m, rank = 256, 16, 64
        exact, omitted = projectors.exact_variance(n, m, rank, 24)
        estimate, tail = projectors.variance(n, m, rank)
        self.assertLess(omitted, 1e-20)
        self.assertLess(tail, 1e-15)
        self.assertAlmostEqual(estimate, exact, places=12)

    def test_projector_reductions_and_paper_algebraic_identities(self):
        n, m, rank = 60, 6, 14
        d = n - m + 1
        D = d + 1
        G, Y = next(projector_batches(n, m, rank, 16, 16, [42]))

        _, V0, U, lead, rational = projectors.spectral_reports(G, Y, n)
        fixed = projectors.fixed_reports(n, m, G)
        np.testing.assert_allclose(fixed[:, :4].T, (V0, U, lead, rational), rtol=2e-12)
        growth = projectors.growth_reports(n, m, G, Y)
        np.testing.assert_allclose(growth[:, :2].T, (rational, lead), rtol=2e-12)
        prop = projectors.proportional_reports(n, G, Y)
        np.testing.assert_allclose(prop[:, 1:4].T, (rational, lead, U), rtol=2e-12)

        # Eq. (2.6) unclipped proxy difference.
        K, C, J = tr(G) @ G, tr(G) @ Y, tr(Y) @ Y
        H = np.linalg.inv(C)
        z = diag(np.linalg.inv(K)) / diag(H)
        q = diag(tr(H) @ J @ H) / diag(H)
        B2 = (z * z).mean(axis=1)
        M = (z * (q - z)).mean(axis=1)
        r = 1.0 + M / B2
        k_hat = np.clip((D * B2 - M) / (B2 + M), 2.0, D)
        ell = (D + k_hat + 1.0) / (D * (k_hat + 2.0))
        unclipped = r <= (D + 1.0) / 3.0
        self.assertTrue(np.any(unclipped))
        np.testing.assert_allclose(
            (1.0 + r[unclipped]) / D - ell[unclipped],
            (r[unclipped] * (r[unclipped] + 2.0)) / (D * (D + 1.0 + r[unclipped])),
            atol=1e-14,
            rtol=2e-10,
        )

        # Eq. (3.6) linear-rational split and (Leading - Rational) gap on unclipped draws.
        y_bar, m2, clipped = growth[:, 2], growth[:, 3], growth[:, 4].astype(bool)
        ok = ~clipped
        s = d * y_bar / m2
        b = 1.0 / m + (1.0 - 1.0 / m) / D
        c = (1.0 - 1.0 / m) * (1.0 - 1.0 / D)
        L_split = 2.0 * (
            (b - c / (d + 2.0)) * y_bar
            - b * m2 / d
            + c * (1.0 + 1.0 / (d + 2.0)) * (y_bar**2) / (y_bar + (1.0 + 2.0 / d) * m2)
        )
        np.testing.assert_allclose(L_split[ok], growth[ok, 0], atol=1e-11, rtol=1e-11)
        M_half = y_bar - m2 / d
        np.testing.assert_allclose(
            (growth[:, 1] - growth[:, 0])[ok],
            (2.0 * M_half * (1.0 - 1.0 / m) * s * (s + 2.0) / (D * (D + 1.0 + s)))[ok],
            atol=1e-11,
            rtol=1e-11,
        )

        # Eq. (3.7) numerator cancellation identity for Theorem 2.
        r_res = rank - m + 1
        a_dev = y_bar - r_res
        v_pop = 2.0 * r_res * (d - r_res) / (d + 2.0)
        H_dev = m2 - r_res * r_res - 2.0 * r_res * a_dev
        np.testing.assert_allclose(
            (r_res + 3.0) * y_bar * y_bar - r_res * (y_bar + (1.0 + 2.0 / d) * m2),
            (5.0 - 4.0 * r_res / d) * r_res * a_dev
            + (r_res + 3.0) * a_dev * a_dev
            - r_res * (1.0 + 2.0 / d) * (H_dev - v_pop),
            atol=1e-8,
            rtol=1e-9,
        )

    def test_spectral_ordering_and_diameter_bound(self):
        rng = np.random.default_rng(814)
        n, m, r, a, c = 256, 8, 16, 2.5, 0.5
        G, Y = spectral_batch([(r, a), (n - r, c)], m=m, size=32, rng=rng)
        _, _, U, lead, L = projectors.spectral_reports(G, Y, n)
        self.assertTrue(np.all((U <= L + 1e-11) & (L <= lead + 1e-11)))
        self.assertLessEqual(float(np.max(lead - U)), 2.0 * (a - c) ** 2 + 1e-10)

    def test_spectral_blocks_and_weak_tail_simulation(self):
        rng = np.random.default_rng(814)
        G, Y = spectral_batch([(1, 5), (10, 2), (36, 0)], m=4, size=6, rng=rng)
        self.assertEqual(G.shape, (6, 9, 4))
        np.testing.assert_array_equal(Y[:, :1], 5 * G[:, :1])
        np.testing.assert_array_equal(Y[:, 1:5], 2 * G[:, 1:5])
        np.testing.assert_array_equal(Y[:, 5:], 0)

        cfg = {
            "seed": 12,
            "m": 16,
            "n": 4096,
            "batch": 64,
            "batches": 2,
            "normal_quantile": 1.959963984540054,
        }
        _, out = weak_tail.simulate(cfg)
        event, upper, lower, covered = out[:, :4].T
        self.assertTrue(event.any())
        self.assertTrue(upper[event].all())
        np.testing.assert_array_equal(~(upper | lower), covered)

    def test_exact_rational_probability_lower_bounds(self):
        finite, asymptotic = bounds.projector_bounds()
        self.assertGreater(finite, Fraction("0.06308274"))
        self.assertGreater(asymptotic, Fraction("0.067696"))
        for threshold, target in [
            (bounds.T_BASE, "0.0544602843"),
            (bounds.T_BAND, "0.0504110117"),
        ]:
            bins = bounds.weak_tail_bins(threshold)
            self.assertEqual(len(bins), 8)
            self.assertEqual(sum(bins), Fraction(target))


class TwoStreamTests(unittest.TestCase):
    def test_qr_gram_and_direct_columnwise_refit(self):
        rng = np.random.default_rng(814)
        n, m = 32, 4
        G = rng.standard_normal((3, n, m))
        eigenvalues = np.linspace(0.5, 1.5, n)
        direct = np.array(
            [nonprojectors.refit_full_columnwise(g, np.diag(np.sqrt(eigenvalues)), 0.0) for g in G]
        ).T
        for method in (
            nonprojectors.eval_compressed_tall,
            nonprojectors.eval_well_conditioned_grams,
        ):
            np.testing.assert_allclose(method(G, eigenvalues, n), direct, rtol=1e-11, atol=1e-13)

    def test_worker_count_seed_invariance_and_stream_separation(self):
        case = {"kind": "pde_exact", "side": 6, "n": 36, "m": 4}
        _, draw = nonprojectors.prepare_operator(case)
        args = (5, 10, 4, 36, draw, nonprojectors.eval_well_conditioned_grams)
        one_worker = nonprojectors.run_stream(11, *args, workers=1)
        two_workers = nonprojectors.run_stream(11, *args, workers=2)
        other_stream = nonprojectors.run_stream(12, *args, workers=2)
        np.testing.assert_array_equal(one_worker, two_workers)
        self.assertFalse(np.array_equal(one_worker[0], other_stream[0]))

        first = np.arange(64, dtype=float)
        estimates = np.full((5, 64), 2.0)
        row = nonprojectors.summarize({"id": "fixture", "label": "test", "n": 32, "m": 4}, 2.0, first, estimates)
        self.assertAlmostEqual(float(row["V_ref"]), first.var(ddof=1))
        self.assertEqual(row["raw_rational_hits"], len(first))
        self.assertEqual(float(row["risk_diff_L_minus_U"]), 0.0)


class PairedIntegrityAndResumeTests(unittest.TestCase):
    EXPECTED_SMOKE_CSVS = {
        "metrics.csv",
        "paired.csv",
        "primary.csv",
        "comparisons.csv",
        "interactions.csv",
        "timing.csv",
        "budgets.csv",
        "tolerance_pairs.csv",
        "shift_budget.csv",
        "scale_timing.csv",
    }

    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.fixture_root = Path(cls._tmp.name)
        with redirect_stdout(io.StringIO()):
            cls.oneshot = paired.prepare_study("SMOKE", np, cls.fixture_root / "oneshot")
            paired.execute_blocks(cls.oneshot, max_blocks=0)
            cls.st_one, cls.sum_one, cls.zip_one = paired.summarize_and_export(
                cls.oneshot, export_zip=True
            )
            cls.part = paired.prepare_study("SMOKE", np, cls.fixture_root / "partial")
            paired.execute_blocks(cls.part, max_blocks=1)
            cls.st_part, _, cls.zip_part = paired.summarize_and_export(cls.part, export_zip=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_shared_probe_streams_and_full_design_counts(self):
        smoke = design.study_plan("SMOKE")
        by_name = {c["name"]: c for c in smoke["cases"]}
        batch = design.generate_probes(by_name["ridge_e4"], smoke["seed"], [0, 1, 2])
        for idx in (2, 0, 1):
            single = design.generate_probes(by_name["ridge_e11"], smoke["seed"], [idx])[0]
            np.testing.assert_array_equal(batch[idx], single)

        full = design.study_plan("FULL")
        self.assertEqual(len(full["cases"]), 26)
        self.assertEqual(sum(c["paths"] for c in full["cases"]), 47872)
        self.assertEqual(sum(1 for c in full["cases"] for _ in design.block_slices(c)), 528)

    @unittest.skipUnless(hasattr(math, "fma"), "fdlibm normal-tail replay requires math.fma")
    def test_linux_fdlibm_normal_tail_probe_replay(self):
        case = design.study_plan("FULL")["cases"][0]
        digest = b"e22f3be7bb6f6e1eb624566fdcfd11a0adccd98a5a0e07b775c777151f7a7ef9"
        certificates.check_probe_digest(case, 2026122093, 23, digest, mode="fdlibm")
        with self.assertRaisesRegex(ArithmeticError, "fdlibm probe"):
            followup._verify_stream_probes(case, 2026122093, [b"0" * 64], "fdlibm")

    def test_oneshot_vs_resumed_sample_identity_and_partial_contracts(self):
        self.assertTrue(self.st_one["complete"])
        self.assertEqual(self.st_one["completed"], 42)
        self.assertEqual(len(self.sum_one.paired), 679)
        self.assertEqual(sum(1 for r in self.sum_one.paired if r["comparison"] == "witness"), 105)
        actual_csvs = {p.name for p in self.oneshot["study_dir"].glob("*.csv")}
        self.assertEqual(actual_csvs, self.EXPECTED_SMOKE_CSVS)

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            reproduce.verify_study_directory(self.oneshot["study_dir"], deep=True)
            reproduce.verify_study_directory(self.zip_one, deep=True)
            self.assertFalse(self.st_part["complete"])
            self.assertEqual(self.st_part["completed"], 3)
            self.assertIn("PARTIAL-3", self.zip_part.name)
            reproduce.verify_study_directory(self.part["study_dir"], deep=True)

            with self.assertRaises(ValueError):
                paper_build.load_paired_study(self.part["study_dir"])

            fake_complete = shutil.copytree(
                self.part["study_dir"], root / "fake_complete" / self.part["study_id"]
            )
            bad_status = json.loads((fake_complete / "status.json").read_bytes())
            bad_status["complete"] = True
            (fake_complete / "status.json").write_text(json.dumps(bad_status), encoding="utf-8")
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(fake_complete, deep=True)

            seg_dir = shutil.copytree(self.part["study_dir"], root / "segmented" / self.part["study_id"])
            with patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "4"}):
                with self.assertRaises(RuntimeError):
                    paired.prepare_study("SMOKE", np, root / "segmented")

            diff_plat = shutil.copytree(seg_dir, root / "diff_plat" / self.part["study_id"])
            env_plat = json.loads((diff_plat / "environment.json").read_bytes())
            env_plat["initial"]["numpy"] = "0.0.0-synthetic"
            (diff_plat / "environment.json").write_text(json.dumps(env_plat), encoding="utf-8")
            with self.assertRaises((RuntimeError, ValueError)):
                paired.prepare_study("SMOKE", np, root / "diff_plat")

            no_env = shutil.copytree(seg_dir, root / "no_env" / self.part["study_id"])
            (no_env / "environment.json").unlink()
            with self.assertRaises(FileNotFoundError):
                paired.prepare_study("SMOKE", np, root / "no_env")
            self.assertEqual(len(list((no_env / "blocks").rglob("*.npz"))), 1)

            bad_tmp = shutil.copytree(seg_dir, root / "bad_tmp" / self.part["study_id"])
            first_blk_dir = next((bad_tmp / "blocks").rglob("*.npz")).parent
            (first_blk_dir / ".999999.npz.12ab34cd56.tmp").write_bytes(b"unplanned")
            with self.assertRaises(ValueError):
                paired.prepare_study("SMOKE", np, root / "bad_tmp")

            conflict_study = shutil.copytree(seg_dir, root / "csv_conflict" / self.part["study_id"])
            conflict_csv = conflict_study / "scale_timing.csv"
            conflict_csv.write_bytes(b"example,data\n1,2\n")
            with self.assertRaises(FileExistsError):
                paired.prepare_study("SMOKE", np, root / "csv_conflict")
            self.assertEqual(conflict_csv.read_bytes(), b"example,data\n1,2\n")

            bad_manifest = shutil.copytree(seg_dir, root / "bad_manifest" / self.part["study_id"])
            notes_bad = bad_manifest / "notes.csv"
            notes_bad.write_bytes(b"personal,note\n3,4\n")
            st_bad = json.loads((bad_manifest / "status.json").read_bytes())
            st_bad["tables"].append("notes")
            (bad_manifest / "status.json").write_text(json.dumps(st_bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                paired.prepare_study("SMOKE", np, root / "bad_manifest")
            self.assertEqual(notes_bad.read_bytes(), b"personal,note\n3,4\n")

            user_csv = seg_dir / "notes.csv"
            user_csv.write_bytes(b"personal,note\n1,keep\n")
            planned_tmp = next((seg_dir / "blocks").rglob("*.npz")).parent / ".000003.npz.12ab34cd56.tmp"
            planned_tmp.write_bytes(b"interrupted")

            resumed = paired.prepare_study("SMOKE", np, root / "segmented")
            paired.execute_blocks(resumed, max_blocks=0)
            st_res, _, _ = paired.summarize_and_export(resumed, export_zip=True)
            self.assertTrue(st_res["complete"])
            self.assertEqual(len(st_res["sessions"]), 2)
            self.assertTrue(user_csv.is_file())
            self.assertEqual(user_csv.read_bytes(), b"personal,note\n1,keep\n")
            self.assertFalse(planned_tmp.exists())
            reproduce.verify_study_directory(resumed["study_dir"], deep=True)

            # Restarting an already-completed study reuses all 14 blocks without altering their bytes.
            snap_before = {
                p.relative_to(seg_dir): hashlib.sha256(p.read_bytes()).digest()
                for p in (seg_dir / "blocks").rglob("*.npz")
            }
            restarted = paired.prepare_study("SMOKE", np, root / "segmented")
            paired.execute_blocks(restarted, max_blocks=0)
            st_agn, _, _ = paired.summarize_and_export(restarted, export_zip=False)
            self.assertTrue(st_agn["complete"])
            snap_after = {
                p.relative_to(seg_dir): hashlib.sha256(p.read_bytes()).digest()
                for p in (seg_dir / "blocks").rglob("*.npz")
            }
            self.assertEqual(snap_before, snap_after)

            s0, s1 = st_res["sessions"]
            inv_res, _, _ = ver_records.inspect_study_directory(resumed["study_dir"], require_complete=True)
            grouped = statistics.summarize_study(
                inv_res.plan["cases"],
                inv_res.case_blocks,
                inv_res.case_records,
                session_groups={s0: "group_a", s1: "group_b"},
            )
            self.assertEqual(len(grouped.timing), len(inv_res.plan["cases"]) + 1)
            self.assertEqual(len({tuple(r.keys()) for r in grouped.timing}), 1)

            non_timing_ignore = {
                "action_s", "verify_s", "gram_s", "estimate_s", "cert_single_s",
                "cert_s", "repair_s", "wall_s", "input_s", "export_s",
                "compute_io_s", "sweep_s", "session",
            }
            for c in self.oneshot["cfg"]["cases"]:
                for rel_path, _ in design.block_slices(c):
                    with (
                        np.load(self.oneshot["study_dir"] / rel_path, allow_pickle=False) as b1,
                        np.load(resumed["study_dir"] / rel_path, allow_pickle=False) as b2,
                    ):
                        self.assertEqual(set(b1.files), set(b2.files))
                        for key in b1.files:
                            if key not in non_timing_ignore:
                                np.testing.assert_array_equal(b1[key], b2[key], err_msg=f"{rel_path}:{key}")

    def test_export_requires_all_counted_blocks(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = shutil.copytree(self.part["study_dir"], Path(tmp) / self.part["study_id"])
            study = paired.prepare_study("SMOKE", np, folder.parent)
            paired.execute_blocks(study)
            next((folder / "blocks").rglob("*.npz")).unlink()
            with self.assertRaisesRegex(RuntimeError, "Checkpoint"):
                paired.summarize_and_export(study, export_zip=True)
            self.assertFalse(json.loads((folder / "status.json").read_bytes())["complete"])
            self.assertFalse(list(folder.glob("*-COMPLETE.zip")))

    def test_csv_export_interruption_recovery_across_cutpoints(self):
        partial_tables = set(self.st_part["tables"])
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            # Test interruption after 1st new CSV, after 2nd new CSV, and after all 3 new CSVs before status.json.
            for cut_new_count in (1, 2, 3):
                with self.subTest(cut_new_count=cut_new_count):
                    folder = shutil.copytree(
                        self.part["study_dir"], root / f"cut_{cut_new_count}" / self.part["study_id"]
                    )
                    for zf in folder.glob("*.zip"):
                        zf.unlink()
                    study = paired.prepare_study("SMOKE", np, folder.parent)
                    paired.execute_blocks(study, max_blocks=0)
                    blk_hashes = {
                        p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
                        for p in (folder / "blocks").rglob("*.npz")
                    }
                    self.assertEqual(len(blk_hashes), 14)

                    if cut_new_count < 3:
                        orig_csv = paired.write_csv
                        seen_new = []

                        def cut_csv(path, rows):
                            orig_csv(path, rows)
                            if Path(path).stem not in partial_tables:
                                seen_new.append(Path(path).name)
                                if len(seen_new) == cut_new_count:
                                    raise KeyboardInterrupt

                        with patch.object(paired, "write_csv", cut_csv):
                            with self.assertRaises(KeyboardInterrupt):
                                paired.summarize_and_export(study)
                    else:
                        orig_atomic = paired.atomic_write_bytes

                        def cut_status(path, payload):
                            if Path(path).name == "status.json":
                                raise KeyboardInterrupt
                            return orig_atomic(path, payload)

                        with patch.object(paired, "atomic_write_bytes", cut_status):
                            with self.assertRaises(KeyboardInterrupt):
                                paired.summarize_and_export(study)

                    new_on_disk = [p.name for p in folder.glob("*.csv") if p.stem not in partial_tables]
                    self.assertEqual(len(new_on_disk), cut_new_count)
                    with self.assertRaises(ValueError):
                        reproduce.verify_study_directory(folder, deep=False)

                    if cut_new_count == 1:
                        manual = folder / "scale_timing.csv"
                        self.assertFalse(manual.exists())
                        manual.write_bytes(b"manual,entry\n1,2\n")
                        with self.assertRaises(FileExistsError):
                            paired.prepare_study("SMOKE", np, folder.parent)
                        self.assertEqual(manual.read_bytes(), b"manual,entry\n1,2\n")
                        manual.rename(root / manual.name)

                    recovered = paired.prepare_study("SMOKE", np, folder.parent)
                    paired.execute_blocks(recovered, max_blocks=0)
                    st_rec, _, _ = paired.summarize_and_export(recovered, export_zip=False)
                    self.assertTrue(st_rec["complete"])
                    self.assertEqual(st_rec["completed"], 42)
                    self.assertFalse((folder / ".exporting.json").exists())
                    after_hashes = {
                        p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
                        for p in (folder / "blocks").rglob("*.npz")
                    }
                    self.assertEqual(blk_hashes, after_hashes)
                    reproduce.verify_study_directory(folder, deep=True)

    def test_tampered_study_defects_are_rejected(self):
        src = self.oneshot["study_dir"]
        first_case = self.oneshot["cfg"]["cases"][0]
        first_rel, _ = next(design.block_slices(first_case))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)

            empty = root / "empty" / src.name
            empty.mkdir(parents=True)
            for meta in ("plan.json", "status.json", "environment.json"):
                shutil.copy2(src / meta, empty / meta)
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(empty, deep=True)

            no_k = shutil.copytree(src, root / "missing_K" / src.name)
            p_blk = no_k / first_rel
            with np.load(p_blk, allow_pickle=False) as z:
                blk = dict(z)
            del blk["K"]
            np.savez_compressed(p_blk, **blk)
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(no_k, deep=True)

            foreign = shutil.copytree(src, root / "foreign" / src.name)
            p_for = foreign / first_rel
            with np.load(p_for, allow_pickle=False) as z:
                blk = dict(z)
            blk["study"] = np.full_like(blk["study"], "FOREIGN")
            np.savez_compressed(p_for, **blk)
            for fn in (
                lambda: reproduce.verify_study_directory(foreign, deep=True),
                lambda: paired.prepare_study("SMOKE", np, root / "foreign"),
                lambda: paper_build.load_paired_study(foreign),
                lambda: ver_records.load_case(first_case["name"], foreign),
            ):
                with self.assertRaises(ValueError):
                    fn()

            for tag_key, bad_val in (("compute_version", "0000000000000000"), ("session", "FOREIGN_SESS")):
                bad_tag = shutil.copytree(src, root / f"bad_{tag_key}" / src.name)
                p_tag = bad_tag / first_rel
                with np.load(p_tag, allow_pickle=False) as z:
                    blk = dict(z)
                blk[tag_key] = np.full_like(blk[tag_key], bad_val)
                np.savez_compressed(p_tag, **blk)
                for fn in (
                    lambda d=bad_tag: reproduce.verify_study_directory(d, deep=True),
                    lambda d=bad_tag: paired.prepare_study("SMOKE", np, d.parent),
                    lambda d=bad_tag: paper_build.load_paired_study(d),
                    lambda d=bad_tag: ver_records.load_case(first_case["name"], d),
                ):
                    with self.assertRaises(ValueError):
                        fn()

            miss_blk = shutil.copytree(src, root / "missing_block" / src.name)
            (miss_blk / first_rel).unlink()
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(miss_blk, deep=True)

            bad_ids = shutil.copytree(src, root / "bad_ids" / src.name)
            p_ids = bad_ids / first_rel
            with np.load(p_ids, allow_pickle=False) as z:
                blk = dict(z)
            blk["id"] = np.zeros_like(blk["id"])
            np.savez_compressed(p_ids, **blk)
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(bad_ids, deep=True)

            no_csv = shutil.copytree(src, root / "missing_csv" / src.name)
            (no_csv / "metrics.csv").unlink()
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(no_csv, deep=True)

            bad_sweep = shutil.copytree(src, root / "bad_sweep" / src.name)
            rows_sw = read_csv(bad_sweep / "shift_budget.csv")
            rows_sw[0]["score"] = str(float(rows_sw[0]["score"]) + 0.125)
            write_csv(bad_sweep / "shift_budget.csv", rows_sw)
            with self.assertRaises(ValueError):
                reproduce.verify_study_directory(bad_sweep, deep=True)

            scale_case = next(c for c in self.oneshot["cfg"]["cases"] if c["scale_paths"] > 0)
            scale_rel, _ = next(design.block_slices(scale_case))
            bad_batch = shutil.copytree(src, root / "bad_batch" / src.name)
            p_bat = bad_batch / scale_rel
            with np.load(p_bat, allow_pickle=False) as z:
                blk = dict(z)
            blk["batch_used"] = np.full_like(blk["batch_used"], 3)
            np.savez_compressed(p_bat, **blk)
            with self.assertRaises(ArithmeticError):
                reproduce.verify_study_directory(bad_batch, deep=True)

            ord_case = next(c for c in self.oneshot["cfg"]["cases"] if c["scale_paths"] == 0)
            ord_rel, _ = next(design.block_slices(ord_case))
            bad_ord_batch = shutil.copytree(src, root / "bad_ord_batch" / src.name)
            p_ord = bad_ord_batch / ord_rel
            with np.load(p_ord, allow_pickle=False) as z:
                blk = dict(z)
            blk["batch_used"] = np.full_like(blk["batch_used"], 100)
            np.savez_compressed(p_ord, **blk)
            with self.assertRaises(ArithmeticError):
                reproduce.verify_study_directory(bad_ord_batch, deep=True)
            with self.assertRaises(ArithmeticError):
                paper_build.load_paired_study(bad_ord_batch)

            # Moment-to-variance recomputation (including zero-atol B2, M) runs in verification audits.
            bad_mom = shutil.copytree(src, root / "bad_mom" / src.name)
            p_mom = bad_mom / ord_rel
            with np.load(p_mom, allow_pickle=False) as z:
                blk = dict(z)
            for field in ("z", "delta", "M"):
                blk[field] = np.zeros_like(blk[field])
            np.savez_compressed(p_mom, **blk)
            with self.assertRaises(ArithmeticError):
                reproduce.verify_study_directory(bad_mom, deep=True)

            with np.load(src / ord_rel, allow_pickle=False) as z:
                tiny_blk = dict(z)
            scale = 1e-8
            tiny_blk["z"] = tiny_blk["z"] * scale
            tiny_blk["q"] = tiny_blk["q"] * scale
            tiny_blk["delta"] = tiny_blk["delta"] * scale
            d_ord = int(ord_case["n"]) - int(ord_case["m"]) + 1
            from xnystrace.estimators import variance_estimates
            v_tiny = variance_estimates(tiny_blk["z"], tiny_blk["delta"], d_ord)
            ti_tiny = d_ord * tiny_blk["z"] - tiny_blk["q"]
            tiny_blk["trace"] = tiny_blk["base"] - int(ord_case["n"]) * tiny_blk["nu"] + ti_tiny.mean(axis=-1)
            tiny_blk["native"] = ti_tiny.var(axis=1, ddof=1) / int(ord_case["m"])
            for k_v in ("B2", "M", "k_hat", "marginal", "leading", "rational"):
                tiny_blk[k_v] = getattr(v_tiny, k_v).copy()
            self.assertLess(float(tiny_blk["B2"][0]), 1e-15)
            certificates.verify_moments_and_witness_selection(ord_case, tiny_blk)
            tiny_blk["B2"][0] *= 50.0
            with self.assertRaises(ArithmeticError):
                certificates.verify_moments_and_witness_selection(ord_case, tiny_blk)

    def test_risk_table_completeness_and_sample_count_validation(self):
        proj_cfg = json.loads((CONFIG_DIR / "projectors.json").read_bytes())
        proj_rows = []
        for n, m, rank in proj_cfg["proportional"]["cells"]:
            if (n, m) == (4096, 16):
                proj_rows.append(
                    dict(
                        design="priority", n=n, m=m, rank=rank, r=rank - m + 1,
                        paths=proj_cfg["proportional"]["paths"], V=1.0,
                        native_risk=0.2, marginal_risk=0.1, leading_risk=0.05, rational_risk=0.04,
                    )
                )
        for m, r, d, paths in proj_cfg["fixed"]["cells"]:
            n = m + d - 1
            if n == 2 * m:
                proj_rows.append(
                    dict(
                        design="fixed", n=n, m=m, rank=m + r - 1, r=r, paths=paths, V=1.0,
                        native_risk=0.2, marginal_risk=0.1, leading_risk=0.05, rational_risk=0.04,
                    )
                )
        for r, paths in proj_cfg["growth"]["cells"]:
            m = r * r
            proj_rows.append(
                dict(
                    design="growth", n=4 * m, m=m, rank=m + r - 1, r=r, paths=paths, V=1.0,
                    native_risk=0.2, marginal_risk=0.1, leading_risk=0.05, rational_risk=0.04,
                )
            )

        nonproj_cfg = json.loads((CONFIG_DIR / "nonprojector_risk.json").read_bytes())
        nonproj_rows = [
            dict(
                case=c["id"], label=c["label"], n=c["n"], m=c["m"], paths_per_stream=c["paths"],
                V_ref=1.0, V_ref_se=0.01, L_mean_over_V=1.0, L_median_over_V=1.0,
                native_risk=0.2, marginal_risk=0.1, leading_risk=0.05, rational_risk=0.04,
                raw_rational_cov_pct=95.0,
            )
            for c in nonproj_cfg["cases"]
        ]

        paper_tables.validate_risk_tables(proj_rows, nonproj_rows)
        with self.assertRaises(ValueError):
            paper_tables.validate_risk_tables(proj_rows[:-2], nonproj_rows)
        with self.assertRaises(ValueError):
            paper_tables.validate_risk_tables(proj_rows, nonproj_rows[:-2])
        with self.assertRaises(ValueError):
            paper_tables.validate_risk_tables(proj_rows + [proj_rows[0]], nonproj_rows)
        small_np = [dict(r, paths_per_stream=32) for r in nonproj_rows]
        with self.assertRaises(ValueError):
            paper_tables.validate_risk_tables(proj_rows, small_np)
        for bad_cov in ("nan", "-0.1", "100.1"):
            bad_np = [dict(nonproj_rows[0], raw_rational_cov_pct=bad_cov), *nonproj_rows[1:]]
            with self.assertRaises(ValueError):
                paper_tables.validate_risk_tables(proj_rows, bad_np)
        bad_proj = [dict(proj_rows[0], rational_risk="nan"), *proj_rows[1:]]
        with self.assertRaises(ValueError):
            paper_tables.validate_risk_tables(bad_proj, nonproj_rows)

    def test_followup_detects_synchronously_corrupted_shared_stream_probe_digest(self):
        # Construct a tiny 4-sketch compact followup fixture across all 7 reference cases
        # and corrupt stream 211 identically in both ridge_e6 and ridge_e11.
        with TemporaryDirectory() as tmp:
            fdir = Path(tmp)
            plan = followup.build_plan()
            n_small = followup.N_PATHS
            # Only test on a temporary patched N_PATHS=4 so all 7 cases run in milliseconds.
            for c in plan["cases"]:
                c["paths"] = 4
            with patch.object(followup, "N_PATHS", 4):
                clean_plan = followup.build_plan()
                (fdir / "plan.json").write_text(json.dumps(clean_plan), encoding="utf-8")
                bad_hash = b"0" * 64
                for c in clean_plan["cases"]:
                    probes = design.generate_probes(c, followup.SEED, [0, 1, 2, 3])
                    digests = np.array([design.array_sha256(g) for g in probes], dtype="S64")
                    if c["stream"] == 211:
                        digests[0] = bad_hash  # Identical corruption across shared Ridge stream!
                    ends = np.zeros((4, 2, 5, 4, 2), dtype=np.float64)
                    ends[..., 0] = c["ref"][0] - 1.0
                    ends[..., 1] = c["ref"][1] + 1.0
                    np.savez_compressed(
                        fdir / f"{c['name']}.npz",
                        id=np.arange(4, dtype=np.int64),
                        bound=np.zeros((4, 2), dtype=np.float64),
                        g_sha256=digests,
                        endpoints=ends,
                    )
                with self.assertRaises(ArithmeticError):
                    followup.compare_directory(fdir, check=False, probes="native")

    def test_full_followup_rejects_inconsistent_moments_and_bounds(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            fdir = Path(tmp)
            with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as z:
                features = z["features"]
            with patch.object(followup, "N_PATHS", 2):
                clean_plan = followup.build_plan()
                (fdir / "plan.json").write_text(json.dumps(clean_plan), encoding="utf-8")
                for c in clean_plan["cases"]:
                    c_run = dict(c, batch=2)
                    fn = design.operator_module(c_run).make(c_run, features, np)
                    chunk = paired.compute_batch(c_run, followup.SEED, np.arange(2), fn, np)
                    chunk["case"] = np.full(2, c_run["name"], dtype="U32")
                    chunk["study"] = np.full(2, "FOLLOWUP", dtype="U32")
                    merged = {k: v for k, v in chunk.items() if not k.endswith("_s")}
                    np.savez_compressed(fdir / f"{c_run['name']}.npz", **merged)
                followup.compare_directory(fdir, check=False, probes="native")
                followup.compare_directory(fdir, check=True, probes="stored")

                wine_file = fdir / "wine_m10_b30.npz"
                with np.load(wine_file, allow_pickle=False) as z:
                    arrays = dict(z)
                np.savez_compressed(wine_file, **dict(arrays, B2=arrays["B2"] * 50))
                with self.assertRaisesRegex(ArithmeticError, "B2"):
                    followup.compare_directory(fdir, check=True, probes="stored")

                self.assertTrue(np.all(arrays["bound"][0] > 0))
                arrays["bound"][0] = 0.0
                np.savez_compressed(wine_file, **arrays)
                with self.assertRaises(ArithmeticError):
                    followup.compare_directory(fdir, check=True, probes="stored")


if __name__ == "__main__":
    unittest.main()
