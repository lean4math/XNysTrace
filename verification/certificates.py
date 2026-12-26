"""Independent Gram witness audit, exact integer Winkler score check, and historical Linux probe replay."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import t as student

from experiments import design
from experiments.design import (
    BUDGET_MULTIPLIERS,
    METHODS,
    MODELS,
    POLICIES,
    SWEEP_OFFSETS,
)
from experiments.operators.common import results_dir
from xnystrace import certificates as cert
from xnystrace.intervals import repair_batch
from experiments.records import normalize_arrays
from experiments.replay import check_probe_digest, replay_fdlibm_probe, verify_moments


def verify_moments_and_witness_selection(
    case,
    block,
    *,
    ref=None,
    require_moments=True,
    require_candidates=True,
):
    """Verify candidate-to-bound selection, sweep monotonicity, and moment-to-variance consistency."""
    b = len(block["id"])
    ref_hi = float(ref[1] if ref is not None else case["ref"][1])
    w_cnt = len(cert.OFFSETS)

    if "failed" not in block or np.any(block["failed"]):
        raise ValueError(f"{case['name']}: block missing failed array or contains failed draw")

    if require_candidates or "candidate_bounds" in block:
        for req in ("candidate_bounds", "selected_witness", "bound"):
            if req not in block:
                raise ValueError(f"{case['name']}: missing {req!r} for witness selection check")
        cands = block["candidate_bounds"]
        sel = block["selected_witness"]
        bnd = block["bound"]
        if (
            cands.shape != (b, w_cnt)
            or sel.shape != (b,)
            or bnd.shape != (b, len(POLICIES))
            or np.any(bnd < 0)
            or np.any(cands < 0)
            or np.any(cands > ref_hi)
            or not np.array_equal(bnd[:, 0], cands[:, 0])
            or not np.array_equal(bnd[:, 1], cands.max(axis=1))
            or not np.array_equal(sel, cands.argmax(axis=1))
        ):
            raise ArithmeticError(f"{case['name']}: selected bound or witness index does not match candidates")
        if "sweep_bound" in block:
            B_sw = block["sweep_bound"]
            if (
                np.any((B_sw < 0) | (B_sw > ref_hi))
                or np.any(np.diff(B_sw, axis=2) > 0)
                or not np.array_equal(B_sw[:, :w_cnt, 0], cands)
                or not np.array_equal(block["sweep_shift"][:, :w_cnt], block["witness_shift"])
            ):
                raise ArithmeticError(f"{case['name']}: sensitivity sweep invariant failed")

    if require_moments or "z" in block:
        verify_moments(case, block)


def verify_sampled_witnesses(root=None):
    """Recompute all 78 Gram certificates (sketch ID 0 across 26 configurations) in XNysTrace-Results."""
    base = (Path(root) if root is not None else results_dir()) / "cert_xl_full"
    frozen = base / "frozen"
    sample_dir = base / "witnesses"
    plan = json.loads((frozen / "plan.json").read_bytes())
    status = json.loads((frozen / "status.json").read_bytes())
    audit_meta = json.loads((base / "audit.json").read_bytes())
    replay_meta = json.loads((base / "full_replay.json").read_bytes())

    expected = {c["name"]: c["paths"] for c in plan["cases"]}
    if not (
        audit_meta["study"] == replay_meta["study"] == status["study"]
        and replay_meta["full_deep_replay"]
        and replay_meta["counts"] == status["counts"] == expected
        and audit_meta["cases"] == len(expected) == 26
        and audit_meta["paths"] == sum(expected.values()) == 47872
        and audit_meta["blocks"] == replay_meta["blocks"] == 528
    ):
        raise ValueError("inconsistent metadata in cert_xl_full")

    for c in plan["cases"]:
        name = c["name"]
        with np.load(sample_dir / f"{name}.npz", allow_pickle=False) as z:
            a = normalize_arrays(dict(z))
        with np.load(frozen / "blocks" / name / "000000.npz", allow_pickle=False) as z_blk:
            b = normalize_arrays(dict(z_blk))
            if not (a["case"].item() == name and b["id"][0] == a["id"].item() == 0):
                raise ValueError(f"witness ID mismatch for {name}")
            dy, nu = b["dy"][0], b["nu"][0]
            if dy != a["dy"].item() or a["dg"].item() != 0:
                raise ValueError(f"error budget mismatch for {name}")
            bound_pair, selected = b["bound"][0], b["selected_witness"][0]

        K, C, J = a["K"], a["C"], a["J"]
        shifts = nu + np.asarray(cert.OFFSETS) * np.trace(C) / np.trace(K)
        np.testing.assert_array_equal(shifts, a["witness_shift"])
        err = cert.ordinary_dot_bounds(K, J, c["n"])
        np.testing.assert_array_equal([cert.round_fraction(q, 1) for q in err], a["gram_error"])
        bounds = []
        for j in range(len(cert.OFFSETS)):
            details = {}
            res = cert.certify_grams(
                K, C, J, a["H"][j], shifts[j], gram_error=err, dy=dy, dg=a["dg"].item(), details=details
            )
            if cert.round_fraction(details["f_lower"], -1) != a["f_lower"][j]:
                raise ArithmeticError(f"f_lower mismatch on {name}, witness {j}")
            if cert.round_fraction(details["d_upper"], 1) != a["d_upper"][j]:
                raise ArithmeticError(f"d_upper mismatch on {name}, witness {j}")
            bounds.append(cert.round_bound(res))
        np.testing.assert_array_equal(bounds, a["candidate_bounds"])
        if selected != int(np.argmax(bounds)):
            raise ArithmeticError(f"selected witness mismatch on {name}")
        np.testing.assert_array_equal([bounds[0], max(bounds)], bound_pair)

    return len(plan["cases"]) * len(cert.OFFSETS), audit_meta["archive_sha256"]


def exact_winkler_gains(raw_ends, repaired_ends, ref_bounds, B):
    """Evaluate exact dyadic integer signs of S_0.05(I_raw; t) - S_0.05(I_exp; t) over [max(tau_-, B), tau_+]."""
    low, high = ref_bounds
    strict = maybe = worse = 0
    for (l, u), (a, v), bound in zip(raw_ends, repaired_ends, B):
        if not (bound <= high and l <= a <= max(bound, l) and v >= u):
            raise ArithmeticError("endpoint invariant violated in exact Winkler check")
        vals = [float(x).as_integer_ratio() for x in (l, u, a, v, max(low, bound), high)]
        den = max(q for _, q in vals)
        li, ui, ai, vi, t_lo, t_hi = (p * (den // q) for p, q in vals)
        gain_lo = (ai - li) - (vi - ui) + 40 * min(max(0, t_lo - ui), vi - ui)
        gain_hi = (ai - li) - (vi - ui) + 40 * min(max(0, t_hi - ui), vi - ui)
        if gain_lo > gain_hi:
            raise ArithmeticError("Winkler gain non-monotonicity")
        worse += gain_lo < 0
        strict += gain_lo > 0
        maybe += gain_lo == 0 and gain_hi > 0
    return strict, maybe, worse


def independent_score_audit(case_record):
    """Independent score and exact-dyadic gain audit across both witness policies for one case."""
    case, data = case_record.config, case_record.arrays
    n = case["paths"]
    lo, hi = map(float, case["ref"])
    mid = lo + (hi - lo) / 2
    rows = []

    def stats(ends):
        l, u = ends.T
        hit = (l <= lo) & (hi <= u)
        if not np.array_equal(hit, (l <= hi) & (lo <= u)):
            raise ArithmeticError("ambiguous hit within trace enclosure")
        w = (u - l) / mid
        pL = 40 * np.maximum(l - mid, 0) / mid
        pR = 40 * np.maximum(mid - u, 0) / mid
        return hit, w, pL, pR, w + pL + pR

    for policy in POLICIES:
        B = case_record.bound(policy)
        raw = case_record.interval(policy, "rational", "raw")
        new = case_record.interval(policy, "rational", "expand")
        comp = case_record.interval(policy, "student", "expand")
        h0, w0, p0, q0, s0 = stats(raw)
        h1, w1, p1, q1, s1 = stats(new)
        h2, w2, p2, q2, s2 = stats(comp)
        flags = B > raw[:, 1]
        changed = np.any(raw != new, axis=1)
        recovered = h1 & ~h0
        if np.any(flags & (raw[:, 1] >= lo)) or np.any(h0 & ~h1) or not np.array_equal(p0, p1):
            raise ArithmeticError(f"false flag or lost hit in {case['name']}")
        strict, maybe, worse = exact_winkler_gains(raw, new, (lo, hi), B)
        if worse > 0:
            raise ArithmeticError(f"exact Winkler score worsened on {worse} draws in {case['name']}")

        row = dict(
            case=case["name"],
            policy=policy,
            paths=n,
            raw_hits=int(np.count_nonzero(h0)),
            expand_hits=int(np.count_nonzero(h1)),
            student_expand_hits=int(np.count_nonzero(h2)),
            changed=int(np.count_nonzero(changed)),
            original_right_miss=int(np.count_nonzero(raw[:, 1] < lo)),
            flagged=int(np.count_nonzero(flags)),
            recovered=int(np.count_nonzero(recovered)),
            recovered_flagged=int(np.count_nonzero(flags & recovered)),
            recovered_unflagged=int(np.count_nonzero(~flags & recovered)),
            flagged_still_miss=int(np.count_nonzero(flags & ~h1)),
            exact_strict=strict,
            exact_maybe=maybe,
            exact_worse=worse,
            raw_score=float(s0.mean()),
            expand_score=float(s1.mean()),
            student_expand_score=float(s2.mean()),
            raw_width=float(w0.mean()),
            expand_width=float(w1.mean()),
            student_expand_width=float(w2.mean()),
            delta_width_vs_raw=float((w1 - w0).mean()),
            delta_pL_vs_raw=float((p1 - p0).mean()),
            delta_pR_vs_raw=float((q1 - q0).mean()),
            delta_width_vs_student=float((w1 - w2).mean()),
            delta_pL_vs_student=float((p1 - p2).mean()),
            delta_pR_vs_student=float((q1 - q2).mean()),
        )
        for label, h, s in (("raw", h0, s0), ("student", h2, s2)):
            diff = s1 - s
            size = np.abs(diff)
            tol = 64 * np.finfo(float).eps * (1 + np.abs(s1) + np.abs(s))
            avg, se = float(diff.mean()), float(diff.std(ddof=1) / math.sqrt(n))
            t_crit = student.ppf(0.975, n - 1)
            share = omit = top = None
            if size.sum():
                top = int(size.argmax())
                share = float(size[top] / size.sum())
                omit = float(np.delete(diff, top).mean())
            for k, v in dict(
                diff=avg,
                ci_lo=avg - t_crit * se,
                ci_hi=avg + t_crit * se,
                wins=int(np.count_nonzero(diff < -tol)),
                losses=int(np.count_nonzero(diff > tol)),
                top_id=top,
                share=share,
                omit=omit,
                median=float(np.median(diff)),
                q05=float(np.quantile(diff, 0.05)),
                q95=float(np.quantile(diff, 0.95)),
            ).items():
                row[f"vs_{label}_{k}"] = v
        rows.append(row)
    return rows


def audit_block(
    case,
    raw_block,
    seed,
    *,
    deep=False,
    probes="native",
    require_witness_grams=True,
    allow_legacy=False,
):
    """Audit moments, endpoints, Gram witnesses, sensitivity sweeps, and probe digests in one block."""
    a = normalize_arrays(raw_block) if allow_legacy else raw_block
    if require_witness_grams or "z" in a or "candidate_bounds" in a:
        verify_moments_and_witness_selection(
            case,
            a,
            ref=case["ref"],
            require_moments=require_witness_grams,
            require_candidates=require_witness_grams,
        )
    E = a["endpoints"]
    T = a["trace"][:, None, None]
    q = a["quantiles"]
    V = np.column_stack([a[k] for k in ("native", "native", "marginal", "leading", "rational")])
    w = (q * np.sqrt(V))[:, None, :]
    raw_shape = E[:, :, :, 0, 0].shape
    l = np.broadcast_to(T - w, raw_shape)
    u = np.broadcast_to(T + w, raw_shape)

    if not (np.array_equal(E[:, :, :, 0, 0], l) and np.array_equal(E[:, :, :, 0, 1], u)):
        raise ArithmeticError(f"raw endpoint mismatch in {case['name']}")
    for j, method in enumerate(METHODS[1:], 1):
        rec = repair_batch(T, l, u, a["bound"][:, :, None], method=method)
        if not (np.array_equal(E[:, :, :, j, 0], rec["lower"]) and np.array_equal(E[:, :, :, j, 1], rec["upper"])):
            raise ArithmeticError(f"repaired endpoint mismatch ({method}) in {case['name']}")

    if require_witness_grams:
        missing = [
            k
            for k in ("K", "C", "J", "H", "witness_shift", "candidate_bounds", "g_sha256", "y_sha256")
            if k not in a
        ]
        if missing:
            raise ValueError(f"{case['name']}: block missing witness/digest fields {missing}")
        if a["id"][0] < case.get("sweep_paths", 0):
            sweep_missing = [k for k in ("sweep_bound", "sweep_H", "sweep_shift") if k not in a]
            if sweep_missing:
                raise ValueError(f"{case['name']}: block missing sensitivity sweep fields {sweep_missing}")

    indices = range(len(E)) if deep else [0]
    k0 = len(cert.OFFSETS)
    witnesses_checked = 0
    probes_checked = 0
    for i in indices:
        if probes != "stored" and (deep or a["id"][i] == 0):
            if "g_sha256" not in a:
                raise ValueError(f"{case['name']}: missing g_sha256 for probe audit")
            check_probe_digest(case, seed, a["id"][i], a["g_sha256"][i], probes)
            probes_checked += 1
        if require_witness_grams or "K" in a:
            K, C, J = a["K"][i], a["C"][i], a["J"][i]
            err = cert.ordinary_dot_bounds(K, J, case["n"])
            for k in range(k0):
                val = cert.certify_grams(
                    K, C, J, a["H"][i, k], a["witness_shift"][i, k],
                    gram_error=err, dy=a["dy"][i], dg=a["dg"][i],
                )
                if a["candidate_bounds"][i, k] != cert.round_bound(val):
                    raise ArithmeticError(f"witness bound mismatch in {case['name']} sketch {a['id'][i]}")
                witnesses_checked += 1
            if "sweep_bound" in a:
                dy_q = Fraction(float(a["dy"][i]))
                for k in range(len(SWEEP_OFFSETS)):
                    h = a["H"][i, k] if k < k0 else a["sweep_H"][i, k - k0]
                    v = a["sweep_shift"][i, k]
                    det = {}
                    cert.certify_grams(K, C, J, h, v, gram_error=err, dy=dy_q, dg=0, details=det)
                    f_lo, d_hi = det["f_lower"], det["d_upper"]
                    re_b = [cert.round_bound(max(Fraction(), f_lo - r * dy_q * d_hi)) for r in BUDGET_MULTIPLIERS]
                    if not np.array_equal(re_b, a["sweep_bound"][i, k]):
                        raise ArithmeticError(f"sensitivity sweep replay mismatch in {case['name']}")
    return witnesses_checked, probes_checked


def match_full_archive(archive_path, results_root=None):
    """Verify SHA-256 and exact byte correspondence between a FULL archive ZIP and compact frozen records."""
    base = (Path(results_root) if results_root is not None else results_dir()) / "cert_xl_full"
    frozen = base / "frozen"
    sample_dir = base / "witnesses"
    audit_meta = json.loads((base / "audit.json").read_bytes())
    plan = json.loads((frozen / "plan.json").read_bytes())

    with Path(archive_path).open("rb") as f:
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if actual_sha != audit_meta["archive_sha256"]:
        raise ValueError("FULL archive SHA-256 does not match audit.json")

    count = arrays = rows = 0
    with ZipFile(archive_path) as z:
        for f in frozen.iterdir():
            if f.is_file() and z.read(f.name) != f.read_bytes():
                raise ValueError(f"metadata mismatch in FULL archive: {f.name}")
        for c in plan["cases"]:
            name = c["name"]
            for rel_path, _ in design.block_slices(c):
                with (
                    np.load(io.BytesIO(z.read(rel_path)), allow_pickle=False) as orig,
                    np.load(frozen / rel_path, allow_pickle=False) as kept,
                ):
                    for key in kept.files:
                        x, y = kept[key], orig[key]
                        if not (x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()):
                            raise ValueError(f"array byte mismatch in {rel_path}:{key}")
                        arrays += 1
                    if rel_path.endswith("000000.npz"):
                        with np.load(sample_dir / f"{name}.npz", allow_pickle=False) as sample:
                            for key in sample.files:
                                x, y = sample[key], np.asarray(orig[key][0])
                                if not (x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()):
                                    raise ValueError(f"sampled witness mismatch in {name}:{key}")
                    count += 1
                    rows += len(kept["id"])
    if count != 528 or rows != 47872:
        raise ValueError(f"unexpected block/row counts: {count}, {rows}")
    return dict(blocks=count, rows=rows, arrays=arrays)


def _probe_worker(args):
    cfg, seed, items, mode = args
    for idx, digest in items:
        check_probe_digest(cfg, seed, idx, digest, mode)
    return len(items)


def verify_all_archive_probes(archive_path, *, workers=2, mode="fdlibm"):
    """Regenerate every distinct Gaussian sketch across shared streams in a complete study ZIP."""
    groups = {}
    with ZipFile(archive_path) as z:
        plan = json.loads(z.read("plan.json"))
        for case in plan["cases"]:
            stream = case["stream"]
            dims, hashes = groups.setdefault(stream, ((case["n"], case["m"]), {}))
            if dims != (case["n"], case["m"]):
                raise ValueError(f"inconsistent dimensions in shared stream {stream}")
            for rel_path, _ in design.block_slices(case):
                with np.load(io.BytesIO(z.read(rel_path)), allow_pickle=False) as rec:
                    for idx, digest in zip(rec["id"], rec["g_sha256"], strict=True):
                        if hashes.setdefault(int(idx), digest) != digest:
                            raise ValueError(f"inconsistent probe digest at stream {stream}, id {idx}")
    seed = plan["seed"]
    tasks = []
    for stream, ((n, m), hashes) in groups.items():
        cfg = {"stream": stream, "n": n, "m": m, "name": f"stream_{stream}"}
        step = max(1, min(256, 20_000_000 // (n * m)))
        items = list(hashes.items())
        tasks.extend((cfg, seed, items[i : i + step], mode) for i in range(0, len(items), step))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        matched = sum(pool.map(_probe_worker, tasks))
    return matched, len(groups)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate and verify Gaussian probe SHA-256 digests in a study ZIP.")
    parser.add_argument("archive", type=Path, help="Path to a complete study ZIP archive.")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes.")
    parser.add_argument(
        "--mode",
        choices=["native", "fdlibm"],
        default="fdlibm",
        help="Normal-tail rounding mode ('fdlibm' matches archived Linux glibc runs).",
    )
    args = parser.parse_args()
    matched, streams = verify_all_archive_probes(args.archive, workers=args.workers, mode=args.mode)
    print(f"Verified {matched:,} distinct Gaussian probe digests across {streams} shared streams (mode={args.mode}).")


if __name__ == "__main__":
    main()

