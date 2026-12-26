"""Independent seven-case CPU replication, probe replay, and paired contrasts (Appendix I)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import platform

if __name__ in ("__main__", "__mp_main__"):
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

import numpy as np
from scipy.stats import t as student

from xnystrace import certificates as cert
from xnystrace.intervals import repair_batch
from . import design, paired, records, replay
from .design import METHODS, MODELS
from .operators.common import BUILD_DIR, DATA_DIR
from .records import CaseRecord, normalize_arrays
from .sampling import read_csv, write_csv

DEFAULT_DIR = BUILD_DIR / "followup"
SEED = 1780528147
N_PATHS = 1024
CASE_NAMES = [
    "wine_m10_b30",
    "wine_m11_b30",
    "wine_m11_b20",
    "ridge_e6",
    "ridge_e11",
    "digits_m8_sd64",
    "digits_m8_sd128",
]


def build_plan():
    with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as archive:
        features = archive["features"]
    full_cases = {c["name"]: c for c in design.study_plan("FULL")["cases"]}
    cases = []
    for name in CASE_NAMES:
        c = dict(full_cases[name], paths=N_PATHS, batch=16, block=128, sweep_paths=0, scale_paths=0)
        c["factor_sha256"] = design.factor_hash(c, features)
        c["ref"] = list(design.operator_module(c).truth(c, features))
        cases.append(c)
    return dict(
        cases=cases,
        seed=SEED,
        alpha=0.05,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
    )


def _run_single_case(case, directory):
    path = Path(directory) / f"{case['name']}.npz"
    if path.exists():
        raise FileExistsError(path)
    with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as z:
        features = z["features"]
    op_mod = design.operator_module(case)
    if design.factor_hash(case, features) != case["factor_sha256"]:
        raise ValueError(f"factor_sha256 mismatch for {case['name']}")
    if list(op_mod.truth(case, features)) != case["ref"]:
        raise ValueError(f"reference trace mismatch for {case['name']}")
    fn = op_mod.make(case, features, np)
    parts = []
    for start in range(0, N_PATHS, case["batch"]):
        ids = np.arange(start, start + case["batch"])
        chunk = paired.compute_batch(case, SEED, ids, fn, np)
        chunk["case"] = np.full(len(ids), case["name"], dtype="U32")
        chunk["study"] = np.full(len(ids), "FOLLOWUP", dtype="U32")
        if not np.all(chunk["converged"]):
            raise ArithmeticError(f"unconverged CG solve in followup {case['name']}")
        parts.append(chunk)
    merged = {k: np.concatenate([r[k] for r in parts], axis=0) for k in parts[0] if not k.endswith("_s")}
    paired.save_block_npz(path, merged)
    return case["name"], len(merged["id"])


def _verify_stream_probes(case, seed, digests, mode):
    """Regenerate every Gaussian sketch in a stream and compare SHA-256 digests."""
    if mode == "stored":
        return 0
    for idx, digest in enumerate(digests):
        replay.check_probe_digest(case, seed, idx, digest, mode)
    return len(digests)


def _audit_full_followup_record(case, arrays):
    """Verify candidate-to-bound selection, endpoints, and all 3 * N_PATHS Gram witnesses."""
    cands = arrays["candidate_bounds"]
    sel = arrays["selected_witness"]
    bnd = arrays["bound"]
    if (
        np.any(arrays["failed"])
        or cands.shape != (len(bnd), len(cert.OFFSETS))
        or sel.shape != (len(bnd),)
        or np.any(cands < 0)
        or np.any(cands > case["ref"][1])
        or not np.array_equal(bnd[:, 0], cands[:, 0])
        or not np.array_equal(bnd[:, 1], cands.max(axis=1))
        or not np.array_equal(sel, cands.argmax(axis=1))
    ):
        raise ArithmeticError(f"{case['name']}: selected bound or witness index does not match candidates")
    if "dg" in arrays and np.any(arrays["dg"] != 0):
        raise ArithmeticError(f"unexpected nonzero dg in followup {case['name']}")
    if "batch_used" in arrays:
        records._validate_batch_partition(arrays["batch_used"], case, arrays["id"])

    E = arrays["endpoints"]
    T = arrays["trace"][:, None, None]
    q = arrays["quantiles"]
    V = np.column_stack([arrays[k] for k in ("native", "native", "marginal", "leading", "rational")])
    w = (q * np.sqrt(V))[:, None, :]
    raw_shape = E[:, :, :, 0, 0].shape
    l = np.broadcast_to(T - w, raw_shape)
    u = np.broadcast_to(T + w, raw_shape)
    if not (np.array_equal(E[:, :, :, 0, 0], l) and np.array_equal(E[:, :, :, 0, 1], u)):
        raise ArithmeticError(f"raw endpoint mismatch in followup {case['name']}")
    for j, method in enumerate(METHODS[1:], 1):
        rec = repair_batch(T, l, u, arrays["bound"][:, :, None], method=method)
        if not (
            np.array_equal(E[:, :, :, j, 0], rec["lower"])
            and np.array_equal(E[:, :, :, j, 1], rec["upper"])
        ):
            raise ArithmeticError(f"repaired endpoint mismatch ({method}) in followup {case['name']}")

    if not np.all(arrays["converged"]):
        raise ArithmeticError(f"unconverged draw in followup {case['name']}")
    n_wit = 0
    for i in range(len(E)):
        K, C, J = arrays["K"][i], arrays["C"][i], arrays["J"][i]
        err = cert.ordinary_dot_bounds(K, J, case["n"])
        for k in range(len(cert.OFFSETS)):
            val = cert.certify_grams(
                K,
                C,
                J,
                arrays["H"][i, k],
                arrays["witness_shift"][i, k],
                gram_error=err,
                dy=arrays["dy"][i],
                dg=arrays["dg"][i],
            )
            if arrays["candidate_bounds"][i, k] != cert.round_bound(val):
                raise ArithmeticError(f"witness bound mismatch in followup {case['name']} sketch {i}")
            n_wit += 1
    return n_wit


def _evaluate_endpoints(endpoints, ref):
    lower, upper = endpoints.T
    lo, hi = ref
    t = (lo + hi) / 2
    hit = (lower <= lo) & (upper >= hi)
    if not np.array_equal(hit, (lower <= hi) & (upper >= lo)):
        raise ArithmeticError("ambiguous hit classification in CPU replication")
    width = (upper - lower) / t
    left = 40 * np.maximum(lower - t, 0) / t
    right = 40 * np.maximum(t - upper, 0) / t
    scores = width + left + right
    return hit, scores


def _contrast(lhs, rhs):
    hits, scores = lhs
    base_hits, base_scores = rhs
    diff = scores - base_scores
    half = student.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return dict(
        diff=float(diff.mean()),
        lo=float(diff.mean() - half),
        hi=float(diff.mean() + half),
        gained=int((hits & ~base_hits).sum()),
        lost=int((~hits & base_hits).sum()),
    )


def compare_directory(directory, check=False, *, probes="native"):
    """Verify probe digests, optional full Gram witnesses, and all 140 paired model contrasts."""
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_bytes())
    expected_plan = build_plan()
    stripped_saved = [{k: v for k, v in c.items() if k != "scale_paths"} for c in plan.get("cases", [])]
    stripped_expected = [{k: v for k, v in c.items() if k != "scale_paths"} for c in expected_plan["cases"]]
    if plan.get("seed") != SEED or stripped_saved != stripped_expected:
        raise ValueError("replication plan differs from the seven reference configurations")

    model_pairs = []
    streams = {}
    stream_rep_case = {}
    witnesses_checked = 0
    compact_cases = 0

    for config in plan["cases"]:
        name = config["name"]
        with np.load(directory / f"{name}.npz", allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        arrays = normalize_arrays(raw)
        is_compact = set(arrays.keys()) == {"id", "bound", "g_sha256", "endpoints"}

        np.testing.assert_array_equal(arrays["id"], np.arange(N_PATHS))
        if (
            arrays["endpoints"].shape != (N_PATHS, 2, 5, 4, 2)
            or not np.isfinite(arrays["endpoints"]).all()
            or arrays["bound"].shape != (N_PATHS, 2)
            or not np.all((0 <= arrays["bound"]) & (arrays["bound"] <= config["ref"][0]))
        ):
            raise ArithmeticError(f"invalid interval or lower-bound array in {name}")

        if is_compact:
            compact_cases += 1
        else:
            if "K" not in arrays or "H" not in arrays:
                raise ValueError(f"non-compact replication {name} is missing Gram witness arrays")
            if check:
                replay.verify_moments(config, arrays)
            witnesses_checked += _audit_full_followup_record(config, arrays)

        hashes = arrays["g_sha256"]
        prev = streams.setdefault(config["stream"], hashes)
        stream_rep_case.setdefault(config["stream"], config)
        if not np.array_equal(hashes, prev):
            raise ValueError(f"shared probe digest mismatch in stream {config['stream']} ({name})")

        case = CaseRecord(config, arrays)
        evaluated = {}
        for model in MODELS:
            ivs = {method: case.interval("three", model, method) for method in METHODS}
            flag = case.bound("three") > ivs["raw"][:, 1]
            ivs["switch"] = np.where(flag[:, None], ivs["expand"], ivs["cut"])
            res = {method: _evaluate_endpoints(pair, case.reference) for method, pair in ivs.items()}
            raw_hits, raw_scores = res["raw"]
            for method, (hits, scores) in res.items():
                if (raw_hits & ~hits).any() or np.any(scores > raw_scores + 1e-12 * (1 + raw_scores)):
                    raise ArithmeticError(f"coverage loss or score increase in {name} ({model}, {method})")
            evaluated[model] = res

        for baseline in ("student", "marginal", "leading", "native"):
            for method, sample in evaluated["rational"].items():
                model_pairs.append(
                    dict(
                        case=name,
                        base=baseline,
                        method=method,
                        **_contrast(sample, evaluated[baseline][method]),
                    )
                )

    if len(set(np.concatenate(list(streams.values())))) != N_PATHS * len(streams):
        raise ValueError("distinct probe streams unexpectedly overlap")

    probes_checked = 0
    if check or probes != "stored":
        for stream_id, hashes in streams.items():
            probes_checked += _verify_stream_probes(stream_rep_case[stream_id], SEED, hashes, probes)

    csv_path = directory / "model_pairs.csv"
    if check:
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing {csv_path}")
        legacy_base = {"student": "Student", "marginal": "U", "leading": "Lw", "native": "V0"}
        legacy_method = {"expand": "expand4"}
        saved = read_csv(csv_path)
        if len(saved) != len(model_pairs):
            raise ValueError(f"expected {len(model_pairs)} contrasts in {csv_path}, got {len(saved)}")
        for old, row in zip(saved, model_pairs, strict=True):
            expected_base = old["base"]
            actual_base = (
                legacy_base.get(row["base"], row["base"])
                if expected_base in legacy_base.values()
                else row["base"]
            )
            expected_method = old["method"]
            actual_method = (
                legacy_method.get(row["method"], row["method"])
                if expected_method == "expand4"
                else row["method"]
            )
            if actual_base != expected_base or actual_method != expected_method or old["case"] != row["case"]:
                raise ValueError(f"row label mismatch in {csv_path}: {old} vs {row}")
            for key in ("diff", "lo", "hi", "gained", "lost"):
                val = row[key]
                if str(val) != old[key] and not math.isclose(
                    float(old[key]), float(val), rel_tol=2e-10, abs_tol=2e-14
                ):
                    raise ValueError(f"{row['case']}: mismatch in {key} ({old[key]} vs {val})")
    else:
        write_csv(csv_path, model_pairs)

    cert_scope = (
        f"compact bounds ({compact_cases} cases, Gram matrices omitted in compact archive)"
        if compact_cases == len(plan["cases"])
        else f"{witnesses_checked:,} recomputed Gram witnesses"
    )
    probe_scope = "probe replay skipped" if probes == "stored" else f"{probes_checked:,} regenerated {probes} probes"
    print(
        f"Compared {len(model_pairs)} CPU contrasts across {len(streams) * N_PATHS:,} distinct sketches "
        f"({probe_scope}; {cert_scope})."
    )
    return model_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes.")
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR, help="Output or archive directory.")
    parser.add_argument("--check", action="store_true", help="Verify saved replication records and contrasts.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fdlibm",
        dest="probes",
        action="store_const",
        const="fdlibm",
        help="Match Linux glibc normal-tail rounding when replaying archived probes.",
    )
    mode.add_argument(
        "--stored-only",
        dest="probes",
        action="store_const",
        const="stored",
        help="Skip probe regeneration and verify stored arrays and contrasts only.",
    )
    parser.set_defaults(probes="native")
    args = parser.parse_args()
    if args.check:
        compare_directory(args.directory, check=True, probes=args.probes)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.directory.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    (args.directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, count in pool.map(partial(_run_single_case, directory=args.directory), plan["cases"]):
            print(f"{name}: {count} sketches", flush=True)
    compare_directory(args.directory, check=False, probes=args.probes)


if __name__ == "__main__":
    main()
