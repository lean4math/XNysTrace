"""Paired five-method interval evaluation and resumable block runner (Section 6.2)."""

from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
import gc
import hashlib
import io
import json
import os
import platform
from pathlib import Path
from statistics import NormalDist
import sys
from time import perf_counter
import uuid
import zipfile

import numpy as np
import scipy
from scipy.stats import t as student

from xnystrace import certificates as cert
from xnystrace.estimators import gram_matrices, loo_terms, variance_estimates
from xnystrace.intervals import repair_batch
from . import design, records, statistics
from .design import BUDGET_MULTIPLIERS, METHODS, MODELS, POLICIES, SWEEP_OFFSETS
from .operators.common import DATA_DIR, sync_device, to_host
from .sampling import atomic_write_bytes, csv_bytes, write_csv

WARMUP_SEED = 2026122088
THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@lru_cache(maxsize=64)
def _quantiles(m):
    z = NormalDist().inv_cdf(0.975)
    return np.array([z, student.ppf(0.975, m - 1), z, z, z])


def _evaluate_moments(g, y, K, C, J, xp):
    """Evaluate all five moment-based quantities with strict positivity for paired comparisons."""
    _, n, m = g.shape
    d = n - m + 1
    terms = loo_terms(g, y, K, C, J, xp)
    native = (d * terms.z - terms.q).var(axis=1, ddof=1) / m
    r = variance_estimates(terms.z, terms.delta, d)
    if not np.all(r.M > 0) or not np.all(native > 0):
        raise ArithmeticError("paired five-method study requires strictly positive M and V0")
    stats = dict(
        trace=terms.trace,
        native=native,
        marginal=r.marginal,
        leading=r.leading,
        rational=r.rational,
        base=terms.base,
        nu=terms.shift,
        k_hat=r.k_hat,
        B2=r.B2,
        M=r.M,
        cond=terms.condition,
        attempt=terms.attempts,
        rescue=terms.rescue,
        z=terms.z,
        q=terms.q,
        delta=terms.delta,
    )
    if not all(np.isfinite(v).all() for v in stats.values()):
        raise ArithmeticError("nonfinite paired moment estimate")
    return stats, terms.inverse


def _certify_batch(K, C, J, H0, nu, n, dy):
    """Evaluate single-witness and three-witness lower bounds across a batch of Gram triplets."""
    start = perf_counter()
    b, m = K.shape[:2]
    tr_c = np.diagonal(C, axis1=-2, axis2=-1).sum(-1)
    tr_k = np.diagonal(K, axis1=-2, axis2=-1).sum(-1)
    if not np.all(tr_c > 0):
        raise ArithmeticError("nonpositive cross-Gram trace in paired batch")
    shifts = nu[:, None] + np.asarray(cert.OFFSETS) * tr_c[:, None] / tr_k[:, None]
    H = np.empty((b, len(cert.OFFSETS), m, m))
    H[:, 0] = H0
    dot_radii = [cert.ordinary_dot_bounds(K[i], J[i], int(n)) for i in range(b)]
    gram_error = np.array([[cert.round_fraction(q, 1) for q in row] for row in dot_radii])
    candidate_bounds = np.empty_like(shifts)
    f_lower, d_upper = np.empty_like(shifts), np.empty_like(shifts)
    for j in range(len(cert.OFFSETS)):
        if j:
            H[:, j] = cert.shifted_inverse(K, C, shifts[:, j, None, None])
        for i in range(b):
            details = {}
            val = cert.certify_grams(
                K[i],
                C[i],
                J[i],
                H[i, j],
                shifts[i, j],
                gram_error=dot_radii[i],
                dy=dy[i],
                dg=0,
                details=details,
            )
            candidate_bounds[i, j] = cert.round_bound(val)
            f_lower[i, j] = cert.round_fraction(details["f_lower"], -1)
            d_upper[i, j] = cert.round_fraction(details["d_upper"], 1)
        if j == 0:
            single_s = (perf_counter() - start) / b

    selected = candidate_bounds.argmax(axis=1)
    bound = np.column_stack([candidate_bounds[:, 0], candidate_bounds[np.arange(b), selected]])
    return dict(
        witness_shift=shifts,
        H=H,
        f_lower=f_lower,
        d_upper=d_upper,
        candidate_bounds=candidate_bounds,
        selected_witness=selected,
        bound=bound,
        gram_error=gram_error,
        cert_single_s=np.full(b, single_s),
    )


def build_endpoints(stats, m):
    """Construct the (batch, policy, model, method, 2) binary64 interval tensor."""
    t = stats["trace"][:, None, None]
    bounds = stats["bound"][:, :, None]
    variances = np.column_stack(
        [stats[name] for name in ("native", "native", "marginal", "leading", "rational")]
    )
    quantiles = _quantiles(m)
    halfwidth = (quantiles * np.sqrt(variances))[:, None, :]
    lo, hi = t - halfwidth, t + halfwidth
    ends = np.empty((len(t), len(POLICIES), len(MODELS), len(METHODS), 2))
    ends[:, :, :, 0, 0] = lo
    ends[:, :, :, 0, 1] = hi
    for j, method in enumerate(METHODS[1:], 1):
        rec = repair_batch(t, lo, hi, bounds, method=method)
        ends[:, :, :, j, 0] = rec["lower"]
        ends[:, :, :, j, 1] = rec["upper"]
    if not (np.all(ends[..., 0] <= t[..., None]) and np.all(t[..., None] <= ends[..., 1])):
        raise ArithmeticError("repaired interval excludes point estimate")
    return dict(endpoints=ends, quantiles=np.broadcast_to(quantiles, (len(t), len(MODELS))).copy())


def evaluate_batch(g, y, dy, xp):
    """Evaluate all five variance estimators, both witness policies, and repairs on shared sketches."""
    if g.ndim != 3 or y.shape != g.shape or g.dtype != np.float64 or y.dtype != np.float64:
        raise ValueError("G and Y must be matching float64 arrays of shape (batch, n, m)")
    b, n, m = g.shape
    dy = np.asarray(dy)
    if not (
        b > 0
        and 2 <= m < n <= 2**30
        and dy.shape == (b,)
        and dy.dtype == np.float64
        and np.isfinite(dy).all()
        and np.all(dy >= 0)
    ):
        raise ValueError("invalid batch dimensions or operator error radii")

    sync_device(xp)
    start = perf_counter()
    K, C, J = gram_matrices(g, y, xp, require_dot_range=True)
    sync_device(xp)
    t_gram = perf_counter()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        stats, H0 = _evaluate_moments(g, y, K, C, J, xp)
        sync_device(xp)
        t_est = perf_counter()
        stats.update(_certify_batch(K, C, J, H0, stats["nu"], n, dy))
        t_cert = perf_counter()
        stats.update(build_endpoints(stats, m))
        t_end = perf_counter()

    stats.update(K=K, C=C, J=J)
    for key, dt in [
        ("gram_s", t_gram - start),
        ("estimate_s", t_est - t_gram),
        ("cert_s", t_cert - t_est),
        ("repair_s", t_end - t_cert),
    ]:
        stats[key] = np.full(b, dt / b)
    if not all(v.shape[0] == b and np.isfinite(v).all() for v in stats.values()):
        raise ArithmeticError("nonfinite or malformed batch evaluation output")
    return stats


def augment_sensitivity(case, block):
    """Evaluate extended witness shifts and inflated dy budgets on the first sweep_paths sketches."""
    if block["id"][0] >= case.get("sweep_paths", 0):
        return
    if block["id"][-1] >= case["sweep_paths"]:
        raise ValueError("sensitivity sweep must align with block boundaries")
    t0 = perf_counter()
    b, m = len(block["id"]), case["m"]
    K, C, J = block["K"], block["C"], block["J"]
    k0 = len(cert.OFFSETS)
    shift = (
        block["nu"][:, None]
        + np.array(SWEEP_OFFSETS)
        * np.trace(C, axis1=1, axis2=2)[:, None]
        / np.trace(K, axis1=1, axis2=2)[:, None]
    )
    shift[:, :k0] = block["witness_shift"]
    H_extra = np.empty((b, len(SWEEP_OFFSETS) - k0, m, m))
    B_sweep = np.empty((b, len(SWEEP_OFFSETS), len(BUDGET_MULTIPLIERS)))
    dot_radii = [cert.ordinary_dot_bounds(K[i], J[i], case["n"]) for i in range(b)]
    for k in range(len(SWEEP_OFFSETS)):
        if k < k0:
            h = block["H"][:, k]
        else:
            h = cert.shifted_inverse(K, C, shift[:, k, None, None])
            H_extra[:, k - k0] = h
        for i in range(b):
            det = {}
            dy = Fraction(float(block["dy"][i]))
            cert.certify_grams(
                K[i], C[i], J[i], h[i], shift[i, k], gram_error=dot_radii[i], dy=dy, dg=0, details=det
            )
            f, d = det["f_lower"], det["d_upper"]
            B_sweep[i, k] = [cert.round_bound(max(Fraction(), f - r * dy * d)) for r in BUDGET_MULTIPLIERS]
    block.update(
        sweep_H=H_extra,
        sweep_shift=shift,
        sweep_bound=B_sweep,
        sweep_s=np.full(b, (perf_counter() - t0) / b),
    )


def compute_batch(case, seed, ids, operator_fn, xp):
    """Generate probes, apply operator, evaluate intervals, and record per-stage timings."""
    t_in0 = perf_counter()
    G = design.generate_probes(case, seed, ids)
    b = len(ids)
    g = xp.asarray(G)
    sync_device(xp)
    t0 = perf_counter()
    y, dy, op_info = operator_fn(g)
    sync_device(xp)
    t1 = perf_counter()
    out = evaluate_batch(g, y, dy, xp)
    sync_device(xp)
    t2 = perf_counter()
    verify_s = op_info.pop("verify_seconds")
    Y = to_host(y)
    out.update(op_info)
    out.update(
        id=np.asarray(ids, dtype=np.int64),
        failed=np.zeros(b, bool),
        verify_s=verify_s,
        action_s=np.maximum(0.0, (t1 - t0) / b - verify_s),
        wall_s=np.full(b, (t2 - t0) / b),
        batch_used=np.full(b, b, np.int32),
        dy=dy,
        dg=np.zeros(b),
        g_sha256=np.array([design.array_sha256(x) for x in G], dtype="S64"),
        y_sha256=np.array([design.array_sha256(x) for x in Y], dtype="S64"),
    )
    t3 = perf_counter()
    out.update(
        input_s=np.full(b, (t0 - t_in0) / b),
        export_s=np.full(b, (t3 - t2) / b),
        compute_io_s=np.full(b, (t3 - t_in0) / b),
    )
    return out


def _summary_block(block):
    return {k: v for k, v in block.items() if k not in records.SUMMARY_DROP_KEYS}


def run_block(case, seed, ids, operator_fn, xp, *, study_id, compute_version, session_id):
    """Execute one checkpoint block with automatic GPU OOM batch-size halving."""
    start = 0
    size = 1 if ids[0] < case.get("scale_paths", 0) else case["batch"]
    chunks = []
    oom_retries = 0
    while start < len(ids):
        sub = ids[start : start + size]
        try:
            chunk = compute_batch(case, seed, sub, operator_fn, xp)
        except Exception as err:
            is_oom = xp is not np and size > 1 and isinstance(err, xp.cuda.memory.OutOfMemoryError)
            if not is_oom:
                raise
            size = max(1, size // 2)
            oom_retries += 1
            print(f"CUDA OOM on {case['name']}; retrying with batch size {size}", flush=True)
            gc.collect()
            xp.get_default_memory_pool().free_all_blocks()
        else:
            chunks.append(chunk)
            start += len(sub)
    out = {k: np.concatenate([r[k] for r in chunks], axis=0) for k in chunks[0]}
    n_ids = len(ids)
    out["oom_retries_block"] = np.full(n_ids, oom_retries, np.int32)
    out["case"] = np.full(n_ids, case["name"], dtype="U32")
    out["study"] = np.full(n_ids, study_id, dtype="U32")
    out["compute_version"] = np.full(n_ids, compute_version, dtype="U16")
    out["session"] = np.full(n_ids, session_id, dtype="U16")
    augment_sensitivity(case, out)
    return out


def save_block_npz(path, block):
    path = Path(path)
    buf = io.BytesIO()
    np.savez_compressed(buf, **block)
    atomic_write_bytes(path, buf.getvalue())
    prefix = f".{path.name}."
    for stale_tmp in path.parent.glob(f".{path.name}.*.tmp"):
        if stale_tmp.name.startswith(prefix) and len(stale_tmp.name) == len(prefix) + 14:
            stale_tmp.unlink(missing_ok=True)


def runtime_environment(xp):
    info = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        backend=xp.__name__,
        device="CPU",
        cpu_count=os.cpu_count(),
        threads={var: os.environ.get(var, "") for var in THREAD_ENV_VARS},
    )
    if xp is not np:
        dev = xp.cuda.Device()
        prop = xp.cuda.runtime.getDeviceProperties(dev.id)
        gpu = prop["name"]
        info.update(
            device=gpu.decode() if isinstance(gpu, bytes) else str(gpu),
            cupy=xp.__version__,
            cuda_runtime=int(xp.cuda.runtime.runtimeGetVersion()),
            cuda_driver=int(xp.cuda.runtime.driverGetVersion()),
            memory=int(prop["totalGlobalMem"]),
        )
    return info


def _json_bytes(payload):
    return (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


_EXPORT_MARKER = ".exporting.json"


def _check_summary_files(study_dir, study_id, comp_ver):
    """Keep committed tables and recognize new CSVs left by an interrupted export."""
    published = set()
    status = study_dir / "status.json"
    if status.is_file():
        doc = json.loads(status.read_bytes())
        if not isinstance(doc, dict) or doc.get("study") != study_id or doc.get("compute_version") != comp_ver:
            raise ValueError(f"mismatched status.json in {study_dir}")
        names = doc.get("tables", [])
        if not isinstance(names, list) or any(t not in statistics.SUMMARY_TABLE_NAMES for t in names):
            raise ValueError(f"invalid summary table list in {status}")
        published = set(names)

    pending = {}
    marker = study_dir / _EXPORT_MARKER
    if marker.is_file():
        doc = json.loads(marker.read_bytes())
        if not isinstance(doc, dict) or doc.get("study") != study_id:
            raise ValueError(f"mismatched {_EXPORT_MARKER} in {study_dir}")
        pending = doc.get("pending", {})

    for name in statistics.SUMMARY_TABLE_NAMES:
        path = study_dir / f"{name}.csv"
        if name in published or not path.exists():
            continue
        if name in pending and hashlib.sha256(path.read_bytes()).hexdigest() == pending[name]:
            continue
        raise FileExistsError(
            f"refusing to overwrite unrecorded {path.name} in {study_dir}; "
            "back up and move it outside the study directory before resuming"
        )
    return published


def prepare_study(profile, xp, output_parent):
    """Build study plan, inventory any existing checkpoints once, and record the active session."""
    if profile in ("FULL", "QUICK") and xp is np:
        raise RuntimeError("FULL and QUICK profiles require CuPy with an active CUDA GPU")
    with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as z:
        features = z["features"]
    if features.shape != (4898, 11) or features.dtype != np.float64:
        raise ValueError("unexpected White Wine feature matrix")

    comp_ver = records.compute_version_id()
    cfg = design.study_plan(profile)
    cfg.update(
        compute_version=comp_ver,
        rng="NumPy PCG64DXSM / SeedSequence([seed, stream, id]), row-major n x m",
        models=list(MODELS),
        methods=list(METHODS),
        policies=list(POLICIES),
        offsets=list(cert.OFFSETS),
    )
    for c in cfg["cases"]:
        c["factor_sha256"] = design.factor_hash(c, features)
        c["ref"] = list(design.operator_module(c).truth(c, features))

    plan_raw = _json_bytes(cfg)
    study_id = f"{profile}-{hashlib.sha256(plan_raw).hexdigest()[:16]}"
    study_dir = Path(output_parent) / study_id
    plan_path = study_dir / "plan.json"
    env_path = study_dir / "environment.json"
    status_path = study_dir / "status.json"
    marker_path = study_dir / _EXPORT_MARKER
    blocks_root = study_dir / "blocks"

    has_existing_files = (
        plan_path.exists()
        or env_path.exists()
        or status_path.exists()
        or marker_path.exists()
        or (blocks_root.exists() and any(p.is_file() for p in blocks_root.rglob("*")))
    )

    session_id = uuid.uuid4().hex[:12]
    env = runtime_environment(xp)
    env.update(study=study_id, compute_version=comp_ver, session=session_id)

    _check_summary_files(study_dir, study_id, comp_ver)
    if has_existing_files:
        if not plan_path.is_file():
            raise FileNotFoundError(f"missing plan.json in existing study directory {study_dir}")
        if not env_path.is_file():
            raise FileNotFoundError(
                f"missing environment.json in existing study directory {study_dir}; refusing to overwrite session history"
            )
        if plan_path.read_bytes() != plan_raw:
            raise ValueError(
                f"existing plan.json in {study_dir} does not match current configuration or compute_version"
            )
        inv, _, env_doc = records.inspect_study_directory(
            study_dir,
            allow_legacy=False,
            require_complete=False,
            require_status=False,
            check_status_counts=False,
            expected_version=comp_ver,
            summary_only=True,
        )
        initial = env_doc["initial"]
        init_sig = records.timing_signature(initial)
        if records.timing_signature(env) != init_sig:
            raise RuntimeError(
                f"hardware, platform, library, or BLAS thread settings changed relative to initial session "
                f"in {study_dir} ({init_sig} -> {records.timing_signature(env)}); "
                "use a separate --output directory"
            )
        env_doc["sessions"] = [*env_doc.get("sessions", [initial]), env]
        atomic_write_bytes(env_path, _json_bytes(env_doc))
        case_blocks = {k: list(v) for k, v in inv.case_blocks.items()}
        completed_slices = set(inv.present_slices)
    else:
        atomic_write_bytes(plan_path, plan_raw)
        env_doc = dict(study=study_id, compute_version=comp_ver, initial=env, sessions=[env])
        atomic_write_bytes(env_path, _json_bytes(env_doc))
        case_blocks = {}
        completed_slices = set()

    return dict(
        cfg=cfg,
        features=features,
        xp=xp,
        study_id=study_id,
        compute_version=comp_ver,
        session_id=session_id,
        study_dir=study_dir,
        env=env,
        env_doc=env_doc,
        case_blocks=case_blocks,
        completed_slices=completed_slices,
    )


def execute_blocks(study, max_blocks=0):
    """Run remaining planned blocks, reusing blocks already validated during prepare_study."""
    if int(max_blocks) != max_blocks or max_blocks < 0:
        raise ValueError("max_blocks must be a nonnegative integer")
    cfg, xp, study_dir = study["cfg"], study["xp"], study["study_dir"]
    study_id, comp_ver, session_id = study["study_id"], study["compute_version"], study["session_id"]
    completed_slices = study["completed_slices"]
    case_blocks = study["case_blocks"]

    total = sum(c["paths"] for c in cfg["cases"])
    new_blocks = done = reused = 0
    t_begin = perf_counter()

    for c in cfg["cases"]:
        operator_fn = None
        t_case = perf_counter()
        fresh_in_case = 0
        for rel_path, ids in design.block_slices(c):
            if rel_path in completed_slices:
                reused += len(ids)
                done += len(ids)
                continue
            if max_blocks and new_blocks >= max_blocks:
                print(f"Reached block limit ({max_blocks}). Re-run without --max-blocks to resume.")
                return
            if operator_fn is None:
                operator_fn = design.operator_module(c).make(c, study["features"], xp)
                compute_batch(c, WARMUP_SEED, [0], operator_fn, xp)
                t_case = perf_counter()

            block = run_block(
                c,
                cfg["seed"],
                ids,
                operator_fn,
                xp,
                study_id=study_id,
                compute_version=comp_ver,
                session_id=session_id,
            )
            save_block_npz(study_dir / rel_path, block)
            completed_slices.add(rel_path)
            case_blocks.setdefault(c["name"], []).append(_summary_block(block))

            fresh_in_case += len(ids)
            new_blocks += 1
            done += len(ids)
            remaining = c["paths"] - int(ids[-1]) - 1
            if new_blocks == 1 or new_blocks % 4 == 0 or remaining == 0:
                eta = remaining * (perf_counter() - t_case) / fresh_in_case
                elapsed = (perf_counter() - t_begin) / 60
                print(
                    f"{done:5d}/{total} | {c['name']:16s} | case ETA {eta:4.0f}s | elapsed {elapsed:4.1f} min",
                    flush=True,
                )
        del operator_fn
        if xp is not np:
            xp.get_default_memory_pool().free_all_blocks()

    print(f"Completed {done}/{total} sketches ({reused} reused from checkpoints).")


def summarize_and_export(study, *, export_zip=False):
    """Summarize in-memory block views, atomically write CSV tables and status.json, and optionally ZIP."""
    cfg, study_dir, study_id, comp_ver = (
        study["cfg"],
        study["study_dir"],
        study["study_id"],
        study["compute_version"],
    )
    if "case_blocks" in study and "completed_slices" in study:
        raw_map = study["case_blocks"]
        present = study["completed_slices"]
    else:
        inv, _, _ = records.inspect_study_directory(
            study_dir,
            allow_legacy=False,
            require_complete=False,
            require_status=False,
            check_status_counts=False,
            expected_version=comp_ver,
            summary_only=True,
        )
        raw_map = inv.case_blocks
        present = inv.present_slices

    case_blocks, case_records, counts, used_sessions = {}, {}, {}, set()
    for c in cfg["cases"]:
        blks = sorted(raw_map.get(c["name"], ()), key=lambda b: int(b["id"][0]))
        n_done = sum(len(b["id"]) for b in blks)
        counts[c["name"]] = n_done
        if blks:
            case_blocks[c["name"]] = blks
            for b in blks:
                if "session" in b:
                    used_sessions.update(map(str, np.unique(b["session"])))
            if n_done == c["paths"]:
                case_records[c["name"]] = records.build_case_record(c, blks)

    planned = [rel for c in cfg["cases"] for rel, _ in design.block_slices(c)]
    completed = sum(counts.values())
    expected = sum(int(c["paths"]) for c in cfg["cases"])
    complete = all(counts[c["name"]] == c["paths"] for c in cfg["cases"])
    sessions_list = sorted(used_sessions)

    if not case_blocks:
        raise ValueError("no completed blocks available to summarize")

    summary = statistics.summarize_study(cfg["cases"], case_blocks, case_records)
    tables = {name: csv_bytes(rows) for name, rows in summary.expected_tables().items()}
    published = _check_summary_files(study_dir, study_id, comp_ver)
    if {rel for rel in planned if (study_dir / rel).is_file()} != present:
        raise RuntimeError("Checkpoint files changed during the run. Resume before exporting.")

    # A planned filename alone cannot identify a CSV left by an interrupted write.
    pending = {name: hashlib.sha256(data).hexdigest() for name, data in tables.items() if name not in published}
    marker_path = study_dir / _EXPORT_MARKER
    atomic_write_bytes(marker_path, _json_bytes({"study": study_id, "pending": pending}))
    for name, data in tables.items():
        write_csv(study_dir / f"{name}.csv", data)

    status = dict(
        study=study_id,
        profile=cfg["profile"],
        compute_version=comp_ver,
        complete=complete,
        counts=counts,
        completed=completed,
        expected=expected,
        blocks_completed=len(present),
        blocks_expected=len(planned),
        sessions=sessions_list,
        tables=list(tables),
        unconverged=sum(r["unconverged"] for r in summary.timing),
    )
    status_bytes = _json_bytes(status)

    zip_path = None
    if export_zip:
        suffix = "COMPLETE" if complete else f"PARTIAL-{completed}"
        zip_path = study_dir / f"XNysTrace-{study_id}-{suffix}.zip"
        tmp_zip = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for meta in ("plan.json", "environment.json"):
                z.write(study_dir / meta, arcname=meta)
            z.writestr("status.json", status_bytes)
            for name, data in tables.items():
                z.writestr(f"{name}.csv", data)
            for rel in planned:
                if rel in present:
                    z.write(study_dir / rel, arcname=rel, compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_zip, zip_path)

    atomic_write_bytes(study_dir / "status.json", status_bytes)
    marker_path.unlink(missing_ok=True)
    state_tag = "COMPLETE" if complete else "PARTIAL"
    print(
        f"{state_tag}: {completed}/{expected} sketches ({len(present)}/{len(planned)} blocks) | "
        f"unconverged={status['unconverged']} | results in {study_dir}"
    )
    if zip_path is not None:
        print(f"Archive: {zip_path}")
    return status, summary, zip_path
