"""Record schema, plan-driven block inventory, ownership checks, and legacy archive translation."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from xnystrace import certificates as cert
from . import design
from .design import BUDGET_MULTIPLIERS, METHODS, MODELS, POLICIES, SWEEP_OFFSETS, block_slices
from .operators.common import DATA_DIR, ROOT, results_dir

LEGACY_POLICY_TO_CANONICAL = {"trace": "single", "grid_max": "three", "single": "single", "three": "three"}
LEGACY_MODEL_TO_CANONICAL = {
    "V0": "native", "Student": "student", "U": "marginal", "Lw": "leading", "Lite": "rational",
    "native": "native", "student": "student", "marginal": "marginal", "leading": "leading", "rational": "rational",
}
LEGACY_METHOD_TO_CANONICAL = {"raw": "raw", "cut": "cut", "move": "move", "expand4": "expand", "expand": "expand"}
LEGACY_ARRAY_KEY_MAP = {
    "T": "trace", "V0": "native", "U": "marginal", "Lw": "leading", "Lite": "rational",
    "floor": "bound", "floors": "candidate_bounds", "pick": "selected_witness",
    "cert_trace_s": "cert_single_s", "sweep_floor": "sweep_bound",
    "dif": "delta", "Bmom": "B2", "k": "k_hat",
}

CORE_BLOCK_FIELDS = (
    "id", "failed", "converged", "endpoints", "bound", "selected_witness",
    "trace", "native", "marginal", "leading", "rational",
    "nu", "cond", "dy", "attempt", "rescue",
    "action_s", "verify_s", "gram_s", "estimate_s", "cert_single_s", "cert_s", "repair_s", "wall_s",
)

FULL_WITNESS_FIELDS = (
    "quantiles", "candidate_bounds", "witness_shift", "f_lower", "d_upper", "dg",
    "z", "q", "delta", "base", "B2", "M", "k_hat", "batch_used",
    "K", "C", "J", "H", "gram_error", "g_sha256", "y_sha256", "case", "study",
)

_COMPUTE_SOURCE_PATHS = (
    "xnystrace/__init__.py", "xnystrace/estimators.py", "xnystrace/certificates.py", "xnystrace/intervals.py",
    "experiments/design.py", "experiments/paired.py", "experiments/operators/common.py",
    "experiments/operators/wine.py", "experiments/operators/ridge.py", "experiments/operators/digits.py",
    "experiments/operators/grid.py", "experiments/operators/elliptic.py",
)

SUMMARY_DROP_KEYS = ("K", "C", "J", "H", "sweep_H")
_RESERVED_SUMMARY_TABLES = frozenset((
    "metrics", "paired", "primary", "comparisons", "interactions",
    "timing", "budgets", "tolerance_pairs", "shift_budget", "scale_timing",
))
_BLOCK_TMP_RE = re.compile(r"^\.([0-9]{6}\.npz)\.[0-9a-f]{10}\.tmp$")


@lru_cache(maxsize=1)
def compute_version_id():
    """Deterministic 16-hex digest of core estimation, certification, and operator modules."""
    h = hashlib.sha256()
    for rel in _COMPUTE_SOURCE_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")
        h.update(rel.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
    for dataset in ("uci_wine_white.npz", "digits.npz"):
        h.update(dataset.encode("utf-8") + b"\0" + (DATA_DIR / dataset).read_bytes() + b"\0")
    return h.hexdigest()[:16]


def timing_signature(env):
    """Hardware, OS, library, and BLAS thread signature governing timing comparability."""
    py_ver = str(env.get("python", "")).split()[0]
    return (
        env.get("backend"),
        env.get("device"),
        env.get("platform"),
        py_ver,
        env.get("numpy"),
        env.get("scipy"),
        env.get("cupy"),
        env.get("threads"),
    )


def is_planned_block_temp(file_path, study_dir, planned_rel_set):
    """Return True only if file_path is an interrupted atomic-write temp file for a planned block."""
    m = _BLOCK_TMP_RE.match(file_path.name)
    if m is None:
        return False
    try:
        parent_rel = file_path.parent.relative_to(study_dir).as_posix()
    except ValueError:
        return False
    return f"{parent_rel}/{m.group(1)}" in planned_rel_set


def default_paired_dir(root=None):
    """Locate a paired study directory inside a results tree or explicit study path."""
    base = Path(root) if root is not None else results_dir()
    for directory in (base, base / "paired", base / "cert_xl_full" / "frozen"):
        if (directory / "plan.json").is_file():
            return directory
    raise FileNotFoundError(
        f"Could not find plan.json under {base}. Extract XNysTrace-Results.zip or pass --paired-dir."
    )


def normalize_arrays(raw_dict):
    """Translate historical archive field names to canonical names when reading legacy archives."""
    return {LEGACY_ARRAY_KEY_MAP.get(k, k): v for k, v in raw_dict.items()}


def read_study_plan(study_dir=None, *, allow_legacy=True):
    """Load plan.json and check that policy, model, and repair axes match canonical order."""
    directory = default_paired_dir(study_dir)
    plan = json.loads((directory / "plan.json").read_bytes())
    is_legacy = "strategies" in plan and "policies" not in plan
    if is_legacy and not allow_legacy:
        raise ValueError(f"legacy plan schema is not permitted for new study {directory}")

    if is_legacy:
        raw_policies = plan.get("strategies")
        pol = tuple(LEGACY_POLICY_TO_CANONICAL.get(x) for x in (raw_policies or ()))
        mod = tuple(LEGACY_MODEL_TO_CANONICAL.get(x) for x in plan.get("models", ()))
        meth = tuple(LEGACY_METHOD_TO_CANONICAL.get(x) for x in plan.get("methods", ()))
    else:
        pol = tuple(plan.get("policies", ()))
        mod = tuple(plan.get("models", ()))
        meth = tuple(plan.get("methods", ()))

    if pol != POLICIES or mod != MODELS or meth != METHODS:
        raise ValueError(f"unsupported axis ordering in {directory / 'plan.json'}")
    return plan, directory


def _is_hex_digest_array(arr, length):
    if arr.shape != (length,) or arr.dtype.kind not in ("S", "U"):
        return False
    for item in arr:
        s = item.decode("ascii", errors="ignore") if isinstance(item, bytes) else str(item)
        if len(s) != 64 or any(ch not in "0123456789abcdef" for ch in s):
            return False
    return True


def _validate_batch_partition(batch_used, case, expected_ids):
    """Verify that batch_used forms valid contiguous sub-batches within planned limits."""
    b = len(expected_ids)
    arr = np.asarray(batch_used)
    if arr.shape != (b,) or arr.dtype.kind not in "iu":
        raise ValueError(f"{case['name']}: malformed batch_used array")
    in_scale = expected_ids[0] < int(case.get("scale_paths", 0))
    max_batch = 1 if in_scale else min(b, int(case["batch"]))
    if np.any((arr < 1) | (arr > max_batch)):
        raise ArithmeticError(
            f"{case['name']}: batch_used outside permitted range [1, {max_batch}]"
        )
    idx = 0
    while idx < b:
        step = int(arr[idx])
        if idx + step > b or not np.all(arr[idx : idx + step] == step):
            raise ArithmeticError(f"{case['name']}: inconsistent batch_used partition")
        idx += step


def validate_block(
    block,
    case,
    expected_ids,
    ref,
    *,
    require_witnesses=True,
    expected_study=None,
    expected_version=None,
    known_sessions=None,
):
    """Check block schema, sketch IDs, study/version/session ownership, shapes, and basic bounds."""
    expected_ids = np.asarray(expected_ids, dtype=np.int64)
    b = len(expected_ids)
    m = int(case["m"])

    required = CORE_BLOCK_FIELDS + (FULL_WITNESS_FIELDS if require_witnesses else ())
    missing = [k for k in required if k not in block]
    if missing:
        raise ValueError(f"{case['name']}: block missing required fields {missing}")

    ids = np.asarray(block["id"])
    if ids.dtype.kind not in "iu" or not np.array_equal(ids, expected_ids):
        raise ValueError(f"{case['name']}: sketch ID mismatch against planned slice")
    if np.any(block["failed"]):
        raise ValueError(f"{case['name']}: block contains failed sketch flag")

    if require_witnesses or "case" in block:
        if "case" not in block or block["case"].shape != (b,) or not np.all(block["case"] == case["name"]):
            raise ValueError(f"{case['name']}: block case ownership mismatch")
    if expected_study is not None:
        if "study" not in block or block["study"].shape != (b,) or not np.all(block["study"] == expected_study):
            raise ValueError(f"{case['name']}: block study ownership mismatch (expected {expected_study!r})")
    if expected_version is not None:
        if (
            "compute_version" not in block
            or block["compute_version"].shape != (b,)
            or not np.all(block["compute_version"] == expected_version)
        ):
            raise ValueError(
                f"{case['name']}: block compute_version mismatch (expected {expected_version!r})"
            )
    if known_sessions is not None:
        if "session" not in block or block["session"].shape != (b,):
            raise ValueError(f"{case['name']}: block missing session field")
        for s_id in map(str, np.unique(block["session"])):
            if s_id not in known_sessions:
                raise ValueError(f"{case['name']}: block references unrecorded session {s_id!r}")

    for k, v in block.items():
        if v.shape[0] != b or (v.dtype.kind not in "SU" and not np.isfinite(v).all()):
            raise ValueError(f"{case['name']}: malformed or nonfinite array {k!r}")

    w_cnt = len(cert.OFFSETS)
    if (
        block["endpoints"].shape != (b, len(POLICIES), len(MODELS), len(METHODS), 2)
        or block["bound"].shape != (b, len(POLICIES))
        or block["selected_witness"].shape != (b,)
        or np.any((block["selected_witness"] < 0) | (block["selected_witness"] >= w_cnt))
    ):
        raise ValueError(f"{case['name']}: unexpected endpoint or bound tensor shape")

    if require_witnesses:
        if (
            block["quantiles"].shape != (b, len(MODELS))
            or block["candidate_bounds"].shape != (b, w_cnt)
            or block["witness_shift"].shape != (b, w_cnt)
            or block["f_lower"].shape != (b, w_cnt)
            or block["d_upper"].shape != (b, w_cnt)
            or block["z"].shape != (b, m)
            or block["q"].shape != (b, m)
            or block["delta"].shape != (b, m)
            or block["K"].shape != (b, m, m)
            or block["C"].shape != (b, m, m)
            or block["J"].shape != (b, m, m)
            or block["H"].shape != (b, w_cnt, m, m)
            or block["gram_error"].shape != (b, 3)
        ):
            raise ValueError(f"{case['name']}: unexpected Gram, moment, or witness factor shape")
        if not (_is_hex_digest_array(block["g_sha256"], b) and _is_hex_digest_array(block["y_sha256"], b)):
            raise ValueError(f"{case['name']}: invalid SHA-256 probe or image digest array")

    if (
        np.any(block["bound"] < 0)
        or np.any(block["bound"] > ref[1])
        or np.any(block["bound"][:, 1] < block["bound"][:, 0])
        or np.any(block["dy"] < 0)
    ):
        raise ArithmeticError(f"{case['name']}: certified lower-bound range invariant failed")
    if "dg" in block and np.any(block["dg"] != 0):
        raise ArithmeticError(f"{case['name']}: unexpected nonzero dg in paired block")
    if "batch_used" in block:
        _validate_batch_partition(block["batch_used"], case, expected_ids)

    if not np.array_equal(block["endpoints"][:, 0, :, 0], block["endpoints"][:, 1, :, 0]):
        raise ArithmeticError(f"{case['name']}: raw endpoints differ across witness policies")
    t = block["trace"][:, None, None, None]
    e = block["endpoints"]
    if np.any(e[..., 0] > t) or np.any(t > e[..., 1]):
        raise ArithmeticError(f"{case['name']}: interval fails to retain point estimate")

    sweep_limit = int(case.get("sweep_paths", 0))
    in_sweep = expected_ids < sweep_limit
    if in_sweep.any():
        if not in_sweep.all():
            raise ValueError(f"{case['name']}: sensitivity sweep straddles block boundary")
        if require_witnesses or "sweep_bound" in block:
            for skey in ("sweep_bound", "sweep_shift", "sweep_s") + (("sweep_H",) if require_witnesses else ()):
                if skey not in block:
                    raise ValueError(f"{case['name']}: missing {skey!r} in sensitivity sweep block")
            if (
                block["sweep_bound"].shape != (b, len(SWEEP_OFFSETS), len(BUDGET_MULTIPLIERS))
                or block["sweep_shift"].shape != (b, len(SWEEP_OFFSETS))
                or (require_witnesses and block["sweep_H"].shape != (b, len(SWEEP_OFFSETS) - w_cnt, m, m))
            ):
                raise ValueError(f"{case['name']}: unexpected sensitivity sweep shape")
    elif "sweep_bound" in block or "sweep_H" in block:
        raise ValueError(f"{case['name']}: unexpected sensitivity sweep fields outside sweep_paths")

    scale_limit = int(case.get("scale_paths", 0))
    in_scale = expected_ids < scale_limit
    if in_scale.any():
        if not in_scale.all():
            raise ValueError(f"{case['name']}: scale-timing slice straddles block boundary")
        if require_witnesses:
            for tkey in ("batch_used", "input_s", "export_s", "compute_io_s"):
                if tkey not in block:
                    raise ValueError(f"{case['name']}: missing {tkey!r} in scale-timing block")


def load_block_file(
    path,
    case,
    expected_ids,
    ref,
    *,
    allow_legacy=False,
    require_witnesses=True,
    expected_study=None,
    expected_version=None,
    known_sessions=None,
):
    """Load and validate one block NPZ file, or return None if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"damaged checkpoint file {path}: {exc}") from exc
    block = normalize_arrays(raw) if allow_legacy else raw
    validate_block(
        block,
        case,
        expected_ids,
        ref,
        require_witnesses=require_witnesses,
        expected_study=expected_study,
        expected_version=expected_version,
        known_sessions=known_sessions,
    )
    return block


@dataclass
class CaseRecord:
    """Concatenated view of all paired sketches for one completed operator configuration."""

    config: dict
    arrays: dict

    @property
    def reference(self):
        return tuple(self.config["ref"])

    def interval(self, policy, model, method):
        axes = (POLICIES.index(policy), MODELS.index(model), METHODS.index(method))
        return self.arrays["endpoints"][(slice(None), *axes)]

    def bound(self, policy):
        return self.arrays["bound"][:, POLICIES.index(policy)]

    def hits(self, interval):
        low, high = self.reference
        left, right = interval.T
        hit = (left <= low) & (high <= right)
        if not (hit | (right < low) | (left > high)).all():
            raise ArithmeticError("ambiguous hit classification within reference trace enclosure")
        return hit

    def recoveries(self, policy="three", model="rational", method="expand"):
        raw = self.interval(policy, model, "raw")
        repaired = self.interval(policy, model, method)
        flag = raw[:, 1] < self.bound(policy)
        recovered = self.hits(repaired) & ~self.hits(raw)
        return flag, recovered


def build_case_record(config, blocks, *, allow_legacy=False):
    """Concatenate validated blocks for one complete configuration."""
    if not blocks:
        raise ValueError(f"no blocks supplied for {config['name']}")
    norm = [normalize_arrays(b) if allow_legacy else b for b in blocks]
    common_keys = set(norm[0].keys())
    for b in norm[1:]:
        common_keys &= set(b.keys())
    arrays = {key: np.concatenate([b[key] for b in norm], axis=0) for key in sorted(common_keys)}
    if not np.array_equal(arrays["id"], np.arange(config["paths"], dtype=np.int64)):
        raise ValueError(f"missing, duplicate, or out-of-order sketch IDs for {config['name']}")
    return CaseRecord(config, arrays)


@dataclass(frozen=True)
class StudyInventory:
    plan: dict
    directory: Path
    study_id: str
    is_legacy: bool
    case_blocks: dict
    case_records: dict
    counts: dict
    block_count: int
    expected_blocks: int
    completed: int
    expected: int
    complete: bool
    used_sessions: tuple = ()
    present_slices: frozenset = frozenset()


def collect_study_blocks(
    plan,
    study_dir,
    *,
    allow_legacy=False,
    require_witnesses=True,
    require_complete=False,
    expected_study=None,
    expected_version=None,
    known_sessions=None,
    summary_only=False,
):
    """Enumerate planned blocks once, ignore matching interrupted .tmp files, and validate blocks."""
    study_dir = Path(study_dir)
    planned_rel = {rel_path for c in plan["cases"] for rel_path, _ in block_slices(c)}
    blocks_root = study_dir / "blocks"
    if blocks_root.exists():
        unexpected = []
        for p in blocks_root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(study_dir).as_posix()
            if rel in planned_rel or is_planned_block_temp(p, study_dir, planned_rel):
                continue
            unexpected.append(rel)
        if unexpected:
            raise ValueError(f"unexpected file(s) under {blocks_root}: {sorted(unexpected)[:5]}")

    case_blocks = {}
    case_records = {}
    counts = {}
    block_count = 0
    expected_blocks = len(planned_rel)
    used_sessions = set()
    present_slices = set()

    for c in plan["cases"]:
        blocks = []
        missing_slices = []
        for rel_path, ids in block_slices(c):
            b = load_block_file(
                study_dir / rel_path,
                c,
                ids,
                c["ref"],
                allow_legacy=allow_legacy,
                require_witnesses=require_witnesses,
                expected_study=expected_study,
                expected_version=expected_version,
                known_sessions=known_sessions,
            )
            if b is None:
                missing_slices.append(rel_path)
            else:
                present_slices.add(rel_path)
                block_count += 1
                if "session" in b:
                    used_sessions.update(map(str, np.unique(b["session"])))
                if summary_only:
                    b = {k: v for k, v in b.items() if k not in SUMMARY_DROP_KEYS}
                blocks.append(b)
        if require_complete and missing_slices:
            raise ValueError(
                f"incomplete study in {study_dir}: missing {len(missing_slices)} block(s) for {c['name']}"
            )
        n_done = sum(len(b["id"]) for b in blocks)
        counts[c["name"]] = n_done
        if blocks:
            ids_cat = np.concatenate([b["id"] for b in blocks])
            if len(np.unique(ids_cat)) != len(ids_cat):
                raise ValueError(f"duplicate sketch IDs across blocks in {c['name']}")
            case_blocks[c["name"]] = blocks
            if n_done == c["paths"]:
                case_records[c["name"]] = build_case_record(c, blocks, allow_legacy=allow_legacy)

    completed = sum(counts.values())
    expected = sum(int(c["paths"]) for c in plan["cases"])
    complete = all(counts[c["name"]] == c["paths"] for c in plan["cases"])
    if require_complete and not complete:
        raise ValueError(f"study in {study_dir} is incomplete ({completed}/{expected} sketches)")
    return StudyInventory(
        plan=plan,
        directory=study_dir,
        study_id=expected_study or "",
        is_legacy=allow_legacy and not require_witnesses,
        case_blocks=case_blocks,
        case_records=case_records,
        counts=counts,
        block_count=block_count,
        expected_blocks=expected_blocks,
        completed=completed,
        expected=expected,
        complete=complete,
        used_sessions=tuple(sorted(used_sessions)),
        present_slices=frozenset(present_slices),
    )


def validate_plan_against_design(plan, plan_bytes, *, is_legacy=False):
    """Verify plan.json digest, design parameters, dataset hashes, and reference enclosures."""
    profile = plan.get("profile")
    study_id = f"{profile}-{hashlib.sha256(plan_bytes).hexdigest()[:16]}"
    template = design.study_plan(profile)

    if is_legacy:
        if plan.get("seed") != template["seed"]:
            raise ValueError("historical plan seed mismatch")
    else:
        if "compute_version" not in plan:
            raise ValueError("new study plan.json is missing compute_version")
        for key, expected_val in template.items():
            if key != "cases" and plan.get(key) != expected_val:
                raise ValueError(f"plan.json field {key!r} differs from design template")

    stripped = [{k: v for k, v in c.items() if k not in ("ref", "factor_sha256")} for c in plan["cases"]]
    if stripped != template["cases"]:
        raise ValueError("plan.json case specifications differ from design template")

    with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as z:
        features = z["features"]
    for c in plan["cases"]:
        if "factor_sha256" in c and design.factor_hash(c, features) != c["factor_sha256"]:
            raise ValueError(f"operator factor_sha256 mismatch for {c['name']}")
        if list(design.operator_module(c).truth(c, features)) != c.get("ref"):
            raise ValueError(f"reference trace enclosure mismatch for {c['name']}")
    return study_id


def inspect_study_directory(
    study_dir=None,
    *,
    allow_legacy=True,
    require_complete=False,
    require_status=False,
    check_status_counts=True,
    expected_version=None,
    summary_only=False,
):
    """Validate study plan, environment, session signatures, and planned checkpoint blocks."""
    plan, directory = read_study_plan(study_dir, allow_legacy=allow_legacy)
    directory = directory.resolve()
    plan_bytes = (directory / "plan.json").read_bytes()
    is_legacy = "strategies" in plan and "policies" not in plan
    study_id = validate_plan_against_design(plan, plan_bytes, is_legacy=is_legacy)

    if require_status and (directory / ".exporting.json").exists():
        raise ValueError(f"unfinished CSV export in {directory}; re-run run_study.py to commit status.json")

    status_path = directory / "status.json"
    status = None
    if status_path.is_file():
        status = json.loads(status_path.read_bytes())
        if status.get("study") != study_id or status.get("profile") != plan.get("profile"):
            raise ValueError(
                f"plan/status study ID mismatch: status has {status.get('study')!r}, expected {study_id!r}"
            )
        if not is_legacy and "tables" in status:
            tables = status["tables"]
            if not isinstance(tables, list) or any(t not in _RESERVED_SUMMARY_TABLES for t in tables):
                raise ValueError(f"invalid table list in {status_path}")
    elif require_status or is_legacy:
        raise FileNotFoundError(f"missing status.json in {directory}")

    if is_legacy:
        inv = collect_study_blocks(
            plan,
            directory,
            allow_legacy=True,
            require_witnesses=False,
            require_complete=require_complete,
            expected_study=None,
            summary_only=summary_only,
        )
        return inv, status, None

    comp_ver = plan["compute_version"]
    if expected_version is not None and comp_ver != expected_version:
        raise ValueError(
            f"plan compute_version {comp_ver!r} does not match active code {expected_version!r}"
        )
    if status is not None and status.get("compute_version") != comp_ver:
        raise ValueError("mismatched compute_version between plan.json and status.json")

    env_path = directory / "environment.json"
    if not env_path.is_file():
        raise FileNotFoundError(f"missing environment.json in {directory}")
    env_doc = json.loads(env_path.read_bytes())
    initial = env_doc.get("initial")
    if (
        not isinstance(initial, dict)
        or env_doc.get("study") != study_id
        or env_doc.get("compute_version") != comp_ver
    ):
        raise ValueError(f"invalid or mismatched environment.json in {directory}")

    known_sessions = {s["session"]: s for s in env_doc.get("sessions", []) if isinstance(s, dict) and "session" in s}
    if not known_sessions:
        raise ValueError(f"no valid sessions recorded in {env_path}")
    init_sig = timing_signature(initial)

    inv = collect_study_blocks(
        plan,
        directory,
        allow_legacy=False,
        require_witnesses=True,
        require_complete=require_complete,
        expected_study=study_id,
        expected_version=comp_ver,
        known_sessions=known_sessions,
        summary_only=summary_only,
    )
    for s_id in inv.used_sessions:
        if timing_signature(known_sessions[s_id]) != init_sig:
            raise ValueError(
                f"session {s_id!r} changed hardware, platform, library, or BLAS thread settings"
            )

    if status is not None and check_status_counts:
        if (
            status.get("counts") != inv.counts
            or status.get("completed") != inv.completed
            or status.get("expected") != inv.expected
            or status.get("complete") != inv.complete
            or ("blocks_completed" in status and status["blocks_completed"] != inv.block_count)
            or ("blocks_expected" in status and status["blocks_expected"] != inv.expected_blocks)
            or ("sessions" in status and list(inv.used_sessions) != status["sessions"])
        ):
            raise ValueError(
                f"status.json does not match blocks on disk in {directory} "
                f"(status={status.get('completed')}/{status.get('expected')}, "
                f"complete={status.get('complete')}; measured={inv.completed}/{inv.expected}, "
                f"complete={inv.complete})"
            )
    return inv, status, env_doc


def read_case_blocks(case, study_dir=None, *, allow_legacy=True):
    """Read all planned blocks for a single configuration (raising if any block is missing)."""
    base = Path(study_dir) if study_dir is not None and (Path(study_dir) / "blocks").is_dir() else None
    if base is None:
        plan, directory = read_study_plan(study_dir, allow_legacy=allow_legacy)
        is_leg = "strategies" in plan and "policies" not in plan
    else:
        directory = base
        is_leg = allow_legacy
    blocks = []
    for rel_path, ids in block_slices(case):
        path = directory / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"missing block file {path}")
        if "ref" in case:
            b = load_block_file(
                path,
                case,
                ids,
                case["ref"],
                allow_legacy=is_leg,
                require_witnesses=not is_leg,
            )
        else:
            with np.load(path, allow_pickle=False) as data:
                raw = {k: data[k] for k in data.files}
            b = normalize_arrays(raw) if is_leg else raw
        blocks.append(b)
    return blocks
