"""Single-configuration record loader and individual sketch inspection CLI."""

import argparse
import csv
from pathlib import Path
import sys

from experiments.records import (
    CaseRecord,
    LEGACY_ARRAY_KEY_MAP,
    LEGACY_METHOD_TO_CANONICAL,
    LEGACY_MODEL_TO_CANONICAL,
    LEGACY_POLICY_TO_CANONICAL,
    build_case_record,
    collect_study_blocks,
    default_paired_dir,
    inspect_study_directory,
    normalize_arrays,
    read_case_blocks,
    read_study_plan,
)
from .certificates import verify_moments_and_witness_selection

__all__ = [
    "CaseRecord",
    "LEGACY_ARRAY_KEY_MAP",
    "LEGACY_METHOD_TO_CANONICAL",
    "LEGACY_MODEL_TO_CANONICAL",
    "LEGACY_POLICY_TO_CANONICAL",
    "build_case_record",
    "collect_study_blocks",
    "default_paired_dir",
    "inspect_study_directory",
    "load_case",
    "normalize_arrays",
    "read_case_blocks",
    "read_study_plan",
    "trace_sketches",
    "verify_moments_and_witness_selection",
]


def load_case(name, study_dir=None):
    """Load one complete named configuration after validating study ownership and block metadata."""
    inv, _, _ = inspect_study_directory(study_dir, allow_legacy=True, require_complete=False)
    known = {cfg["name"]: cfg for cfg in inv.plan["cases"]}
    if name not in known:
        raise KeyError(f"unknown configuration {name!r}")
    if name not in inv.case_records:
        raise ValueError(
            f"configuration {name!r} is incomplete ({inv.counts.get(name, 0)}/{known[name]['paths']} sketches)"
        )
    return inv.case_records[name]


def trace_sketches(case_record, ids):
    """Extract three-witness Rational raw/expand endpoints and block locations for selected sketch IDs."""
    raw = case_record.interval("three", "rational", "raw")
    expanded = case_record.interval("three", "rational", "expand")
    bound = case_record.bound("three")
    flag, recovered = case_record.recoveries("three", "rational", "expand")
    expanded_hits = case_record.hits(expanded)
    totals = {
        "paths": len(raw),
        "raw_hits": int(case_record.hits(raw).sum()),
        "expanded_hits": int(expanded_hits.sum()),
        "flags": int(flag.sum()),
        "recovered": int(recovered.sum()),
        "recovered_with_flag": int((recovered & flag).sum()),
        "recovered_without_flag": int((recovered & ~flag).sum()),
        "flagged_misses": int((flag & ~expanded_hits).sum()),
    }
    rows = []
    for i in ids:
        if not 0 <= i < len(raw):
            raise ValueError(f"sketch ID {i} out of range 0..{len(raw) - 1}")
        offset = i % case_record.config["block"]
        rows.append(
            {
                "id": i,
                "block": f"{i - offset:06d}.npz",
                "offset": offset,
                "raw_lower": raw[i, 0],
                "raw_upper": raw[i, 1],
                "B": bound[i],
                "expanded_lower": expanded[i, 0],
                "expanded_upper": expanded[i, 1],
                "flag": bool(flag[i]),
                "recovered": bool(recovered[i]),
            }
        )
    return totals, rows


def main():
    parser = argparse.ArgumentParser(description="Inspect individual sketches from a paired study configuration.")
    parser.add_argument("case", nargs="?", default="wine_m11_b30", help="Configuration name.")
    parser.add_argument("--ids", nargs="+", type=int, help="Zero-based sketch IDs to display.")
    parser.add_argument("--paired-dir", type=Path, help="Path to study directory containing plan.json.")
    args = parser.parse_args()
    ids = args.ids or ([1, 43, 206] if args.case == "wine_m11_b30" else [0])
    case_rec = load_case(args.case, args.paired_dir)
    totals, rows = trace_sketches(case_rec, ids)
    print(f"{args.case}  |  three-witness Rational with expand")
    print(f"Reference trace enclosure: [{case_rec.reference[0]}, {case_rec.reference[1]}]")
    print("  ".join(f"{k}={v}" for k, v in totals.items()))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
