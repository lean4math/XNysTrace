"""Run or resume the paired interval repair study (Section 6.2)."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile",
        choices=["SMOKE", "PILOT", "QUICK", "FULL"],
        help="Study configuration (CPU: SMOKE, PILOT; CUDA GPU: QUICK, FULL).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "build" / "studies",
        help="Parent directory for study checkpoints and summary CSV tables.",
    )
    parser.add_argument(
        "--max-blocks",
        type=int,
        default=0,
        help="Stop after computing this many new blocks (0 runs all remaining blocks).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Package plan, environment, status, blocks, and CSV summaries into a ZIP archive.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional JSON file recording the exact study_dir and exported archive path.",
    )
    args = parser.parse_args(argv)
    if args.max_blocks < 0:
        parser.error("--max-blocks must be nonnegative")

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    if args.profile in {"FULL", "QUICK"}:
        import cupy as xp
    else:
        import numpy as xp

    from experiments import paired

    study = paired.prepare_study(args.profile, xp, args.output)
    print(
        f"Study: {study['study_id']}  |  Version: {study['compute_version']}  |  "
        f"Device: {study['env']['device']}  |  Dir: {study['study_dir']}"
    )
    paired.execute_blocks(study, max_blocks=args.max_blocks)
    status, _, zip_path = paired.summarize_and_export(study, export_zip=args.zip)

    if args.manifest is not None:
        payload = json.dumps(
            {
                "study": study["study_id"],
                "compute_version": study["compute_version"],
                "complete": status["complete"],
                "study_dir": str(study["study_dir"].resolve()),
                "archive": str(zip_path.resolve()) if zip_path is not None else None,
            },
            indent=2,
        ) + "\n"
        paired.atomic_write_bytes(args.manifest, payload.encode("utf-8"))
    return study["study_dir"], zip_path


if __name__ == "__main__":
    main()
