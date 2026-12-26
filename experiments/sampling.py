"""Bartlett spectral block compression and CSV utilities for zero-shift CPU studies."""

import csv
import io
import os
from pathlib import Path
import uuid

import numpy as np

from .operators.common import BUILD_DIR, results_dir


def tr(a):
    return a.swapaxes(-1, -2)


def diag(a):
    return np.diagonal(a, axis1=-1, axis2=-2)


def block(rows, m, size, rng):
    """Sample an array with the Gram distribution of a (rows x m) standard Gaussian block."""
    if rows < m:
        return rng.standard_normal((size, rows, m))

    # Bartlett factorization: draw strict upper triangle in row order before chi-squared diagonals.
    i, j = np.triu_indices(m, 1)
    g = np.zeros((size, m, m))
    g[:, i, j] = rng.standard_normal((size, len(i)))
    d = np.arange(m)
    g[:, d, d] = np.sqrt(rng.chisquare(rows - d, size=(size, m)))
    return g


def spectral_batch(spectrum, m, size, rng):
    """Sample compressed (G, A G) pairs from a list of (multiplicity, eigenvalue) blocks."""
    probes, products = [], []
    for rows, value in spectrum:
        if rows:
            g = block(rows, m, size, rng)
            probes.append(g)
            products.append(value * g)
    return np.concatenate(probes, axis=1), np.concatenate(products, axis=1)


def projector_batches(n, m, rank, paths, batch, seed):
    """Stream compressed range-and-null blocks for a rank-R orthogonal projector."""
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    for start in range(0, paths, batch):
        size = min(batch, paths - start)
        head = block(rank, m, size, rng)
        tail = block(n - rank, m, size, rng)
        yield (
            np.concatenate((head, tail), axis=1),
            np.concatenate((head, np.zeros_like(tail)), axis=1),
        )


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def atomic_write_bytes(path, payload):
    """Atomically write bytes via a sibling temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:10]}.tmp")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def csv_bytes(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write an empty CSV table")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def write_csv(path, rows):
    """Write rows or a CSV already serialized for a paired study export."""
    atomic_write_bytes(path, rows if isinstance(rows, bytes) else csv_bytes(rows))


def save_rows(
    rows, name, check=False, *, rtol=1e-10, atol=1e-12, legacy_aliases=None, value_aliases=None
):
    """Write rows to build/experiments/<name> and optionally compare against the archived CSV."""
    out_path = BUILD_DIR / "experiments" / name
    write_csv(out_path, rows)
    if not check:
        print(f"Wrote {len(rows)} rows to {out_path}")
        return
    path = results_dir() / name
    saved = read_csv(path)
    if len(rows) != len(saved):
        raise ValueError(f"{name}: expected {len(saved)} rows, got {len(rows)}")
    aliases = legacy_aliases or {}
    val_map = value_aliases or {}
    for i, (row, old) in enumerate(zip(rows, saved, strict=True)):
        mapped = {
            aliases.get(k, k): val_map.get((k, v), v) if isinstance(v, str) else v
            for k, v in row.items()
        }
        if old.keys() != mapped.keys():
            raise ValueError(f"{name} row {i} field mismatch: {set(mapped) ^ set(old)}")
        for key, value in mapped.items():
            if str(value) == old[key]:
                continue
            location = f"{name} row {i} field {key}"
            if isinstance(value, (int, np.integer)):
                np.testing.assert_equal(str(value), old[key], err_msg=location)
                continue
            np.testing.assert_allclose(
                float(value), float(old[key]), rtol=rtol, atol=atol, err_msg=location
            )
    print(f"Wrote {out_path.name} and checked {len(rows)} rows against {path}")
