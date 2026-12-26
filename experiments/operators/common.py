"""Shared device synchronization, Frobenius norm bounds, and outward rounding helpers."""

import os
from pathlib import Path

import numpy as np

from xnystrace.certificates import round_fraction

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CONFIG_DIR = ROOT / "configs"
BUILD_DIR = ROOT / "build"


def results_dir():
    """Return the active results directory, honoring XNYSTRACE_RESULTS when set."""
    return Path(os.environ.get("XNYSTRACE_RESULTS", ROOT / "results")).resolve()


def to_host(x):
    """Transfer a NumPy or CuPy array to host memory."""
    return x.get() if hasattr(x, "get") else np.asarray(x)


def sync_device(xp):
    """Synchronize the active CUDA stream when running on CuPy."""
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def enclose_fraction(value):
    """Return outward-rounded binary64 lower and upper bounds (tau_lo, tau_hi) for an exact rational."""
    return round_fraction(value, -1), round_fraction(value, 1)


def norm_upper(squared_sums, count):
    """Upper binary64 enclosure of Frobenius norms from nonnegative sum-of-squares reductions."""
    if count <= 0 or count > 2**30:
        raise ValueError("reduction length outside supported error model")
    if not np.isfinite(squared_sums).all() or np.any(squared_sums < 0.0):
        raise ArithmeticError("nonfinite or negative squared norm")
    pad = (count + 1) * 2.0**-49
    return np.nextafter(np.sqrt(squared_sums) * (1.0 + pad) + 1.0e-125, np.inf)


def pad_error_radius(x):
    """Round a computed floating-point error bound conservatively upward."""
    if not np.isfinite(x).all() or np.any(x < 0.0):
        raise ArithmeticError("invalid operator error radius")
    return np.nextafter(x * (1.0 + 2.0**-45) + 1.0e-120, np.inf)


def check_batch(g, n, m):
    """Validate a 3D float64 probe batch of shape (batch, n, m)."""
    if (
        g.dtype != np.dtype(np.float64)
        or g.ndim != 3
        or tuple(g.shape[1:]) != (n, m)
        or g.shape[0] < 1
    ):
        raise ValueError(f"expected a batch of float64 arrays with shape (b, {n}, {m})")
