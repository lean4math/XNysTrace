"""Paired study configurations and deterministic Gaussian probe streams (Section 6.2, Appendix H)."""

import hashlib

import numpy as np

from xnystrace.certificates import OFFSETS
from .operators import OPERATORS, grid, wine

POLICIES = ("single", "three")
MODELS = ("native", "student", "marginal", "leading", "rational")
METHODS = ("raw", "cut", "move", "expand")

SWEEP_OFFSETS = tuple(OFFSETS) + (1.0e-7, 1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 3.0e-4, 1.0e-3)
BUDGET_MULTIPLIERS = (1, 16, 256, 4096)

SEEDS = {
    "FULL": 2026122093,
    "QUICK": 2026122092,
    "SMOKE": 2026122091,
    "PILOT": 2026122090,
}


def operator_module(case):
    return OPERATORS[case["kind"]]


def study_plan(profile):
    """Build the 26-case FULL study design or one of the smaller test profiles."""
    if profile not in SEEDS:
        raise ValueError(f"unknown study profile {profile!r}; choose from {tuple(SEEDS)}")
    main = profile == "FULL"
    pilot = profile == "PILOT"
    brief = profile in ("QUICK", "SMOKE")
    cases = []

    def add(name, kind, n, m, stream, paths, batch, block, **kw):
        if pilot:
            paths = {"wine": 128, "ridge": 128, "digits": 64, "pde": 4, "grid": 4}[kind]
            batch = 8 if kind in ("wine", "ridge") else 2
            block = paths
        elif brief:
            paths, batch, block = 6, 3, 3
        sweep_paths = min(paths, 256) if main else paths
        scale_paths = (
            (min(paths, 64) if main else min(paths, block)) if kind in ("grid", "pde") else 0
        )
        if sweep_paths % block or scale_paths % block:
            raise ValueError("sensitivity and timing subsets must align with block boundaries")
        cases.append(
            dict(
                name=name,
                kind=kind,
                n=n,
                m=m,
                stream=stream,
                paths=paths,
                batch=batch,
                block=block,
                sweep_paths=sweep_paths,
                scale_paths=scale_paths,
                **kw,
            )
        )

    N_wine = 256 if profile == "SMOKE" else 4898
    for m, bits in [(11, 30)] if brief else [(10, 30), (11, 30), (12, 30), (11, 20)]:
        add(f"wine_m{m}_b{bits}", "wine", N_wine, m, 100 + m, 4096, 32, 128, nugget_bits=bits)
    for p in [4, 11] if brief else [4, 6, 11]:
        add(f"ridge_e{p}", "ridge", N_wine, 11, 211, 4096, 32, 128, nugget_bits=30, tol=10.0**-p)
    for m in [8] if brief else [8, 16]:
        for sigma in [64] if brief else [16, 64, 128]:
            add(
                f"digits_m{m}_sd{sigma}",
                "digits",
                256 if profile == "SMOKE" else 1797,
                m,
                710 + m,
                2048,
                32,
                128,
                sigma=sigma,
                nugget_bits=30,
            )
    for s in [256, 512] if main else [32] if profile == "SMOKE" else [128] if brief else [64, 256]:
        for w in [25] if brief else [25, 45]:
            add(
                f"grid_s{s}_w{w}",
                "grid",
                s * s,
                16,
                3000 + s,
                1024,
                8 if s <= 256 else 4,
                64,
                side=s,
                width=w / 100,
                nugget_bits=32,
            )
    for s in [256, 512] if main else [16] if profile == "SMOKE" else [64] if brief else [32, 64]:
        for p in [6, 11] if s == 512 or brief else [6, 9, 11]:
            add(
                f"pde_s{s}_e{p}",
                "pde",
                s * s,
                16,
                4000 + s,
                512,
                8 if s == 256 else 2,
                32 if s == 256 else 16,
                side=s,
                tol=10.0**-p,
            )
    if main:
        s = 1024
        for w in [25, 45]:
            add(
                f"grid_s{s}_w{w}",
                "grid",
                s * s,
                16,
                3000 + s,
                64,
                1,
                8,
                side=s,
                width=w / 100,
                nugget_bits=32,
            )
        for p in [6, 11]:
            add(f"pde_s{s}_e{p}", "pde", s * s, 16, 4000 + s, 64, 1, 8, side=s, tol=10.0**-p)

    return dict(
        version="2.0",
        profile=profile,
        alpha=0.05,
        sweep_delta=list(SWEEP_OFFSETS),
        budget_inflation=list(BUDGET_MULTIPLIERS),
        seed=SEEDS[profile],
        cases=cases,
    )


def generate_probes(case, seed, ids):
    """Draw independent PCG64DXSM Gaussian sketches keyed by (seed, family_stream, sketch_id)."""
    g = np.empty((len(ids), case["n"], case["m"]), np.float64)
    for i, j in enumerate(ids):
        stream = np.random.SeedSequence([seed, case["stream"], int(j)])
        np.random.Generator(np.random.PCG64DXSM(stream)).standard_normal(g.shape[1:], out=g[i])
    return g


def array_sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def factor_hash(case, features):
    if case["kind"] == "digits":
        return array_sha256(operator_module(case).factor(case))
    if case["kind"] == "grid":
        return array_sha256(grid.grid_factor(case["side"], case["width"])[0])
    if case["kind"] in ("wine", "ridge"):
        return array_sha256(wine.wine_factors(case["n"], features, case["nugget_bits"])[0])
    return "dirichlet_65over16"


def block_slices(case):
    """Yield (relative_npz_path, sketch_ids) pairs for one case."""
    for start in range(0, case["paths"], case["block"]):
        stop = min(start + case["block"], case["paths"])
        yield f"blocks/{case['name']}/{start:06d}.npz", np.arange(start, stop, dtype=np.int64)

