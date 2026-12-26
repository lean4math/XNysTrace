"""Minimal single-sketch example on a diagonal positive semidefinite matrix."""

import numpy as np

from xnystrace import certify_and_repair, estimate


def main():
    # Diagonal matrix diag(8 * I_16, I_112) with exact trace 16 * 8 + 112 = 240.
    G = np.random.default_rng(42).standard_normal((128, 12))
    Y = G.copy()
    Y[:16] *= 8.0

    raw = estimate(G, Y, alpha=0.05)
    out = certify_and_repair(raw, dg=0.0, dy=0.0, policy="three", method="expand")

    print(f"Trace estimate : {raw.trace:.6f}  (exact 240)")
    print(f"Rational var.  : {raw.variance:.6f}")
    print(f"Raw interval   : [{raw.interval[0]:.6f}, {raw.interval[1]:.6f}]")
    print(f"Lower bound B  : {out.bound:.6f}   certified={out.certified}   flag={out.flag}")
    print(f"Expand interval: [{out.interval[0]:.6f}, {out.interval[1]:.6f}]")


if __name__ == "__main__":
    main()
