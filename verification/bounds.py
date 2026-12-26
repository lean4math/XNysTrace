"""Exact rational probability lower bounds for Theorem 3 and Corollary 2 (Appendices E and F)."""

import argparse
import csv
from fractions import Fraction as Q
from itertools import accumulate
from math import ceil, comb, factorial, floor
import sys

PI_LO, PI_HI = Q("3.141592"), Q("3.141593")
THETA_0 = Q("0.000225")
Z_UP = Q("1.96")
C16_LO = Q("0.984506")
KAPPA_UP = Q("1.51958")
C16_ENV = (1 + 15 * Q(4085, 4 * 4082)) / 8
T_BASE, T_BAND = Q("0.2478679"), Q("0.232")
A_BAND = Q("0.96")


def inward(x, places):
    """Round an exact rational downward to 10^-places."""
    q = 10**places
    return Q(floor(x * q), q)


def outward(x, places):
    """Round an exact rational upward to 10^-places."""
    q = 10**places
    return Q(ceil(x * q), q)


def show(x, places=10):
    full = x * 10**places
    if full.denominator != 1 or full < 0:
        raise ValueError(f"value {x} is not an exact nonnegative multiple of 10^-{places}")
    whole, part = divmod(full.numerator, 10**places)
    return f"{whole}.{part:0{places}d}"


def _gamma_half(q):
    """Evaluate Gamma(q/2) with the sqrt(pi) factor omitted for odd integers q > 0."""
    if q <= 0:
        raise ValueError("q must be positive")
    return Q(1) if q <= 2 else Q(q - 2, 2) * _gamma_half(q - 2)


def _ball_density_constant(j, k, upper):
    """Bound d_{j,k} = Gamma(j/2) / (pi^{k/2} Gamma((j-k)/2)) via directed pi enclosures."""
    power = (j % 2 - k - (j - k) % 2) // 2
    if power > 0:
        raise ValueError("unexpected positive power of pi")
    return _gamma_half(j) / _gamma_half(j - k) * (PI_LO if upper else PI_HI) ** power


def projector_bounds():
    """Verify rational constant enclosures (Appendix E.3) and return Theorem 3(a) lower bounds."""
    for y, deg, sign in [(PI_LO, 19, 1), (PI_HI, 21, -1)]:
        poly = sum((-1) ** (j // 2) * y**j / factorial(j) for j in range(1, deg + 1, 2))
        if not (sign * poly > 0):
            raise ArithmeticError("pi enclosure check failed")

    area = sum(
        (-1) ** j * Z_UP ** (2 * j + 1) / 2**j / factorial(j) / (2 * j + 1) for j in range(12)
    )
    if not (area > 0 and area**2 > 2 * PI_HI * Q(19, 40) ** 2):
        raise ArithmeticError("normal quantile Taylor bound failed")
    if not (C16_ENV < Q("0.5941")):
        raise ArithmeticError("variance envelope constant check failed")
    if not (C16_LO**2 < PI_LO / 8 * (_gamma_half(17) / _gamma_half(16)) ** 2):
        raise ArithmeticError("C_16 lower bound check failed")
    if not (_ball_density_constant(16, 1, True) < KAPPA_UP):
        raise ArithmeticError("kappa_16 upper bound check failed")

    for a, t, c in [
        (Q(1), T_BASE, C16_ENV),
        (A_BAND, T_BAND, C16_ENV),
        (Q(1), Q(".2742209"), Q(1, 2)),
    ]:
        if not (a > t and (a - t) ** 2 > Z_UP**2 * c * t):
            raise ArithmeticError("envelope root enclosure check failed")

    beta0 = T_BASE * Q(4063, 4081)
    zeta0 = Q(1, 8)
    finite = C16_LO * (zeta0 - Q(31, 96) * zeta0**3) - Q(15, 16) * zeta0**2 / beta0
    t_inf = Q(".2742209")
    asymptotic = t_inf / 4 - t_inf**3 / 24
    if not (finite > Q(".06308274") and asymptotic > Q(".067696")):
        raise ArithmeticError("Theorem 3(a) rational bound check failed")
    return finite, asymptotic


def bonferroni(j, v, kmax):
    """Directed Bonferroni bounds on B_16(v) (lower, kmax=7) and B_15(v) (upper, kmax=6) (Eqs. F.7-F.8)."""
    if (j, kmax) not in ((16, 7), (15, 6)):
        raise ValueError("unsupported Bonferroni truncation order")
    ans = Q(1)
    for k in range(1, kmax + 1):
        r = Q(j - k - 2, 2)
        upper = (kmax - k) % 2 == 0
        e1 = r * k * v**2 / 3
        e2 = r * (r - 1) / 2 * k * (Q(1, 5) + (k - 1) * Q(1, 9)) * v**4
        weight = (1 - e1 + e2 if r >= 2 else Q(1)) if upper else (1 - e1)
        if not (weight > 0 and k * v**2 < 1):
            raise ArithmeticError("cube Taylor bound outside valid domain")
        ans += (-2 * v) ** k * comb(j, k) * weight * _ball_density_constant(j, k, upper)
    if not (0 < ans <= 1):
        raise ArithmeticError("Bonferroni probability bound outside (0, 1]")
    return ans


def angular_integral(v, xi):
    """Upper-bound the angular integral in Eq. (F.3) across 80 quadratic chord subintervals (Eq. F.6)."""
    a = xi / 16 + THETA_0

    def integrand_majorant(s):
        # Closed-form Jacobi continued fraction for Phi_a(s^2) in the orthonormal basis of chi^2_3 (App. F.2).
        u = s * s
        d = 11 + 8 * THETA_0
        for idx in (1, 0):
            d = 3 + 4 * idx + 8 * THETA_0 - u * (2 * idx + 2) * (2 * idx + 3) / (a + u * d)
            if d <= 0:
                raise ArithmeticError("nonpositive Schur pivot in Phi_a")
        return (1 - u) ** 5 * a * d / (a + u * d)

    nodes = [v + (1 - v) * Q(idx, 80) ** 2 for idx in range(81)]
    vals = [integrand_majorant(s) for s in nodes]
    total = Q(0)
    for s_lo, s_hi, f_lo, f_hi in zip(nodes, nodes[1:], vals, vals[1:]):
        # Exact integration of the chord in u = s^2 yields Eq. (F.6).
        chord = (s_hi - s_lo) * ((2 * s_hi + s_lo) * f_lo + (s_hi + 2 * s_lo) * f_hi) / (
            3 * (s_hi + s_lo)
        )
        total += outward(chord, 14)
    return total


def weak_tail_bins(threshold):
    """Evaluate the eight disjoint singular-value bin contributions in Appendix F.4."""
    beta = threshold * Q(4063, 4081)
    rows = []
    for i in range(8):
        z_lo, z_hi = i * Q(".03"), (i + 1) * Q(".03")
        v = Q(".003") + Q(".00072") * i * (i + 1)
        xi = (z_hi * z_hi + z_hi * z_lo + z_lo * z_lo) / 3
        prob_lb = bonferroni(16, v, 7) * (1 - Q(31, 32) * xi)
        moment_ub = 2 * KAPPA_UP * bonferroni(15, v, 6) * angular_integral(v, xi) / beta
        rows.append(inward(C16_LO * (z_hi - z_lo) * max(prob_lb - moment_ub, Q(0)), 10))
    return rows


def verify_all_bounds(csv_output=False):
    """Verify Theorem 3(a), Theorem 3(b), and Corollary 2 rational enclosures."""
    finite, asymptotic = projector_bounds()
    bins_equal = weak_tail_bins(T_BASE)
    bins_band = weak_tail_bins(T_BAND)
    sum_equal = sum(bins_equal)
    sum_band = sum(bins_band)
    if sum_equal != Q("0.0544602843") or sum_band != Q("0.0504110117"):
        raise ArithmeticError(f"unexpected weak-tail totals: {sum_equal}, {sum_band}")

    if csv_output:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["bin", "zeta_lo", "zeta_hi", "v_i", "equal_head_t1", "unequal_head_t2", "cum_t1", "cum_t2"])
        for i, (b1, b2, c1, c2) in enumerate(
            zip(bins_equal, bins_band, accumulate(bins_equal), accumulate(bins_band))
        ):
            v = Q(".003") + Q(".00072") * i * (i + 1)
            writer.writerow([
                i,
                show(i * Q(".03"), 2),
                show((i + 1) * Q(".03"), 2),
                show(v, 5),
                show(b1, 10),
                show(b2, 10),
                show(c1, 10),
                show(c2, 10),
            ])
    else:
        print(
            f"Theorem 3(a) projector miss bounds : finite > {show(inward(finite, 8), 8)}, "
            f"asymptotic > {show(inward(asymptotic, 8), 8)}"
        )
        print(f"Theorem 3(b) weak-tail miss bound  : P(u < tau) >= {show(sum_equal, 10)} > 0.05446")
        print(f"Corollary 2  4%-band miss bound    : P(u < tau) >= {show(sum_band, 10)} > 0.05040")
    return dict(finite=finite, asymptotic=asymptotic, bins_equal=bins_equal, bins_band=bins_band)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", action="store_true", help="Print the 8-bin Appendix F.4 table as CSV.")
    verify_all_bounds(parser.parse_args().csv)
