"""Route (L1), curvature: how far the exact calibration curves of the Table 3
configurations depart from the alpha = 1 curve, and the sample size needed to
see the departure in a binned calibration curve.

Under theta_hat = alpha * theta* + eps with theta* ~ N(0, s^2), eps ~ N(0, tau^2)
(mu = delta = 0), the posterior is theta* | theta_hat ~ N(beta * theta_hat, v^2) with
V = alpha^2 s^2 + tau^2, beta = alpha s^2 / V, v^2 = s^2 tau^2 / V.
The exact curve E[sigma(theta*) | theta_hat] is computed by Gauss--Hermite
quadrature (80 nodes). The four configurations share V and the Platt slope
(Table 3), so the probit approximation makes their curves identical; only the
curvature of the exact curves can separate them.

Yardstick: a calibration set of N = 5,000 split into 20 equal bins has a
binomial standard error of at most sqrt(0.25 / 250) ~= 0.0316 per bin
(the paper uses the rounded value 0.0316). The sample
size at which the maximum difference reaches k standard errors is
N * (k * 0.0316 / max_diff)^2.

Run::

    python calibration/src/l1_curvature_check.py
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit

from scipy.optimize import brentq

N_CAL, N_BINS = 5_000, 20
X, W = hermgauss(80)


def probit_slope(alpha: float, s2: float, tau2: float) -> float:
    """Platt slope of the probit-approximated curve: beta / sqrt(1 + pi v^2 / 8)."""
    V = alpha ** 2 * s2 + tau2
    return (alpha * s2 / V) / np.sqrt(1 + np.pi * (s2 * tau2 / V) / 8)


def matched_config(alpha: float, V: float, a: float) -> tuple[float, float, float]:
    """(alpha, s^2, tau^2) with Var(theta_hat) = V and probit Platt slope = a (Table 3)."""
    f = lambda s2: probit_slope(alpha, s2, V - alpha ** 2 * s2) - a  # noqa: E731
    s2 = brentq(f, 1e-6, V / alpha ** 2 - 1e-9)
    return alpha, s2, V - alpha ** 2 * s2


# Table 3: the alpha = 1 configuration (s^2 = 2, tau^2 = 1) and three others with the
# same V and the same slope (s^2 = 2.681 / 4.000 / 7.393 after rounding).
_V, _A = 3.0, probit_slope(1.0, 2.0, 1.0)
CONFIGS = [matched_config(al, _V, _A) for al in (1.0, 0.8, 0.6, 0.4)]


def exact_curve(theta_hat: np.ndarray, alpha: float, s2: float, tau2: float) -> np.ndarray:
    V = alpha ** 2 * s2 + tau2
    m = (alpha * s2 / V) * theta_hat
    v = np.sqrt(s2 * tau2 / V)
    z = m[:, None] + np.sqrt(2.0) * v * X[None, :]
    return (expit(z) @ W) / np.sqrt(np.pi)


def main() -> None:
    V = CONFIGS[0][0] ** 2 * CONFIGS[0][1] + CONFIGS[0][2]
    # Wide enough that the maximum has converged (it no longer changes beyond |theta_hat| ~ 6).
    grid = np.linspace(-4 * np.sqrt(V), 4 * np.sqrt(V), 4001)
    base = exact_curve(grid, *CONFIGS[0])
    se = round(float(np.sqrt(0.25 / (N_CAL / N_BINS))), 4)   # 0.0316, as in the paper
    print(f"binomial SE per bin (N={N_CAL}, {N_BINS} bins): {se:.4f}")
    print(f"{'alpha':>6} {'max diff':>10} {'SE/diff':>8} {'n_req (1 SE)':>14} {'n_req (3 SE)':>14}")
    for cfg in CONFIGS[1:]:
        d = np.max(np.abs(exact_curve(grid, *cfg) - base))
        n1 = N_CAL * (se / d) ** 2
        print(f"{cfg[0]:6.1f} {d:10.5f} {se / d:8.1f} {n1:14,.0f} {9 * n1:14,.0f}")


if __name__ == "__main__":
    main()
