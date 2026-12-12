"""The SHAPE loophole -- does a non-Gaussian theta* identify alpha in practice?

Reiersol (1950): the linear errors-in-variables slope is unidentified iff the regressor is
normal. The paper cites only that side. Real code columns with mu != 0 are unbalanced, so
theta* is plausibly skewed -- which OPENS this loophole (while it broke the location one,
see b5c_location_robustness.py). Higher cumulants of theta_hat mix alpha^r kappa_r(theta*)
with kappa_r(eps), so the loophole only opens if eps is assumed Gaussian.

Model (affine deficit, exact logistic link, no probit approximation)::

    theta* ~ SkewNormal standardised to mean mu, variance s^2, shape lambda
    theta_hat = alpha theta* + delta + eps,   eps ~ N(0, tau^2)
    y | theta* ~ Bernoulli(sigmoid(theta*))

Parameters (mu, log s, lambda, alpha, log tau, delta). The likelihood of (theta_hat, y) is
computed on a grid by numerical convolution -- this is the BEST CASE for identification
(fully parametric, family known), so a negative result is conclusive and a positive one is
an upper bound.

Questions fixed before the first run:

  Q1 (strength) Expected Fisher information at the truth -> n needed to tell alpha=0.8 from
     alpha=1 at 1 SE: n_req = [I^{-1}]_{alpha,alpha} / 0.2^2. Shapes lambda in {0 (fixed,
     i.e. Gaussian known -> only the curvature loophole, a check against the paper's
     curvature-channel sample sizes), 2, 5}.
  Q2 (robustness) Truth eps ~ scaled Student t (df 8, 6; real residual excess kurtosis
     +1.6..+3.7), fitted model keeps eps Gaussian. Pseudo-true parameters by minimising
     KL(truth || model) at the population level. Same criterion as b5c_location_robustness.py:
     ROBUST iff |alpha_pseudo - alpha| < 0.1 for alpha in {1.0, 0.8}.

Run from repo root::

    uv run python calibration/src/b6_shape_loophole.py
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

_HERE = pathlib.Path(__file__).resolve().parent
RESULTS = _HERE.parent / "results" / "b6_shape"

CONFIGS = [{"alpha": 1.0, "s_sq": 2.000, "tau_sq": 1.000},
           {"alpha": 0.8, "s_sq": 2.681, "tau_sq": 1.284}]
MU = 0.5
LAMBDAS = (0.0, 2.0, 5.0)
DFS = (None, 8, 6)
TOL = 0.1
SEP = 0.2

T_GRID = np.linspace(-12, 12, 1201)            # theta* grid (standardised offsets added)
H_GRID = np.linspace(-14, 14, 701)            # theta_hat grid
DT, DH = T_GRID[1] - T_GRID[0], H_GRID[1] - H_GRID[0]


def skewnorm_std(lam):
    """Location/scale making SkewNormal(lam) mean 0, variance 1."""
    d = lam / np.sqrt(1 + lam ** 2)
    m = d * np.sqrt(2 / np.pi)
    sd = np.sqrt(1 - m ** 2)
    return m, sd


def theta_density(mu, s, lam):
    m, sd = skewnorm_std(lam)
    # theta* = mu + s * (X - m)/sd,  X ~ SkewNormal(lam)
    x = (T_GRID - mu) / s * sd + m
    return stats.skewnorm.pdf(x, lam) * sd / s


def eps_density(r, tau, df):
    if df is None:
        return stats.norm.pdf(r, scale=tau)
    sc = tau / np.sqrt(df / (df - 2.0))
    return stats.t.pdf(r / sc, df) / sc


def joint(params, df=None):
    """p(theta_hat, y) on H_GRID x {0,1}; returns array (2, len(H_GRID))."""
    mu, log_s, lam, alpha, log_tau, delta = params
    s, tau = np.exp(log_s), np.exp(log_tau)
    ft = theta_density(mu, s, lam) * DT                       # (T,)
    sig = 1.0 / (1.0 + np.exp(-T_GRID))
    K = eps_density(H_GRID[:, None] - alpha * T_GRID[None, :] - delta, tau, df)  # (H, T)
    p1 = K @ (ft * sig)
    p0 = K @ (ft * (1 - sig))
    return np.vstack([p0, p1])


def fisher(params, free):
    """Expected Fisher information over the free parameter indices (finite differences)."""
    base = np.asarray(params, float)
    p = joint(base)
    logp = np.log(np.maximum(p, 1e-300))
    grads = []
    for i in free:
        h = 1e-4 * max(1.0, abs(base[i]))
        up, dn = base.copy(), base.copy()
        up[i] += h
        dn[i] -= h
        grads.append((np.log(np.maximum(joint(up), 1e-300))
                      - np.log(np.maximum(joint(dn), 1e-300))) / (2 * h))
    G = np.array(grads)                                        # (k, 2, H)
    w = p * DH
    return np.einsum("iyh,jyh,yh->ij", G, G, w), float(w.sum())


def truth_params(c, lam):
    return np.array([MU, 0.5 * np.log(c["s_sq"]), lam, c["alpha"],
                     0.5 * np.log(c["tau_sq"]), 0.0])


def pseudo_true(c, lam, df, free_lambda):
    """argmin KL(truth || model with Gaussian eps)."""
    tp = truth_params(c, lam)
    pt = joint(tp, df=df)
    w = pt * DH

    def negll(x):
        full = tp.copy()
        idx = [0, 1, 2, 3, 4, 5] if free_lambda else [0, 1, 3, 4, 5]
        full[idx] = x
        pm = joint(full)
        return -float(np.sum(w * np.log(np.maximum(pm, 1e-300))))

    idx = [0, 1, 2, 3, 4, 5] if free_lambda else [0, 1, 3, 4, 5]
    best = None
    for a0 in (1.0, 0.8, 0.6):                                  # multi-start in alpha
        x0 = tp[idx].copy()
        x0[idx.index(3)] = a0
        r = minimize(negll, x0, method="Nelder-Mead",
                     options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 6000})
        if best is None or r.fun < best.fun:
            best = r
    full = tp.copy()
    full[idx] = best.x
    return full


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Q1
    rows = []
    for lam in LAMBDAS:
        free = [0, 1, 3, 4, 5] if lam == 0.0 else [0, 1, 2, 3, 4, 5]
        for c in CONFIGS:
            I, mass = fisher(truth_params(c, lam), free)
            cov = np.linalg.inv(I)
            var_a = cov[free.index(3), free.index(3)]
            rows.append({"lambda": lam, "lambda_free": lam != 0.0, **c,
                         "grid_mass": mass, "var_alpha_per_obs": var_a,
                         "n_req_1se": var_a / SEP ** 2,
                         "cond_I": float(np.linalg.cond(I))})
    q1 = pd.DataFrame(rows)
    print("=" * 92)
    print("Q1  Fisher-information n_req (alpha=0.8 vs 1 at 1 SE), mu=%.2f, delta free" % MU)
    print("    lambda=0 has the Gaussian prior KNOWN (only the curvature loophole L1).")
    print("    Curvature route (L1), binned yardstick: 1,750,000 for alpha=0.8")
    print("=" * 92)
    print(q1.to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    print(f"  ({time.time() - t0:.0f}s)")

    # Q2
    rows = []
    for lam in (2.0, 5.0):
        for df in DFS:
            for c in CONFIGS:
                pt = pseudo_true(c, lam, df, free_lambda=True)
                rows.append({"lambda": lam, "eps_df": df if df else "gauss", **c,
                             "alpha_pseudo": pt[3], "bias": pt[3] - c["alpha"],
                             "lambda_pseudo": pt[2], "delta_pseudo": pt[5]})
            print(f"  Q2 lambda={lam} df={df} done ({time.time() - t0:.0f}s)")
    q2 = pd.DataFrame(rows)
    verdict = (q2.groupby(["lambda", "eps_df"], sort=False).bias
               .apply(lambda b: b.abs().max()).rename("worst_abs_bias").reset_index())
    verdict["verdict"] = np.where(verdict.worst_abs_bias < TOL, "ROBUST", "FRAGILE")
    print("\n" + "=" * 92)
    print("Q2  pseudo-true alpha when eps is heavy-tailed but the model assumes Gaussian eps")
    print("=" * 92)
    print(q2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print(verdict.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    with pd.ExcelWriter(RESULTS / "b6_shape_loophole.xlsx") as w:
        q1.to_excel(w, sheet_name="fisher", index=False)
        q2.to_excel(w, sheet_name="pseudo_true", index=False)
        verdict.to_excel(w, sheet_name="verdict", index=False)
    print(f"\nwrote {RESULTS / 'b6_shape_loophole.xlsx'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
