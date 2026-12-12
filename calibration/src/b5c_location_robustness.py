"""Is the location-channel inversion robust to the assumption breaks seen in real data?

b5_location_identifiability.py showed that for mu != 0 the mean of theta_hat and
the Platt intercept identify alpha, 2+ orders of magnitude more cheaply than the curvature
loophole. That holds only if the model is right. The location channel reads mean shifts
directly, so it may be fragile. This script injects the breaks the real-feature residual
diagnostics show (Table resid of the paper) and one they do not measure but that the
location channel needs most: a non-Gaussian theta* distribution, which is what an
UNBALANCED code column (the only kind with mu != 0) looks like.

Note: the residual "slope vs theta*" in Table resid is alpha - 1 under the deficit model,
so it is the quantity being estimated, not a break, and is not injected.

Breaks (each normalised so Var(eps) = tau^2 and Var(theta*) = s^2, E theta* = mu):
  t8, t6         eps ~ scaled Student t (excess kurtosis 1.5, 3.0; real: +1.6 .. +3.7)
  het5, het20    sd(eps | theta*) ∝ sqrt(1 + c u^2), u = (theta*-mu)/s
                 (extreme/central variance ratio ≈ 5, 21; real: 4.3 .. 22.5)
  shift.03,.10   theta_hat = alpha theta* + delta + eps (real residual mean +0.01 .. +0.04)
  bimodal        theta* = mu + s w, w a symmetric 2-component Gaussian mixture
  skewed         same with weights 0.3/0.7 (skewed, bimodal)
  combined       t8 + het5 + shift.03 + skewed (a plausible real column)

PRE-REGISTERED CRITERION (fixed before the first run):
  The location channel is called ROBUST under a break if, for mu in {0.25, 0.5, 1.0}, the
  mean alpha_hat stays within 0.1 of the true alpha (half the alpha=1 vs 0.8 separation)
  for BOTH alpha = 1.0 and alpha = 0.8. Otherwise FRAGILE. The overall verdict is ROBUST
  only if "combined" is ROBUST.
Secondary: relative error of tau^2_loc against the true tau^2, next to the paper's
estimator (which targets tau^2_oracle and ignores alpha).

Run from repo root::

    uv run python calibration/src/b5c_location_robustness.py
"""
from __future__ import annotations

import pathlib
import sys
import time
import zlib

import numpy as np
import pandas as pd

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b5_location_identifiability import (  # noqa: E402
    CONFIGS, invert, platt_newton, tau_sq_current,
)

RESULTS = _HERE.parent / "results" / "b5_location"
MUS = (0.25, 0.5, 1.0)
N = 200_000
REPS = 40
TOL = 0.1

BREAKS = {
    "none": {},
    "t8": {"df": 8}, "t6": {"df": 6},
    "het5": {"het": 1.0}, "het20": {"het": 5.0},
    "shift.03": {"delta": 0.03}, "shift.10": {"delta": 0.10},
    "bimodal": {"prior": "bimodal"}, "skewed": {"prior": "skewed"},
    "combined": {"df": 8, "het": 1.0, "delta": 0.03, "prior": "skewed"},
}


def draw_w(rng, n, prior):
    """Standardised prior shape: mean 0, variance 1."""
    if prior is None:
        return rng.normal(size=n)
    p, s0 = (0.5, 0.5) if prior == "bimodal" else (0.3, 0.5)
    m1 = np.sqrt((1 - s0 ** 2) * (1 - p) / p)
    m2 = -p * m1 / (1 - p)
    comp = rng.random(n) < p
    return np.where(comp, m1, m2) + s0 * rng.normal(size=n)


def simulate(rng, alpha, s_sq, tau_sq, mu, n, df=None, het=None, delta=0.0, prior=None):
    u = draw_w(rng, n, prior)
    ts = mu + np.sqrt(s_sq) * u
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-ts))).astype(np.float64)
    if df is None:
        z = rng.normal(size=n)
    else:
        z = rng.standard_t(df, size=n) / np.sqrt(df / (df - 2.0))
    if het is not None:
        z = z * np.sqrt((1.0 + het * u ** 2) / (1.0 + het))
    th = alpha * ts + delta + np.sqrt(tau_sq) * z
    a, b = platt_newton(th, y)
    m, V = float(th.mean()), float(th.var())
    o = invert(m, V, a, b)
    o["tau_sq_cur"] = tau_sq_current(V, a)
    return o


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for bname, kw in BREAKS.items():
        for mu in MUS:
            for c in CONFIGS:
                rng = np.random.default_rng(zlib.crc32(f"{bname}|{mu}|{c['alpha']}".encode()))
                for r in range(REPS):
                    o = simulate(rng, **c, mu=mu, n=N, **kw)
                    rows.append({"break": bname, "mu": mu, **c, "rep": r, **o})
        print(f"  {bname} done ({time.time() - t0:.0f}s)")
    raw = pd.DataFrame(rows)
    raw["tau_sq_oracle"] = (1 - raw.alpha) ** 2 * raw.s_sq + raw.tau_sq

    summ = (raw.groupby(["break", "mu", "alpha"], sort=False)
            .agg(alpha_hat=("alpha_hat", "mean"), alpha_sd=("alpha_hat", "std"),
                 nan_frac=("alpha_hat", lambda s: s.isna().mean()),
                 tau_true=("tau_sq", "first"), tau_oracle=("tau_sq_oracle", "first"),
                 tau_loc=("tau_sq_loc", "median"), tau_cur=("tau_sq_cur", "median"))
            .reset_index())
    summ["alpha_bias"] = summ.alpha_hat - summ.alpha
    summ["relerr_loc_vs_tau"] = (summ.tau_loc - summ.tau_true).abs() / summ.tau_true
    summ["relerr_cur_vs_oracle"] = (summ.tau_cur - summ.tau_oracle).abs() / summ.tau_oracle

    verdict = []
    for bname in BREAKS:
        s = summ[(summ["break"] == bname) & summ.alpha.isin([1.0, 0.8])]
        worst = float(s.alpha_bias.abs().max())
        verdict.append({"break": bname, "worst_abs_bias_alpha1_0.8": worst,
                        "max_nan_frac": float(s.nan_frac.max()),
                        "verdict": "ROBUST" if worst < TOL and s.nan_frac.max() < 0.05
                        else "FRAGILE"})
    verdict = pd.DataFrame(verdict)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 100)
    print("alpha_hat (mean over %d reps, n=%d) under each break" % (REPS, N))
    print("=" * 100)
    piv = summ.pivot_table(index=["break", "mu"], columns="alpha", values="alpha_hat",
                           sort=False)
    print(piv.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n" + "=" * 100)
    print("Verdict (criterion: |bias| < %.2f for alpha in {1.0, 0.8}, all mu)" % TOL)
    print("=" * 100)
    print(verdict.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\ntau^2 relative error (median over configs and mu):")
    print(summ.groupby("break", sort=False)[["relerr_loc_vs_tau", "relerr_cur_vs_oracle"]]
          .median().to_string(float_format=lambda x: f"{x:.3f}"))

    with pd.ExcelWriter(RESULTS / "b5c_location_robustness.xlsx") as w:
        summ.to_excel(w, sheet_name="summary", index=False)
        verdict.to_excel(w, sheet_name="verdict", index=False)
        raw.to_excel(w, sheet_name="raw", index=False)
    print(f"\nwrote {RESULTS / 'b5c_location_robustness.xlsx'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
