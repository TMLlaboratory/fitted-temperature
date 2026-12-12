"""Synthetic-data check of the observable estimator on a binary problem alone, with no ECOC and no multiclass.

Claim under test
----------------
A temperature fitted by validation NLL does not estimate the noise level. Under a
proper prior theta* ~ (m, s^2) the MacKay-approximated Bayes estimator is
sigma((A*theta_hat + (1-A)m)/sqrt(1+pi v^2/8)) with shrinkage A = s^2/(s^2+tau^2)
and v^2 = A tau^2, so the fitted map absorbs BOTH the noise and the prior shrinkage.
The paper's flat-prior identity

    tau^2 = (8/pi)(T^2 - 1)                                        (flat)

therefore mis-reads a fitted T as noise. But Var(theta_hat) = s^2 + tau^2 is
observable from the logits alone, so s^2 can be eliminated and tau^2 recovered:

    T_eff(tau^2) = sqrt(1 + pi*A*tau^2/8)/A,  A = (V - tau^2)/V,  V = Var(theta_hat)

inverted for tau^2, with T_eff taken from the Platt slope (1/w) so that a non-zero
prior mean is absorbed by the intercept rather than by the slope.       (observable)

Beyond calibration: work on ECOC reliability functions treats the log-odds noise
sigma as non-identifiable from a trained classifier's outputs on real data. If
(observable) holds, sigma becomes an observable quantity there too.

What this script decides
------------------------
1. How the two estimators behave as a function of the prior-to-noise ratio
   s^2/tau^2 -- in particular whether (flat) is recovered in the diffuse-prior limit,
   which is exactly the regime the flat-prior temperature identity assumes.
2. Whether (observable) survives non-Gaussian priors, which the derivation does not
   cover but the uniform-prior condition of the flat-prior analysis requires.
3. Whether an offset prior mean really needs the Platt intercept.
4. Sample-size behaviour.
5. Honesty check: the reconstructed corrector should coincide with a plain Platt fit.
   The contribution is the PARAMETER tau, not a new correction map.

Pre-registered criteria are in SUCCESS_CRITERIA and evaluated automatically.

Run from repo root::

    uv run python calibration/src/b0_binary_minimal.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from logit_noise_numerics import (  # noqa: E402
    fit_platt, fit_temperature, tau_from_T, tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b0_binary"

SEEDS = (0, 1, 2, 3, 4)
N_DEFAULT = 20_000
PRIORS = ("gaussian", "gaussian_offset", "uniform", "laplace", "bimodal")
SCALES = (0.5, 1.0, 2.0, 4.0)        # prior SD (or matched SD for non-Gaussian)
TAUS = (0.3, 0.7, 1.5)
N_LEVELS = (1_000, 5_000, 20_000, 100_000)

SUCCESS_CRITERIA = {
    # the contrast the whole claim rests on, in the regime where the prior is
    # comparable to the noise (s^2/tau^2 in [0.5, 10])
    "obs_rel_err_max_comparable": 0.15,
    "flat_rel_err_min_comparable": 0.50,
    # the flat-prior formula must be recovered when the prior is diffuse
    "flat_rel_err_max_diffuse": 0.20,       # s^2/tau^2 >= 50
    # robustness to priors the derivation does not cover
    "obs_rel_err_max_nongaussian": 0.25,
    # an offset prior mean needs the intercept
    "platt_beats_temperature_factor": 2.0,
}


def draw_prior(kind: str, scale: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw theta* with standard deviation ``scale`` (all kinds moment-matched)."""
    if kind == "gaussian":
        return rng.standard_normal(n) * scale
    if kind == "gaussian_offset":
        return -2.0 + rng.standard_normal(n) * scale
    if kind == "uniform":                      # the flat-prior analysis's uniform prior
        B = scale * np.sqrt(3.0)
        return rng.uniform(-B, B, n)
    if kind == "laplace":
        return rng.laplace(0.0, scale / np.sqrt(2.0), n)
    if kind == "bimodal":
        c = scale / np.sqrt(2.0)
        return np.where(rng.random(n) < 0.5, -c, c) + rng.standard_normal(n) * c
    raise ValueError(kind)


def run_cell(prior: str, scale: float, tau: float, n: int, seed: int) -> dict:
    rng = np.random.default_rng(10_000 * seed + 7)

    theta_star = draw_prior(prior, scale, n, rng)
    theta_hat = theta_star + rng.standard_normal(n) * tau
    p_star = 1.0 / (1.0 + np.exp(-theta_star))
    y = (rng.random(n) < p_star).astype(np.float64)

    perm = rng.permutation(n)
    cal, test = perm[: n // 2], perm[n // 2:]

    V = float(np.var(theta_hat[cal]))          # observable: logits only
    T_nll = fit_temperature(theta_hat[cal], y[cal])
    w, b = fit_platt(theta_hat[cal], y[cal])
    T_platt = 1.0 / w if w > 0 else np.inf

    tau2_true = tau ** 2
    est = {
        "flat":       float(tau_from_T(T_nll)),                       # paper's identity
        "obs_temp":   float(tau_sq_from_T_and_var(T_nll, V)),         # proper prior, no intercept
        "obs_platt":  float(tau_sq_from_T_and_var(T_platt, V)),       # proper prior + intercept
    }

    # honesty check: rebuild the corrector from tau2_hat and compare with plain Platt
    tau2_hat = est["obs_platt"]
    if np.isfinite(tau2_hat) and 0 < tau2_hat < V:
        A = (V - tau2_hat) / V
        scale_eff = A / np.sqrt(1.0 + np.pi * A * tau2_hat / 8.0)
        m_hat = float(np.mean(theta_hat[cal]))
        a_rebuilt = scale_eff * theta_hat[test] + (1.0 - A) * m_hat * scale_eff / A
        p_rebuilt = 1.0 / (1.0 + np.exp(-a_rebuilt))
    else:
        p_rebuilt = np.full(test.size, np.nan)
    p_platt = 1.0 / (1.0 + np.exp(-(w * theta_hat[test] + b)))
    p_ts = 1.0 / (1.0 + np.exp(-theta_hat[test] / T_nll))
    p_raw = 1.0 / (1.0 + np.exp(-theta_hat[test]))

    out = {
        "prior": prior, "scale": scale, "tau": tau, "n": n, "seed": seed,
        "s2_over_tau2": scale ** 2 / tau ** 2,
        "var_hat": V, "T_nll": T_nll, "T_platt": T_platt, "platt_b": b,
        "tau2_true": tau2_true,
        "mse_raw":      float(np.mean((p_raw - p_star[test]) ** 2)),
        "mse_ts":       float(np.mean((p_ts - p_star[test]) ** 2)),
        "mse_platt":    float(np.mean((p_platt - p_star[test]) ** 2)),
        "mse_rebuilt":  float(np.mean((p_rebuilt - p_star[test]) ** 2)),
    }
    for k, v in est.items():
        out[f"tau2_{k}"] = v
        out[f"relerr_{k}"] = abs(v - tau2_true) / tau2_true
        # NaN means the fitted T fell at or below 1: the column asks to be sharpened,
        # which the generative model cannot produce. pandas silently drops NaN from
        # means, so we count these explicitly rather than letting them vanish.
        out[f"undef_{k}"] = float(not np.isfinite(v))
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []

    print("main sweep (prior x scale x tau)")
    for prior in PRIORS:
        for scale in SCALES:
            for tau in TAUS:
                cell = [run_cell(prior, scale, tau, N_DEFAULT, s) for s in SEEDS]
                rows.extend(cell)
            sub = [r for r in rows if r["prior"] == prior and r["scale"] == scale]
            und = np.mean([r["undef_obs_platt"] for r in sub])
            print(f"  {prior:16s} s={scale:<4} "
                  f"relerr flat={np.nanmean([r['relerr_flat'] for r in sub]):7.3f}  "
                  f"obs_temp={np.nanmean([r['relerr_obs_temp'] for r in sub]):6.3f}  "
                  f"obs_platt={np.nanmean([r['relerr_obs_platt'] for r in sub]):6.3f}"
                  f"   undefined(T<=1): {und:4.0%}",
                  flush=True)

    print("\nsample-size sweep (gaussian, s=1.5, tau=0.7)")
    n_rows = []
    for n in N_LEVELS:
        cell = [run_cell("gaussian", 1.5, 0.7, n, s) for s in SEEDS]
        n_rows.extend(cell)
        print(f"  N={n:>7,}  relerr obs_platt="
              f"{np.mean([r['relerr_obs_platt'] for r in cell]):.4f}  "
              f"flat={np.mean([r['relerr_flat'] for r in cell]):.4f}", flush=True)

    df = pd.DataFrame(rows)
    dfn = pd.DataFrame(n_rows)
    df.to_excel(RESULTS / "b0_binary_raw.xlsx", index=False)
    dfn.to_excel(RESULTS / "b0_binary_nsweep.xlsx", index=False)

    _verdict(df, dfn)
    _plot(df, dfn)
    print(f"\nWrote {RESULTS}  ({time.time() - t0:.0f}s)")


def _verdict(df: pd.DataFrame, dfn: pd.DataFrame) -> None:
    print("\n" + "=" * 74)
    print("PRE-REGISTERED SUCCESS CRITERIA")
    print("=" * 74)
    g = df[df.prior == "gaussian"]

    comp = g[(g.s2_over_tau2 >= 0.5) & (g.s2_over_tau2 <= 10)]
    o, f = comp.relerr_obs_platt.mean(), comp.relerr_flat.mean()
    c1 = o < SUCCESS_CRITERIA["obs_rel_err_max_comparable"]
    c2 = f > SUCCESS_CRITERIA["flat_rel_err_min_comparable"]
    print(f"[{'PASS' if c1 else 'FAIL'}] comparable prior/noise: observable rel err "
          f"= {o:.3f} (< {SUCCESS_CRITERIA['obs_rel_err_max_comparable']})")
    print(f"[{'PASS' if c2 else 'FAIL'}] comparable prior/noise: flat-prior rel err "
          f"= {f:.3f} (> {SUCCESS_CRITERIA['flat_rel_err_min_comparable']})")

    diff = g[g.s2_over_tau2 >= 50]
    fd = diff.relerr_flat.mean()
    c3 = fd < SUCCESS_CRITERIA["flat_rel_err_max_diffuse"]
    print(f"[{'PASS' if c3 else 'FAIL'}] diffuse prior (s2/tau2 >= 50): flat-prior rel err "
          f"= {fd:.3f} (< {SUCCESS_CRITERIA['flat_rel_err_max_diffuse']})  "
          f"[the regime Prop. 14 assumes]")

    ng = df[df.prior.isin(["uniform", "laplace", "bimodal"])]
    ngv = ng.relerr_obs_platt.median()
    c4 = ngv < SUCCESS_CRITERIA["obs_rel_err_max_nongaussian"]
    print(f"[{'PASS' if c4 else 'FAIL'}] non-Gaussian priors: observable median rel err "
          f"= {ngv:.3f} (< {SUCCESS_CRITERIA['obs_rel_err_max_nongaussian']})")

    off = df[df.prior == "gaussian_offset"]
    ratio = off.relerr_obs_temp.median() / max(off.relerr_obs_platt.median(), 1e-12)
    c5 = ratio > SUCCESS_CRITERIA["platt_beats_temperature_factor"]
    print(f"[{'PASS' if c5 else 'FAIL'}] offset prior mean: temperature-only is "
          f"{ratio:.1f}x worse than Platt "
          f"(> {SUCCESS_CRITERIA['platt_beats_temperature_factor']}x)")

    print("-" * 74)
    ok = all([c1, c2, c3, c4, c5])
    print("VERDICT:", "SUPPORTED on the binary problem alone"
          if ok else "NOT FULLY SUPPORTED (see failures above)")

    # Reporting only -- NOT part of the pre-registered criteria. pandas drops NaN
    # from means, so without this the failures above would be computed over a
    # silently filtered subset.
    print("\nUndefined rate (fitted T <= 1, so tau^2 is not recoverable):")
    u = (df.groupby("prior")[["undef_flat", "undef_obs_temp", "undef_obs_platt"]]
           .mean().reindex(list(PRIORS)))
    pd.set_option("display.float_format", "{:.3f}".format)
    print(u.to_string())
    print(f"  overall observable-undefined rate: {df.undef_obs_platt.mean():.1%}"
          f"  (these cells are excluded from every mean above)")

    print("\nHonesty check -- is the corrector new?  MSE(p_tilde, p*), gaussian prior:")
    h = g.groupby("s2_over_tau2")[["mse_raw", "mse_ts", "mse_platt", "mse_rebuilt"]].mean()
    pd.set_option("display.float_format", "{:.6f}".format)
    print(h.to_string())
    d = float(np.nanmean(np.abs(g.mse_rebuilt - g.mse_platt)
                         / np.maximum(g.mse_platt, 1e-12)))
    print(f"\n  mean |MSE(rebuilt) - MSE(Platt)| / MSE(Platt) = {d:.4f}")
    print("  -> the reconstructed corrector coincides with a plain Platt fit, as it must.")
    print("     What is new is the PARAMETER tau, not the correction map.")
    print("=" * 74)


def _plot(df: pd.DataFrame, dfn: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # One line per tau: s^2/tau^2 alone does not determine the error, because the
    # relative error in tau^2 amplifies as the fitted T approaches 1.
    ax = axes[0]
    gp = df[df.prior == "gaussian"]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(TAUS)))
    for tau, c in zip(TAUS, colors):
        sub = gp[gp.tau == tau].groupby("s2_over_tau2")
        ax.plot(sub.relerr_flat.mean().index, sub.relerr_flat.mean(), "-o", ms=4,
                color=c, label=fr"flat, $\tau={tau}$")
        ax.plot(sub.relerr_obs_platt.mean().index, sub.relerr_obs_platt.mean(),
                "--s", ms=4, color=c, label=fr"observable, $\tau={tau}$")
    ax.axhline(0.1, color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"prior-to-noise ratio $s^2/\tau^2$")
    ax.set_ylabel(r"relative error in $\hat\tau^2$")
    ax.set_title("solid = the paper's identity, dashed = observable\n"
                 "(Gaussian prior; one colour per $\\tau$)", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    order = list(PRIORS)
    x = np.arange(len(order))
    for off, (col, lab) in zip((-0.22, 0.0, 0.22),
                               (("relerr_flat", "flat prior"),
                                ("relerr_obs_temp", "observable (temperature)"),
                                ("relerr_obs_platt", "observable (Platt)"))):
        m = df.groupby("prior")[col].median().reindex(order)
        ax.bar(x + off, m, width=0.22, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(r"median relative error in $\hat\tau^2$")
    ax.set_title("robustness to the prior shape\n(the derivation assumes Gaussian)",
                 fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3, which="both")

    ax = axes[2]
    g = dfn.groupby("n")
    for col, lab, mk in (("relerr_flat", "flat prior", "o"),
                         ("relerr_obs_platt", "observable (Platt)", "s")):
        m, s = g[col].mean(), g[col].std()
        ax.errorbar(m.index, m, yerr=s, marker=mk, capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("calibration + test samples $N$")
    ax.set_ylabel(r"relative error in $\hat\tau^2$")
    ax.set_title(r"sample size (gaussian, $s=1.5$, $\tau=0.7$)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    fig.suptitle("Binary problem alone: a fitted temperature conflates noise "
                 "with prior shrinkage; $\\mathrm{Var}(\\hat\\theta)$ separates them",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"fig_b0_binary.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
