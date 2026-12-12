"""Why does the flat-prior identity not converge in the diffuse-prior limit?

The synthetic binary check (b0_binary_minimal.py) failed one pre-registered
criterion: with s^2/tau^2 >= 50 the flat-prior identity tau^2 = (8/pi)(T^2-1) was
still off by 108%, where it should have become correct -- that is precisely the
regime the flat-prior identity assumes. Both estimators
also degrade as the prior widens (observable: 0.065 -> 0.280 as s goes 0.5 -> 4).

Two candidate causes:

  H-A  Finite-sample label noise. At large s and small tau the fitted temperature
       sits just above 1, so a small absolute error in T becomes a large relative
       error in tau^2.

  H-B  The MacKay/probit approximation itself. It is known to incur larger error
       when v is large or when mu is far from 0; a wide prior
       puts most of the mass far from 0. If so the error is structural and no
       amount of data removes it.

These are separated by fitting the same maps twice: once against sampled labels
y ~ Bernoulli(p*), and once against the soft targets p* themselves, which is the
infinite-label (population) limit. Whatever error survives the soft-target fit is
not sampling noise. We also compare the population-fitted temperature against the
value MacKay predicts from the true (s, tau), which isolates H-B directly.

Run from repo root::

    uv run python calibration/src/b0_diagnose_diffuse.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from logit_noise_numerics import (  # noqa: E402
    T_proper_prior, fit_platt, tau_from_T, tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b0_binary"

TAU = 0.7
S_LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
N = 200_000
SEEDS = (0, 1, 2, 3, 4)


def fit_platt_soft(a: np.ndarray, p_target: np.ndarray) -> tuple[float, float]:
    """Platt fit against soft targets: the population (infinite-label) limit.

    Minimises the cross-entropy between p_target and sigmoid(w*a + b), i.e. the KL
    projection of the true calibration map onto the affine-in-logit family. Any
    error remaining here is not label-sampling noise.
    """
    def nll(par):
        z = par[0] * a + par[1]
        # -[p log q + (1-p) log(1-q)] written through logaddexp so it cannot saturate
        return float(np.mean(p_target * np.logaddexp(0.0, -z)
                             + (1.0 - p_target) * np.logaddexp(0.0, z)))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 6000})
    return float(res.x[0]), float(res.x[1])


def run_cell(s: float, seed: int) -> dict:
    rng = np.random.default_rng(31_000 + seed)
    theta_star = rng.standard_normal(N) * s
    theta_hat = theta_star + rng.standard_normal(N) * TAU
    p_star = 1.0 / (1.0 + np.exp(-theta_star))
    y = (rng.random(N) < p_star).astype(np.float64)

    cal = rng.permutation(N)[: N // 2]
    V = float(np.var(theta_hat[cal]))
    tau2 = TAU ** 2

    w_lab, _ = fit_platt(theta_hat[cal], y[cal])
    w_pop, _ = fit_platt_soft(theta_hat[cal], p_star[cal])
    T_lab, T_pop = 1.0 / w_lab, 1.0 / w_pop

    # what MacKay predicts from the TRUE (s, tau): no fitting, no data
    T_theory = float(T_proper_prior(tau2, s ** 2 + tau2))

    return {
        "s": s, "seed": seed, "s2_over_tau2": s ** 2 / tau2, "var_hat": V,
        "T_label": T_lab, "T_pop": T_pop, "T_theory": T_theory,
        "T_pop_vs_theory": abs(T_pop - T_theory) / T_theory,
        "relerr_flat_label": abs(float(tau_from_T(T_lab)) - tau2) / tau2,
        "relerr_flat_pop": abs(float(tau_from_T(T_pop)) - tau2) / tau2,
        "relerr_obs_label": abs(float(tau_sq_from_T_and_var(T_lab, V)) - tau2) / tau2,
        "relerr_obs_pop": abs(float(tau_sq_from_T_and_var(T_pop, V)) - tau2) / tau2,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in S_LEVELS:
        for seed in SEEDS:
            rows.append(run_cell(s, seed))
        sub = [r for r in rows if r["s"] == s]
        print(f"  s={s:<5} s2/tau2={s**2/TAU**2:8.1f}  "
              f"flat: label={np.nanmean([r['relerr_flat_label'] for r in sub]):7.3f} "
              f"pop={np.nanmean([r['relerr_flat_pop'] for r in sub]):7.3f}  |  "
              f"obs: label={np.nanmean([r['relerr_obs_label'] for r in sub]):6.3f} "
              f"pop={np.nanmean([r['relerr_obs_pop'] for r in sub]):6.3f}  |  "
              f"T_pop vs MacKay={np.nanmean([r['T_pop_vs_theory'] for r in sub]):6.3f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_excel(RESULTS / "b0_diagnose_diffuse.xlsx", index=False)

    g = df.groupby("s2_over_tau2")
    print("\n" + "=" * 74)
    print("H-A (finite-sample) vs H-B (MacKay approximation)")
    print("=" * 74)
    lab, pop = g.relerr_obs_label.mean(), g.relerr_obs_pop.mean()
    print("  observable estimator, sampled labels vs soft targets:")
    for r, a, b in zip(lab.index, lab.values, pop.values):
        share = 1.0 - b / a if a > 0 else np.nan
        print(f"    s2/tau2={r:8.1f}   label={a:.3f}   soft={b:.3f}   "
              f"attributable to sampling noise: {share:5.0%}")
    print("\n  If 'soft' stays high, the error is structural (H-B) and more data "
          "does not help.")

    tt = g.T_pop_vs_theory.mean()
    print("\n  Population-fitted temperature vs the MacKay prediction from the true "
          "(s, tau):")
    for r, v in zip(tt.index, tt.values):
        print(f"    s2/tau2={r:8.1f}   |T_pop - T_MacKay|/T_MacKay = {v:.4f}")
    trend = "grows with the prior width -> H-B confirmed" if tt.iloc[-1] > 3 * tt.iloc[0] \
        else "does not grow -> H-B not supported"
    print(f"  -> {trend}")

    fp = g.relerr_flat_pop.mean()
    print("\n  Flat-prior identity in the population limit (no label noise):")
    for r, v in zip(fp.index, fp.values):
        print(f"    s2/tau2={r:8.1f}   rel err = {v:.3f}")
    print("  -> this is the honest convergence rate of the flat-prior formula as an estimator.")
    print("=" * 74)

    _plot(df)
    print(f"\nWrote {RESULTS}")


def _plot(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    g = df.groupby("s2_over_tau2")

    ax = axes[0]
    for col, lab, ls in (("relerr_flat_label", "flat prior, sampled labels", "-"),
                         ("relerr_flat_pop", "flat prior, soft targets", "--"),
                         ("relerr_obs_label", "observable, sampled labels", "-"),
                         ("relerr_obs_pop", "observable, soft targets", "--")):
        m = g[col].mean()
        ax.plot(m.index, m, ls, marker="o", ms=4, label=lab)
    ax.axhline(0.1, color="k", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"prior-to-noise ratio $s^2/\tau^2$")
    ax.set_ylabel(r"relative error in $\hat\tau^2$")
    ax.set_title("solid vs dashed separates sampling noise\nfrom structural error",
                 fontsize=10)
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    m, s = g.T_pop_vs_theory.mean(), g.T_pop_vs_theory.std()
    ax.errorbar(m.index, m, yerr=s, marker="s", capsize=3, color="tab:red")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"prior-to-noise ratio $s^2/\tau^2$")
    ax.set_ylabel(r"$|T_{\rm pop} - T_{\rm MacKay}|/T_{\rm MacKay}$")
    ax.set_title("the MacKay approximation degrades\nas the prior widens", fontsize=10)
    ax.grid(alpha=0.3, which="both")

    fig.suptitle(r"Diagnosing the diffuse-prior limit ($\tau=0.7$, Gaussian prior, "
                 r"$N=200{,}000$)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"fig_b0_diffuse.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
