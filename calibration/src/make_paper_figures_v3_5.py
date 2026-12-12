"""Build the paper's figures from the saved results.

Four figures, one per claim the paper actually rests on:

  fig1_scope     the estimator's operating range (flat-prior vs observable, in s^2/tau^2)
  fig2_mismatch  what a representation gap does to it, with model-level error bars
  fig3_ident     the identifiability construction: same observables, different truth
  fig4_epoch     the training axis: the temperature-only fit T crosses 1, tau_oracle is U-shaped

Identical to make_paper_figures.py except for text labels and the output directory
(fig/v3_5/).

Sizes are set for the TMLR text width (about 5.5 in) so nothing is rescaled by
\\includegraphics and the font sizes in the figure match the body text.

Run from repo root::

    uv run python calibration/src/make_paper_figures_v3_5.py
"""
from __future__ import annotations

import pathlib

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = pathlib.Path(__file__).resolve().parent
RES = _HERE.parent / "results"
OUT = RES / "paper_figures"

TEXTWIDTH = 5.5
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C_OBS, C_FLAT, C_BAD = "tab:blue", "tab:red", "tab:orange"
IN_REGIME = 0.95


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {OUT / (name + '.pdf')}")


# ── fig 1: the operating range ─────────────────────────────────────────────
def fig_scope() -> None:
    d = (pd.read_excel(RES / "b0_binary" / "b0_diagnose_diffuse.xlsx")
         .groupby("s2_over_tau2")[["relerr_flat_pop", "relerr_obs_pop"]].mean())
    x = d.index.values
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.62, 2.5))
    ax.loglog(x, d.relerr_flat_pop, "s--", color=C_FLAT, ms=4,
              label=r"flat-prior formula")
    ax.loglog(x, d.relerr_obs_pop, "o-", color=C_OBS, ms=4,
              label=r"our estimator (uses $\mathrm{Var}(\hat\theta)$)")
    ax.axvspan(x.min() * 0.6, 30, color="tab:green", alpha=0.08)
    ax.axhspan(0.10, 0.20, color="grey", alpha=0.18)
    ax.set_xlabel(r"prior-to-noise ratio $s^2/\tau^2$")
    ax.set_ylabel(r"relative error in $\tau^2$")
    ax.set_xlim(x.min() * 0.6, x.max() * 1.6)
    ax.set_ylim(1e-3, 2e2)
    ax.text(3.5, 60, "correction\nactually needed", fontsize=6.3,
            color="tab:green", ha="center", va="center")
    ax.text(x.max() * 1.3, 0.30, "probit floor", fontsize=6.3, color="0.35",
            ha="right", va="bottom")
    ax.legend(loc="lower left", framealpha=0.95)
    _save(fig, "fig1_scope")


# ── fig 2: what a representation gap does ──────────────────────────────────
def fig_mismatch() -> None:
    c = pd.read_excel(RES / "b1_honest" / "b1_honest_curves.xlsx")
    d = c[(c.T_frac_above_1 >= IN_REGIME) & c.relerr_obs.notna()
          & c.relerr_flat.notna()].copy()
    per_seed = (d.groupby(["dataset", "condition", "seed"])
                [["relerr_obs", "relerr_flat"]].median().reset_index())
    order = ["matched", "cross-backbone", "disjoint-pca"]
    lab = {"matched": "matched", "cross-backbone": "cross-\nbackbone",
           "disjoint-pca": "disjoint-\npca"}

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6))
    fig.subplots_adjust(wspace=0.34)

    ax = axes[0]
    g = per_seed[per_seed.dataset == "cifar100"]
    xs = np.arange(len(order))
    w = 0.36
    for i, (col, cc, nm) in enumerate([("relerr_obs", C_OBS, "our estimator"),
                                       ("relerr_flat", C_FLAT, "flat-prior formula")]):
        # median over model pairs of the per-pair median (same aggregation as the paper's table);
        # whiskers span the min--max over pairs
        m = np.array([g[g.condition == o][col].median() for o in order])
        lo = np.array([g[g.condition == o][col].min() for o in order])
        hi = np.array([g[g.condition == o][col].max() for o in order])
        ax.bar(xs + (i - 0.5) * w, m, w, yerr=[m - lo, hi - m], capsize=2.5,
               color=cc, label=nm)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab[o] for o in order], fontsize=6.8)
    ax.set_ylabel(r"relative error in $\tau^2_{\rm oracle}$")
    ax.set_title("CIFAR-100: the gap reverses the ranking", fontsize=8)
    ax.legend(loc="upper left", framealpha=0.92)

    ax = axes[1]
    band = d[(d.tau2_oracle_median > 1.0) & (d.tau2_oracle_median <= 2.0)
             & (d.dataset == "cifar100")]
    parts, names = [], []
    for o in order:
        s = band[band.condition == o].relerr_obs.values
        if len(s) >= 3:
            parts.append(s)
            names.append(lab[o].replace("\n", " "))
    bp = ax.boxplot(parts, vert=True, widths=0.55, patch_artist=True,
                    medianprops=dict(color="k"), showfliers=False)
    for patch, o in zip(bp["boxes"], order):
        patch.set_facecolor(C_OBS if o == "matched" else C_BAD)
        patch.set_alpha(0.75)
    ax.set_xticklabels([lab[o] for o in order[:len(parts)]], fontsize=6.8)
    ax.set_ylabel(r"relative error in $\tau^2_{\rm oracle}$")
    ax.set_title(r"within a fixed band $\tau^2_{\rm oracle}\in(1,2]$", fontsize=8)
    _save(fig, "fig2_mismatch")


# ── fig 3: the identifiability construction ────────────────────────────────
def fig_ident() -> None:
    d = pd.read_excel(RES / "b2_detect" / "b2_identifiability_proof.xlsx")
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5))

    ax = axes[0]
    grid = np.linspace(-5, 5, 200)
    gh = np.polynomial.hermite_e.hermegauss(60)
    xh, wh = gh[0], gh[1] / np.sqrt(2 * np.pi)
    for _, r in d.iterrows():
        V = r.alpha ** 2 * r.s_sq + r.tau_sq
        C = r.alpha * r.s_sq
        m, v2 = C / V * grid, r.s_sq - C ** 2 / V
        cur = [np.sum(wh / (1 + np.exp(-(mi + np.sqrt(v2) * xh)))) for mi in m]
        ax.plot(grid, cur, lw=1.4, alpha=0.85,
                label=rf"$\alpha={r.alpha:.1f}$, $\tau^2_{{\rm oracle}}="
                      rf"{r.tau_sq_oracle_sim:.2f}$")
    ax.set_xlabel(r"classifier logit $\hat\theta$")
    ax.set_ylabel(r"$P(y=1\mid\hat\theta)$")
    ax.set_title("four configurations, one curve", fontsize=8)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=6.2)

    ax = axes[1]
    xs = np.arange(len(d))
    ax.plot(xs, d.tau_sq_oracle_sim, "o-", color=C_BAD, ms=5,
            label=r"truth  $\tau^2_{\rm oracle}$")
    ax.plot(xs, d.tau_sq_hat, "s-", color=C_OBS, ms=5,
            label=r"estimate  $\hat\tau^2$")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a:.1f}" for a in d.alpha])
    ax.set_xlabel(r"scale coefficient $\alpha$")
    ax.set_ylabel(r"$\tau^2$")
    ax.annotate("", xy=(3, d.tau_sq_oracle_sim.iloc[-1]),
                xytext=(3, d.tau_sq_hat.iloc[-1]),
                arrowprops=dict(arrowstyle="<->", color="0.35", lw=1.0))
    ax.text(2.88, 2.6, r"$4.5\times$", fontsize=7.5, color="0.25", ha="right")
    ax.set_title("same inputs, same answer, different truth", fontsize=8)
    ax.legend(loc="upper left", framealpha=0.9)
    _save(fig, "fig3_ident")


# ── fig 4: the training axis ───────────────────────────────────────────────
def fig_epoch() -> None:
    b0 = pd.read_excel(RES / "b0_realfeature" / "b0_realfeature_raw.xlsx")
    g = b0.groupby("epoch")
    tau = np.sqrt(g.tau2_oracle_median.mean())
    tau_sd = g.tau2_oracle_median.std() / (2 * np.sqrt(g.tau2_oracle_median.mean()))
    Tm, Tsd = g.T_nll_median.mean(), g.T_nll_median.std()
    frac = g.T_frac_below_1.mean()
    blind = frac.index[frac.values > 0.5]
    cut = float(blind.max()) if len(blind) else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.5))
    fig.subplots_adjust(wspace=0.34)  # room for the longer right y-label

    ax = axes[0]
    ax.axvspan(0.5, cut + 0.5, color="grey", alpha=0.18)
    ax.text(cut / 2 + 0.5, tau.max() * 0.97, "$T<1$ on\nmost\ncolumns",
            fontsize=6.2, ha="center", va="top", color="0.3")
    ax.errorbar(tau.index, tau, yerr=tau_sd, marker="o", ms=3, lw=1.3,
                capsize=2, color=C_BAD)
    imin = int(tau.idxmin())
    ax.plot([imin], [tau.min()], "v", ms=7, color="k")
    ax.text(imin + 1.5, tau.min(), f"min at epoch {imin}", fontsize=6.5, va="center")
    ax.set_xlabel("student epoch")
    ax.set_ylabel(r"logit-error s.d. $\tau_{\rm oracle}$")
    ax.set_title(r"$\tau_{\rm oracle}$ is U-shaped", fontsize=8)

    ax = axes[1]
    ax.errorbar(Tm.index, Tm, yerr=Tsd, marker="s", ms=3, lw=1.3, capsize=2,
                color=C_OBS, label=r"temperature-only fit $T$")
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    cross = Tm.index[np.argmax(Tm.values > 1.0)] if (Tm.values > 1.0).any() else None
    if cross is not None:
        ax.axvline(cross, color="0.45", ls="--", lw=1.0)
        ax.text(cross + 1.0, Tm.max() * 0.92, f"crosses 1\nat epoch {int(cross)}",
                fontsize=6.5, color="0.3")
    ax.set_xlabel("student epoch")
    ax.set_ylabel(r"temperature-only fit $T$")
    ax.set_title(r"$T$ crosses 1 during training", fontsize=8)
    ax.legend(loc="lower right", framealpha=0.9)
    _save(fig, "fig4_epoch")


if __name__ == "__main__":
    print(f"writing figures to {OUT}")
    fig_scope()
    fig_mismatch()
    fig_ident()
    fig_epoch()
    print("done")
