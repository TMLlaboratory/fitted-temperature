"""Bound checks and the signed-bias table of the paper.

Reproduces, on the semi-synthetic column x epoch observations (frozen features 24,600 + raw-image CNN 27,600):
  alpha <= T_eff (T_eff = 1/a, Platt slope) share and violations, T_eff<1 => alpha<1 (with exceptions listed),
  a <= beta share (all and T_eff>1), tau2_oracle >= L(V,a) and median L/tau2_oracle,
  estimator / tau2_oracle by alpha bin with the share of overestimates (signed-bias table).
Input : results/b7_anatomy/b7_columns.parquet, results/b8_cnn/b8_columns.parquet
Output: results/b12_bound_checks/b12_summary.csv, b12_signed_bias.csv, b12_exceptions.csv
Run from calibration/:  uv run python src/b12_bound_checks.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "b12_bound_checks"
SETS = [("frozen", RES / "b7_anatomy" / "b7_columns.parquet", "tau_sq_oracle"),
        ("cnn", RES / "b8_cnn" / "b8_columns.parquet", "tau2_oracle")]
BINS = [-np.inf, 0.5, 0.8, 0.95, 1.05, 1.2, 1.5, np.inf]


def lower_bound(V, a):
    f = lambda u: V * (1 - a * np.sqrt(1 + np.pi * u / 8)) ** 2 + u
    return min(f(0.0), minimize_scalar(f, bounds=(0, 50 * V), method="bounded").fun)


def estimator(V, a):
    T = 1 / a
    if not T > 1:
        return np.nan
    g = lambda t: np.sqrt(1 / ((V - t) / V) ** 2 + np.pi * t / (8 * (V - t) / V)) - T
    return brentq(g, 1e-12, V * (1 - 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, bias_rows, exc = [], [], []
    for name, path, orc in SETS:
        d = pd.read_parquet(path).dropna(subset=["alpha", "platt_w", "V", orc, "s_sq"]).copy()
        T = 1 / d.platt_w
        beta = d.alpha * d.s_sq / d.V
        L = np.array([lower_bound(V, a) for V, a in zip(d.V, d.platt_w)])
        up = d.alpha <= T
        lo = T < 1
        rows.append({
            "set": name, "n_obs": len(d), "n_pairs": d.groupby(["dataset", "condition", "seed"]).ngroups,
            "share_alpha_le_Teff": up.mean(), "n_violations": int((~up).sum()),
            "median_excess_alpha_over_Teff": float(np.median(d.alpha[~up] / T[~up] - 1)) if (~up).any() else np.nan,
            "n_Teff_lt_1": int(lo.sum()), "n_Teff_lt_1_alpha_ge_1": int((d.alpha[lo] >= 1).sum()),
            "share_a_le_beta_all": float((d.platt_w <= beta).mean()),
            "share_a_le_beta_Teff_gt_1": float((d.platt_w[T > 1] <= beta[T > 1]).mean()),
            "share_oracle_ge_L": float((d[orc] >= L - 1e-9).mean()),
            "median_L_over_oracle": float(np.median(L / d[orc])),
        })
        x = d[lo & (d.alpha >= 1)].assign(T_eff=1 / d.platt_w, set=name)
        exc.append(x[["set", "dataset", "condition", "seed", "epoch", "col", "alpha", "T_eff"]])
        e = d[T > 1].copy()
        e["est"] = [estimator(V, a) for V, a in zip(e.V, e.platt_w)]
        e = e.dropna(subset=["est"])
        ratio = e.est / e[orc]
        b = pd.cut(e.alpha, BINS)
        for k, grp in ratio.groupby(b, observed=False):
            bias_rows.append({"set": name, "alpha_bin": str(k), "n_obs": len(grp),
                              "median_est_over_oracle": grp.median() if len(grp) else np.nan,
                              "share_overestimate": (grp > 1).mean() if len(grp) else np.nan})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "b12_summary.csv", index=False)
    pd.DataFrame(bias_rows).to_csv(OUT / "b12_signed_bias.csv", index=False)
    pd.concat(exc).to_csv(OUT / "b12_exceptions.csv", index=False)
    print(summary.round(4).T.to_string())


if __name__ == "__main__":
    main()
