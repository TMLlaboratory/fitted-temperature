"""Pair-level regression of the paper (relative error on tau2_oracle and the mismatch indicator).

Reproduces: n=22 model pairs, R^2 0.107 -> 0.883, indicator coefficient 1.212 (SE 0.108, t=11.2, exp=3.36).
Input : results/b2_detect/b2_detect_raw.xlsx (one row per model pair x epoch, column medians already taken).
Steps : keep in-regime epochs (T_frac_above_1 >= 0.95, same rule as b1/b2) -> median per model pair ->
        regress log(relative error) on log(tau2_oracle) and the representation-mismatch indicator (condition != matched).
Output: results/b11_pair_regression/b11_pair_regression.csv (fit summary), b11_pairs.csv (the 22 pair medians).
Run from calibration/:  uv run python src/b11_pair_regression.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "b11_pair_regression"
IN_REGIME = 0.95


def ols(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))
    return b, se, r2


def main():
    d = pd.read_excel(RES / "b2_detect" / "b2_detect_raw.xlsx")
    d = d[d.T_frac_above_1 >= IN_REGIME]
    g = (d.groupby(["dataset", "condition", "seed"])
          .agg(relerr=("relerr_obs", "median"), tau2_oracle=("tau2_oracle_median", "median"))
          .reset_index())
    y = np.log(g.relerr.to_numpy())
    x = np.log(g.tau2_oracle.to_numpy())
    ind = (g.condition != "matched").astype(float).to_numpy()
    _, _, r2_tau = ols(y, [x])
    b, se, r2_full = ols(y, [x, ind])
    summary = pd.DataFrame([{
        "n_pairs": len(g), "in_regime_rule": IN_REGIME,
        "r2_log_tau2_only": r2_tau, "r2_with_indicator": r2_full, "r2_gain": r2_full - r2_tau,
        "coef_indicator": b[2], "se_indicator": se[2], "t_indicator": b[2] / se[2],
        "exp_coef_indicator": np.exp(b[2]),
    }])
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "b11_pair_regression.csv", index=False)
    g.to_csv(OUT / "b11_pairs.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
