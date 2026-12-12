"""Temperature-only fit T_nll versus the Platt slope inverse 1/a.

The paper's T_eff is 1/a (see the fit_platt docstring), but the
in-regime rule (95% of columns with T > 1; b1/b2/b7/b8) uses the temperature-only fit T_nll. How far apart are they?
Reports per set: ratio T_nll/(1/a) quantiles, Spearman, agreement of the T>1 decision,
alpha <= T share under each definition, exceptions to "T<1 => alpha<1", ratio by |Platt intercept| quartile.
Input : results/b7_anatomy/b7_columns.parquet, results/b8_cnn/b8_columns.parquet
Output: results/b13_tnll_vs_platt/b13_summary.csv, b13_ratio_by_intercept.csv
Run from calibration/:  uv run python src/b13_tnll_vs_platt.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "b13_tnll_vs_platt"
SETS = [("frozen", RES / "b7_anatomy" / "b7_columns.parquet"),
        ("cnn", RES / "b8_cnn" / "b8_columns.parquet")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, by_b = [], []
    for name, path in SETS:
        d = pd.read_parquet(path).dropna(subset=["alpha", "platt_w", "T_nll", "platt_b"])
        Tp, Tn = 1 / d.platt_w, d.T_nll
        r = Tn / Tp
        lo = Tn < 1
        rows.append({
            "set": name, "n_obs": len(d),
            "ratio_median": r.median(), "ratio_q25": r.quantile(.25), "ratio_q75": r.quantile(.75),
            "ratio_q05": r.quantile(.05), "ratio_q95": r.quantile(.95),
            "spearman": spearmanr(Tn, Tp)[0],
            "share_T_gt_1_agree": ((Tn > 1) == (Tp > 1)).mean(),
            "n_Tnll_gt1_Tplatt_le1": int(((Tn > 1) & (Tp <= 1)).sum()),
            "n_Tnll_le1_Tplatt_gt1": int(((Tn <= 1) & (Tp > 1)).sum()),
            "share_alpha_le_Tplatt": (d.alpha <= Tp).mean(), "share_alpha_le_Tnll": (d.alpha <= Tn).mean(),
            "n_Tnll_lt_1": int(lo.sum()), "n_Tnll_lt_1_alpha_ge_1": int((d.alpha[lo] >= 1).sum()),
            "median_abs_intercept": float(np.abs(d.platt_b).median()),
        })
        q = pd.qcut(np.abs(d.platt_b), 4, labels=False, duplicates="drop")
        for k, grp in r.groupby(q):
            by_b.append({"set": name, "abs_intercept_quartile": int(k) + 1,
                         "abs_intercept_max": float(np.abs(d.platt_b)[q == k].max()),
                         "ratio_median": grp.median(), "n_obs": len(grp)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "b13_summary.csv", index=False)
    pd.DataFrame(by_b).to_csv(OUT / "b13_ratio_by_intercept.csv", index=False)
    print(summary.round(4).T.to_string())


if __name__ == "__main__":
    main()
