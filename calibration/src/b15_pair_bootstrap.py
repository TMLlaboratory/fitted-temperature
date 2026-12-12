"""Model-pair block bootstrap for the pooled column x epoch statistics of the paper.

The pooled statistics (alpha <= T_eff share, no overestimate for alpha < 0.95,
Spearman of the identified-set value with the true tau2_oracle) are computed over tens of thousands of
column x epoch observations that are not independent. Here the resampling unit is the model pair
(dataset, condition, seed), the same unit as the pair-level regression (b11).

Input : results/b7_anatomy/b7_columns.parquet (frozen), results/b8_cnn/b8_columns.parquet (cnn)
Output: results/b15_pair_bootstrap/b15_summary.csv
Run from calibration/:  uv run python src/b15_pair_bootstrap.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "b15_pair_bootstrap"
SETS = [("frozen", RES / "b7_anatomy" / "b7_columns.parquet", "tau_sq_oracle"),
        ("cnn", RES / "b8_cnn" / "b8_columns.parquet", "tau2_oracle")]
KEY = ["dataset", "condition", "seed"]
B = 2000
SEED = 20261127


def curve(V, a, u):
    b = a * np.sqrt(1 + np.pi * u / 8)
    return b * V / (u + b * b * V), V * (1 - b) ** 2 + u


def u_at(V, a, al):
    f = lambda u: curve(V, a, u)[0] - al
    hi = 1.0
    while f(hi) > 0:
        hi *= 4
    return brentq(f, 0, hi)


def estimator(V, a):
    T = 1 / a
    if not T > 1:
        return np.nan
    g = lambda t: np.sqrt(1 / ((V - t) / V) ** 2 + np.pi * t / (8 * (V - t) / V)) - T
    return brentq(g, 1e-12, V * (1 - 1e-12))


def load():
    frames = []
    for name, path, orc in SETS:
        d = pd.read_parquet(path).dropna(subset=["alpha", "platt_w", "V", orc, "s_sq"]).copy()
        d["set"] = name
        d["oracle"] = d[orc]
        d["T"] = 1 / d.platt_w
        d["pair"] = d[KEY].astype(str).agg("|".join, axis=1) + "|" + name
        d["up"] = d.alpha <= d["T"]
        # estimator and identified-set value (same filters as b9 "clean checks")
        est = np.full(len(d), np.nan)
        tm = np.full(len(d), np.nan)
        for i, (V, a, al) in enumerate(zip(d.V, d.platt_w, d.alpha)):
            if 1 / a > 1:
                est[i] = estimator(V, a)
                if 0 < al <= 1 / a:
                    tm[i] = curve(V, a, u_at(V, a, al))[1]
        d["est"] = est
        d["tm"] = tm
        frames.append(d[["set", "pair", "alpha", "T", "up", "oracle", "est", "tm"]])
    return pd.concat(frames, ignore_index=True)


def stats(d):
    out = {"share_alpha_le_Teff": d.up.mean()}
    low = d[(d.alpha < 0.95) & d.est.notna()]
    out["share_over_alpha_lt_095"] = (low.est > low.oracle).mean()
    for s in ("frozen", "cnn"):
        c = d[(d.set == s) & d.tm.notna() & d.est.notna()]
        out[f"spearman_idset_{s}"] = spearmanr(c.tm, c.oracle)[0]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    groups = {p: g for p, g in d.groupby("pair")}
    pairs = np.array(list(groups))
    by_set = {s: pairs[[p.endswith("|" + s) for p in pairs]] for s in ("frozen", "cnn")}
    point = stats(d)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(B):
        # stratified by set: resample pairs within each set, keep set sizes
        pick = np.concatenate([rng.choice(by_set[s], size=len(by_set[s]), replace=True) for s in by_set])
        boot.append(stats(pd.concat([groups[p] for p in pick], ignore_index=True)))
    boot = pd.DataFrame(boot)
    low = d[(d.alpha < 0.95) & d.est.notna()]
    rows = []
    for k, v in point.items():
        rows.append({"statistic": k, "point": v,
                     "ci_lo_2.5": boot[k].quantile(0.025), "ci_hi_97.5": boot[k].quantile(0.975),
                     "B": B, "seed": SEED, "unit": "model pair (dataset, condition, seed), stratified by set"})
    rows.append({"statistic": "n_obs_total", "point": len(d)})
    rows.append({"statistic": "n_pairs_frozen", "point": len(by_set["frozen"])})
    rows.append({"statistic": "n_pairs_cnn", "point": len(by_set["cnn"])})
    rows.append({"statistic": "n_pairs_with_violation_alpha_gt_Teff",
                 "point": int(d[~d.up].pair.nunique())})
    rows.append({"statistic": "n_obs_alpha_lt_095_with_estimator", "point": len(low)})
    rows.append({"statistic": "n_pairs_with_overestimate_alpha_lt_095",
                 "point": int(low[low.est > low.oracle].pair.nunique())})
    for s in ("frozen", "cnn"):
        c = d[(d.set == s) & d.tm.notna() & d.est.notna()]
        rows.append({"statistic": f"n_obs_spearman_{s}", "point": len(c)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "b15_summary.csv", index=False)
    print(res.to_string())


if __name__ == "__main__":
    main()
