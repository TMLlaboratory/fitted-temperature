"""Q3: shape loophole when the FAMILY of theta* is misspecified.

b6_shape_loophole.py Q2 found the shape loophole robust to heavy-tailed eps when theta* is strongly skewed
(lambda=5) -- but there the fitted family (skew-normal) was the TRUE family. Real columns
(b7 smoke test: skew ~1.1, excess kurtosis ~1.6, bimodal group logits) are not skew-normal.

Truth: theta* = mu + s * w, w from a 2-component Gaussian mixture (mean 0, var 1),
  'skewed'  weights 0.3/0.7, s0=0.5 (as in b5c_location_robustness.py; skewness ~0.57)
  'strong'  weights 0.15/0.85, s0=0.4 (skewness larger)
eps Gaussian or t8. Model: skew-normal theta*, Gaussian eps, exact logistic link, delta free.
Pseudo-true by KL minimisation. Same PRE-REGISTERED criterion as Q2:
ROBUST iff |alpha_pseudo - alpha| < 0.1 for alpha in {1.0, 0.8}.

    uv run python calibration/src/b6b_shape_family_misspec.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import skew

import b6_shape_loophole as b6

MIXES = {"skewed": (0.3, 0.5), "strong": (0.15, 0.4)}


def mix_density(mu, s, p, s0):
    m1 = np.sqrt((1 - s0 ** 2) * (1 - p) / p)
    m2 = -p * m1 / (1 - p)
    w = (b6.T_GRID - mu) / s
    f = (p * np.exp(-0.5 * ((w - m1) / s0) ** 2)
         + (1 - p) * np.exp(-0.5 * ((w - m2) / s0) ** 2)) / (s0 * np.sqrt(2 * np.pi))
    return f / s


def joint_truth(c, mix, df):
    p, s0 = MIXES[mix]
    ft = mix_density(b6.MU, np.sqrt(c["s_sq"]), p, s0) * b6.DT
    sig = 1 / (1 + np.exp(-b6.T_GRID))
    K = b6.eps_density(b6.H_GRID[:, None] - c["alpha"] * b6.T_GRID[None, :],
                       np.sqrt(c["tau_sq"]), df)
    return np.vstack([K @ (ft * (1 - sig)), K @ (ft * sig)])


def main():
    t0 = time.time()
    rows = []
    for mix, (p, s0) in MIXES.items():
        rng = np.random.default_rng(0)
        m1 = np.sqrt((1 - s0 ** 2) * (1 - p) / p); m2 = -p * m1 / (1 - p)
        z = rng.random(1_000_000) < p
        sk = float(skew(np.where(z, m1, m2) + s0 * rng.normal(size=z.size)))
        for df in (None, 8):
            for c in b6.CONFIGS:
                w = joint_truth(c, mix, df) * b6.DH
                tp = b6.truth_params(c, 3.0)

                def negll(x):
                    return -float(np.sum(w * np.log(np.maximum(b6.joint(x), 1e-300))))
                best = None
                for a0 in (1.0, 0.8, 0.6):
                    for l0 in (1.0, 3.0, 8.0):
                        x0 = tp.copy(); x0[3] = a0; x0[2] = l0
                        r = minimize(negll, x0, method="Nelder-Mead",
                                     options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 6000})
                        if best is None or r.fun < best.fun:
                            best = r
                rows.append({"mix": mix, "skewness": sk, "eps_df": df or "gauss", **c,
                             "alpha_pseudo": best.x[3], "bias": best.x[3] - c["alpha"],
                             "lambda_pseudo": best.x[2]})
            print(f"  {mix} df={df} ({time.time()-t0:.0f}s)", flush=True)
    q3 = pd.DataFrame(rows)
    v = (q3.groupby(["mix", "eps_df"], sort=False).bias.apply(lambda b: b.abs().max())
         .rename("worst_abs_bias").reset_index())
    v["verdict"] = np.where(v.worst_abs_bias < b6.TOL, "ROBUST", "FRAGILE")
    print(q3.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(v.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    with pd.ExcelWriter(b6.RESULTS / "b6b_shape_family_misspec.xlsx") as wr:
        q3.to_excel(wr, sheet_name="pseudo_true", index=False)
        v.to_excel(wr, sheet_name="verdict", index=False)


if __name__ == "__main__":
    main()
