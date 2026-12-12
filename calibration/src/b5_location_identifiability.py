"""Does the LOCATION channel (mean of theta_hat + Platt intercept) identify alpha?

b2_identifiability_proof.py counted 3 unknowns (s^2, alpha, tau^2) against 2
observables (V, Platt slope) -- but it fixed the prior mean at 0. Assumption 1 of the
paper has theta* ~ N(mu, s^2). With the deficit model theta_hat = alpha theta* + eps:

    observables  m = E theta_hat = alpha mu,  V = alpha^2 s^2 + tau^2,
                 a = k / D,  b = mu (1 - alpha k) / D
                 (k = alpha s^2 / V,  v^2 = s^2 - alpha^2 s^4 / V,  D = sqrt(1 + pi v^2 / 8))
    unknowns     mu, alpha, s^2, tau^2

4 equations, 4 unknowns. Closed-form inversion (probit approximation):

    c1 := alpha k = m / (m + b/a)              (= alpha^2 s^2 / V)
    tau^2 = V (1 - c1)                         <- no alpha needed
    c2 := alpha^2 s^2 (1 - c1) = V c1 (1 - c1)
    a = c1 / sqrt(alpha^2 + pi c2 / 8)  =>  alpha = sqrt(c1^2 / a^2 - pi c2 / 8)

At mu = 0, m = b = 0 and both location equations vanish: back to b2's 3-vs-2.

This script answers three questions, fixed before looking at the output:

  A1  Under the probit approximation, does the inversion recover (alpha, s^2, tau^2, mu)
      exactly for mu != 0?  (sanity of the algebra)
  A3  Under the EXACT model (posterior mean by Gauss-Hermite, population Platt fit
      against the exact P(y=1|theta_hat)), how biased is the inversion?  This is the
      location-channel analogue of the probit floor.
  A2  With finite n, how many samples does it take to tell alpha < 1 from alpha = 1,
      as a function of |mu|?  Same yardstick as the paper's curvature-channel
      sample-size analysis (1 SE), so the two
      loopholes (curvature, location) can be compared directly.

The four (alpha, s^2, tau^2) configurations are Table 3's (same V and same slope at
mu = 0); the same mu is then given to all four.

Run from repo root::

    uv run python calibration/src/b5_location_identifiability.py
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

_HERE = pathlib.Path(__file__).resolve().parent
RESULTS = _HERE.parent / "results" / "b5_location"

CONFIGS = [  # Table 3 of the paper (b2_identifiability_proof.py output)
    {"alpha": 1.0, "s_sq": 2.000, "tau_sq": 1.000},
    {"alpha": 0.8, "s_sq": 2.681, "tau_sq": 1.284},
    {"alpha": 0.6, "s_sq": 4.000, "tau_sq": 1.560},
    {"alpha": 0.4, "s_sq": 7.393, "tau_sq": 1.817},
]
MUS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
N_MC = (20_000, 100_000)
REPS = 200
P8 = np.pi / 8.0

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / np.sqrt(2.0 * np.pi)


# ── model ──────────────────────────────────────────────────────────────────
def posterior(alpha, s_sq, tau_sq, mu, th):
    """theta* | theta_hat: mean and variance (jointly Gaussian)."""
    V = alpha ** 2 * s_sq + tau_sq
    k = alpha * s_sq / V
    return mu + k * (th - alpha * mu), s_sq - alpha ** 2 * s_sq ** 2 / V


def probit_observables(alpha, s_sq, tau_sq, mu):
    V = alpha ** 2 * s_sq + tau_sq
    k = alpha * s_sq / V
    v2 = s_sq - alpha ** 2 * s_sq ** 2 / V
    D = np.sqrt(1.0 + P8 * v2)
    return {"m": alpha * mu, "V": V, "a": k / D, "b": mu * (1.0 - alpha * k) / D}


def invert(m, V, a, b):
    """Location-channel inversion. Returns dict; NaN where it has no valid solution."""
    out = {"alpha_hat": np.nan, "s_sq_hat": np.nan, "tau_sq_loc": np.nan, "mu_hat": np.nan}
    if not np.isfinite(m) or a <= 0 or m == 0:
        return out
    denom = m + b / a
    if denom == 0:
        return out
    c1 = m / denom
    if not (0.0 < c1 < 1.0):
        return out
    c2 = V * c1 * (1.0 - c1)
    disc = c1 ** 2 / a ** 2 - P8 * c2
    out["tau_sq_loc"] = V * (1.0 - c1)
    if disc <= 0:
        return out
    al = np.sqrt(disc)
    out.update(alpha_hat=al, s_sq_hat=V * c1 / al ** 2, mu_hat=m / al)
    return out


def tau_sq_current(V, a):
    """The paper's estimator (Cor. 2): solve T^2 = 1/A^2 + pi tau^2/(8A), T = 1/a."""
    T = 1.0 / a
    if T <= 1.0:
        return np.nan
    lo, hi = 0.0, V * (1 - 1e-12)
    for _ in range(200):
        t = 0.5 * (lo + hi)
        A = (V - t) / V
        if 1.0 / A ** 2 + P8 * t / A < T ** 2:
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


# ── A3: exact-model population observables ────────────────────────────────
def exact_population(alpha, s_sq, tau_sq, mu):
    """Population (m, V, a, b) where (a, b) is the population Platt fit against the
    exact P(y=1 | theta_hat) = E[sigmoid(theta*) | theta_hat] (no probit approx)."""
    V = alpha ** 2 * s_sq + tau_sq
    m = alpha * mu
    th = m + np.sqrt(V) * GH_X                       # quadrature nodes over theta_hat
    pm, pv = posterior(alpha, s_sq, tau_sq, mu, th)
    z = pm[:, None] + np.sqrt(pv) * GH_X[None, :]
    p = (GH_W[None, :] / (1.0 + np.exp(-z))).sum(axis=1)  # exact P(y=1 | theta_hat)

    def nll(w):
        u = w[0] * th + w[1]
        return float(np.sum(GH_W * (p * np.logaddexp(0, -u) + (1 - p) * np.logaddexp(0, u))))

    pr = probit_observables(alpha, s_sq, tau_sq, mu)
    res = minimize(nll, x0=[pr["a"], pr["b"]], method="BFGS", options={"gtol": 1e-12})
    return {"m": m, "V": V, "a": float(res.x[0]), "b": float(res.x[1])}


# ── A2: finite sample ──────────────────────────────────────────────────────
def platt_newton(x, y, w0=(0.5, 0.0), iters=50):
    """Unregularised 2-parameter logistic fit by Newton (float64)."""
    w = np.array(w0, dtype=np.float64)
    X = np.column_stack([x, np.ones_like(x)])
    for _ in range(iters):
        u = X @ w
        p = 1.0 / (1.0 + np.exp(-u))
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def simulate_once(rng, alpha, s_sq, tau_sq, mu, n):
    ts = rng.normal(mu, np.sqrt(s_sq), n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-ts))).astype(np.float64)
    th = alpha * ts + rng.normal(0.0, np.sqrt(tau_sq), n)
    a, b = platt_newton(th, y)
    m, V = float(th.mean()), float(th.var())
    out = invert(m, V, a, b)
    out["tau_sq_cur"] = tau_sq_current(V, a)
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # A1 + A3
    rows = []
    for mu in MUS:
        for c in CONFIGS:
            pr = probit_observables(**c, mu=mu)
            ex = exact_population(**c, mu=mu)
            ip, ie = invert(**pr), invert(**ex)
            rows.append({
                "mu": mu, **c,
                "tau_sq_oracle": (1 - c["alpha"]) ** 2 * c["s_sq"] + c["tau_sq"],
                "probit_alpha_hat": ip["alpha_hat"], "probit_tau_sq_loc": ip["tau_sq_loc"],
                "exact_m": ex["m"], "exact_a": ex["a"], "exact_b": ex["b"],
                "exact_alpha_hat": ie["alpha_hat"], "exact_tau_sq_loc": ie["tau_sq_loc"],
                "exact_tau_sq_cur": tau_sq_current(ex["V"], ex["a"]),
            })
    pop = pd.DataFrame(rows)

    print("=" * 96)
    print("A1/A3  population: probit-approx inversion (should be exact) vs exact-model inversion")
    print("=" * 96)
    print(pop[["mu", "alpha", "tau_sq", "tau_sq_oracle", "probit_alpha_hat",
               "exact_alpha_hat", "exact_tau_sq_loc", "exact_tau_sq_cur"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # A2
    mc = []
    for mu in MUS:
        if mu == 0.0:
            continue
        for c in CONFIGS:
            for n in N_MC:
                rng = np.random.default_rng(
                    hash((mu, c["alpha"], n)) % (2 ** 32))
                for r in range(REPS):
                    o = simulate_once(rng, **c, mu=mu, n=n)
                    mc.append({"mu": mu, "alpha": c["alpha"], "n": n, "rep": r, **o})
        print(f"  MC mu={mu} done ({time.time() - t0:.0f}s)")
    mc = pd.DataFrame(mc)

    summ = (mc.groupby(["mu", "alpha", "n"])
            .agg(alpha_hat_mean=("alpha_hat", "mean"), alpha_hat_sd=("alpha_hat", "std"),
                 alpha_hat_nan=("alpha_hat", lambda s: s.isna().mean()),
                 tau_loc_median=("tau_sq_loc", "median"),
                 tau_cur_median=("tau_sq_cur", "median"))
            .reset_index())

    # detection: separation of population (exact-model) alpha_hat from alpha=1's,
    # against the MC SD at n; n_req for 1 SE (same yardstick as the curvature channel)
    det = []
    for mu in MUS[1:]:
        ref = pop[(pop.mu == mu) & (pop.alpha == 1.0)].exact_alpha_hat.iloc[0]
        for al in (0.8, 0.6, 0.4):
            sep = abs(pop[(pop.mu == mu) & (pop.alpha == al)].exact_alpha_hat.iloc[0] - ref)
            for n in N_MC:
                s = summ[(summ.mu == mu) & (summ.n == n) & summ.alpha.isin([1.0, al])]
                sd = float(np.sqrt(np.mean(s.alpha_hat_sd ** 2)))
                nanf = float(s.alpha_hat_nan.max())
                det.append({"mu": mu, "alpha": al, "n": n, "pop_separation": sep,
                            "pooled_sd": sd, "max_nan_frac": nanf,
                            "n_req_1se": n * (sd / sep) ** 2 if sep > 0 else np.inf})
    det = pd.DataFrame(det)

    print("\n" + "=" * 96)
    print("A2  finite sample: alpha_hat by Monte Carlo (REPS=%d)" % REPS)
    print("=" * 96)
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nDetection of alpha<1 vs alpha=1 (1 SE). Curvature route (L1) for reference:"
          " n_req = 1,750,000 / 317,000 / 94,900 for alpha = 0.8 / 0.6 / 0.4")
    print(det.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    with pd.ExcelWriter(RESULTS / "b5_location_identifiability.xlsx") as w:
        pop.to_excel(w, sheet_name="population", index=False)
        summ.to_excel(w, sheet_name="mc_summary", index=False)
        det.to_excel(w, sheet_name="detection", index=False)
        mc.to_excel(w, sheet_name="mc_raw", index=False)
    print(f"\nwrote {RESULTS / 'b5_location_identifiability.xlsx'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
