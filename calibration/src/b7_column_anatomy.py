"""What do real code columns actually look like? (mu, delta, alpha, shape of theta*)

b5c_location_robustness.py injected breaks whose SIZES were set by analogy:
the residual mean in Table resid is mean(theta_hat - theta*) = (alpha-1) mu + delta, not
delta itself, and the shape of theta* was never measured. In the semi-synthetic setting
theta* is known, so every quantity of the affine-deficit model can be MEASURED per column:

    mu     = mean(theta*),  s^2 = var(theta*),  skew / excess kurtosis of theta*
    alpha  = cov(theta_hat, theta*) / var(theta*)        (== b2's shrink_slope)
    delta  = mean(theta_hat) - alpha mu
    tau^2  = var(theta_hat - alpha theta* - delta)       (structural noise)
    tau^2_oracle = var(theta_hat - theta*)               (the paper's estimand)
    observables m, V, Platt (w, b); location-channel inversion alpha_loc

This re-runs the b1 pipeline UNCHANGED (b1_honest_validation.run_cell) and only taps the
per-column values through wrappers around three functions it calls; b1's own outputs are
not written. Same 25 model pairs (2 datasets x conditions x 5 seeds), ~26 min.

Pre-registered questions (fixed before the run; unit = model pair, in-regime epochs =
epochs where >=95% of columns have T > 1, per-pair median over those epochs):

  Qa  Where do real columns sit? Distribution of |mu|, |delta|, skew(theta*), alpha by
      dataset x condition.
  Qb  Are real breaks as large as the ones that broke the location channel in b5c?
      Fraction of in-regime columns with |delta| >= 0.03, and with |skew(theta*)| >= the
      b5c 'skewed' prior's skewness (computed below).
  Qc  Does the location inversion alpha_loc track the true alpha across pairs?
      Spearman(alpha_loc, alpha) over n=22 pairs; and separation matched vs mismatched.
  Qd  Does the Platt intercept explain the mismatch indicator (b2's 45%) BECAUSE of the
      location channel? Correlation of pair-level |b| with alpha, with and without the
      dataset term.

Run from repo root::

    uv run python calibration/src/b7_column_anatomy.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import b1_honest_validation as b1  # noqa: E402
from b5_location_identifiability import invert  # noqa: E402

RESULTS = _HERE.parent / "results" / "b7_anatomy"
CTX: dict = {}
ROWS: list[dict] = []
_last: dict = {}

_orig_fit_platt = b1.fit_platt
_orig_fit_temperature = b1.fit_temperature
_orig_resid = b1.residual_diagnostics
_orig_train = b1.train


def _fit_platt(a, y):
    w, b = _orig_fit_platt(a, y)
    _last["w"], _last["b"] = w, b
    return w, b


def _fit_temperature(a, y):
    T = _orig_fit_temperature(a, y)
    _last["T_nll"] = T
    return T


def _resid(r, a_star):
    out = _orig_resid(r, a_star)
    a = np.asarray(r, np.float64) + np.asarray(a_star, np.float64)
    ts = np.asarray(a_star, np.float64)
    mu, s2 = float(ts.mean()), float(ts.var())
    alpha = float(np.cov(a, ts, bias=True)[0, 1] / s2)
    m, V = float(a.mean()), float(a.var())
    delta = m - alpha * mu
    loc = invert(m, V, _last.get("w", np.nan), _last.get("b", np.nan))
    ROWS.append({
        **CTX, "col": CTX["col_counter"] % CTX["ncols"],
        "mu": mu, "s_sq": s2, "skew_theta": float(skew(ts)),
        "exkurt_theta": float(kurtosis(ts, fisher=True)),
        "alpha": alpha, "delta": delta,
        "tau_sq_struct": float(np.var(a - alpha * ts - delta)),
        "tau_sq_oracle": float(np.var(a - ts)),
        "m": m, "V": V, "platt_w": _last.get("w"), "platt_b": _last.get("b"),
        "T_nll": _last.get("T_nll"),
        "alpha_loc": loc["alpha_hat"], "tau_sq_loc": loc["tau_sq_loc"],
        "resid_mean": out["resid_mean"],
    })
    CTX["col_counter"] += 1
    return out


def _train(model, X, y, loss, epochs, seed, per_epoch=None, **kw):
    if per_epoch is None:
        return _orig_train(model, X, y, loss, epochs, seed, **kw)

    def wrapped(ep, mdl):
        CTX["epoch"] = ep
        return per_epoch(ep, mdl)
    return _orig_train(model, X, y, loss, epochs, seed, per_epoch=wrapped, **kw)


b1.fit_platt = _fit_platt
b1.fit_temperature = _fit_temperature
b1.residual_diagnostics = _resid
b1.train = _train


def phase_c_skewed_skewness() -> float:
    """Skewness of the b5c 'skewed' prior shape (weights 0.3/0.7, s0=0.5)."""
    rng = np.random.default_rng(0)
    p, s0 = 0.3, 0.5
    m1 = np.sqrt((1 - s0 ** 2) * (1 - p) / p)
    m2 = -p * m1 / (1 - p)
    comp = rng.random(2_000_000) < p
    return float(skew(np.where(comp, m1, m2) + s0 * rng.normal(size=comp.size)))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ds, cfg in b1.DATASETS.items():
        ncols = cfg["code"][0]
        for cond in b1.CONDITIONS:
            if cond == "cross-backbone" and cfg["mobilenet"] is None:
                continue
            for s in b1.SEEDS:
                CTX.update(dataset=ds, condition=cond, seed=s, ncols=ncols,
                           col_counter=0, epoch=None)
                b1.run_cell(ds, cond, s, b1.TEACHER_EPOCHS, b1.STUDENT_EPOCHS)
                print(f"  {ds} {cond} seed{s} done ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(ROWS).to_parquet(RESULTS / "b7_columns_partial.parquet")
    cols = pd.DataFrame(ROWS)
    cols.to_parquet(RESULTS / "b7_columns.parquet")
    print(f"wrote {len(cols)} column-epoch rows ({time.time() - t0:.0f}s)")
    analyse(cols)


def analyse(cols: pd.DataFrame) -> None:
    key = ["dataset", "condition", "seed"]
    frac = cols.groupby(key + ["epoch"]).T_nll.apply(lambda t: (t > 1).mean()).rename("frac")
    cols = cols.join(frac, on=key + ["epoch"])
    reg = cols[cols.frac >= 0.95].copy()
    reg["abs_mu"], reg["abs_delta"], reg["abs_skew"] = (
        reg.mu.abs(), reg.delta.abs(), reg.skew_theta.abs())
    reg["abs_b"] = reg.platt_b.abs()
    sk_c = phase_c_skewed_skewness()

    # Qa/Qb at column level (descriptive), then pair level
    print("\nQa  in-regime columns, medians by dataset x condition")
    qa = reg.groupby(["dataset", "condition"])[
        ["abs_mu", "abs_delta", "abs_skew", "exkurt_theta", "alpha"]].median()
    print(qa.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\nQb  'skewed' prior skewness = {sk_c:.3f}")
    qb = reg.groupby("dataset").agg(
        frac_delta_ge_003=("abs_delta", lambda d: (d >= 0.03).mean()),
        frac_skew_ge_phaseC=("abs_skew", lambda d: (d >= sk_c).mean()),
        frac_abs_mu_ge_025=("abs_mu", lambda d: (d >= 0.25).mean()))
    print(qb.to_string(float_format=lambda x: f"{x:.3f}"))

    pair = (reg.groupby(key)[["alpha", "alpha_loc", "abs_b", "abs_mu", "abs_delta",
                              "abs_skew"]].median().reset_index())
    pair["mismatch"] = (pair.condition != "matched").astype(float)
    from scipy.stats import spearmanr
    rho = spearmanr(pair.alpha_loc, pair.alpha, nan_policy="omit")
    print(f"\nQc  n={len(pair)} pairs; Spearman(alpha_loc, alpha) = {rho.statistic:.3f} "
          f"(p={rho.pvalue:.3g}); alpha_loc NaN pairs = {pair.alpha_loc.isna().sum()}")
    print(pair.groupby(["dataset", "condition"])[["alpha", "alpha_loc"]].median()
          .to_string(float_format=lambda x: f"{x:.3f}"))

    import numpy.linalg as la
    def r2(X, yv):
        X = np.column_stack([np.ones(len(yv))] + X)
        beta = la.lstsq(X, yv, rcond=None)[0]
        res = yv - X @ beta
        return 1 - res.var() / yv.var()
    ds_ind = (pair.dataset == "cifar10").astype(float).values
    print("\nQd  pair-level R^2 of alpha on |b|:")
    print(f"    |b| alone        {r2([pair.abs_b.values], pair.alpha.values):.3f}")
    print(f"    dataset alone    {r2([ds_ind], pair.alpha.values):.3f}")
    print(f"    |b| + dataset    {r2([pair.abs_b.values, ds_ind], pair.alpha.values):.3f}")
    print(f"    |mu| alone       {r2([pair.abs_mu.values], pair.alpha.values):.3f}")

    with pd.ExcelWriter(RESULTS / "b7_column_anatomy.xlsx") as w:
        qa.reset_index().to_excel(w, sheet_name="Qa", index=False)
        qb.reset_index().to_excel(w, sheet_name="Qb", index=False)
        pair.to_excel(w, sheet_name="pairs", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--analyse":
        analyse(pd.read_parquet(RESULTS / "b7_columns.parquet"))
    else:
        main()
