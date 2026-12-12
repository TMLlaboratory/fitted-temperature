"""Can a representation deficit be DETECTED without theta*?

b1_honest_validation.py showed the observable estimator is trustworthy only when the representation
that generated theta* and the one estimating it agree. That is a scope statement
with no way to check it in practice -- a practitioner has neither theta* nor a
second representation to compare against. If the failure can be flagged from the
classifier's own outputs, the negative result turns into a usable rule.

WHY THE OBVIOUS DIAGNOSTICS CANNOT WORK. Under prior shrinkage
    a_hat = a* + eps,        Var(a_hat) = s^2 + tau^2
and under a representation deficit
    a_hat = alpha a* + eps', alpha < 1.
Both are linear, so both leave the reliability curve sigmoid-shaped and both are
absorbed into a single fitted temperature. Nothing in the shape of the calibration
curve separates them, which is exactly why the estimator fails silently. A
detector has to use something the calibration curve does not see.

THE ONE THING THAT DIFFERS: how many mistakes the classifier actually makes.
Fitting (T, V) pins down (s^2, tau^2), and those imply a predicted error rate

    predicted = E_a[ q(a) 1(a<=0) + (1-q(a)) 1(a>0) ],
    q(a) = P(y=1 | a_hat=a) = sigmoid( m(a) / sqrt(1 + pi v^2/8) )

which can be compared with the error rate actually observed on the calibration
split. A deficit inflates the true noise while the fitted tau underestimates it,
so the classifier misses more often than its own fitted parameters allow.
The ratio actual/predicted needs only a_hat and the labels: fully observable.

Also recorded, all observable, as rivals: when T crosses 1, the spread of T across
columns, the Platt intercept, and the fraction of columns where tau-hat is
undefined.

PRE-REGISTERED. A diagnostic counts only if it (D1) separates matched from
mismatched, (D2) still does so WITHIN a band of the true tau^2 -- otherwise it is
reading off the noise level rather than the deficit, an easy mistake to make --
and (D3) predicts the estimator's error better than the
noise level alone.

Run from repo root::

    uv run python calibration/src/b2_detect_mismatch.py --smoke
    uv run python calibration/src/b2_detect_mismatch.py
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent / "O(logM)"))

import linear_codes as lc  # noqa: E402
from b4_epoch_sweep_cifar100 import DEVICE, Trunk, _multiclass_nll  # noqa: E402
from b0_realfeature_validation import (  # noqa: E402
    T_TEACH_GRID, build_pstar, check_validity, infer, train,
)
from b1_honest_validation import (  # noqa: E402
    CONDITIONS, DATASETS, EPOCH_RULE_MIN_FRAC_T_ABOVE_1, SEEDS, STUDENT_EPOCHS,
    TEACHER_EPOCHS, load_views,
)
from logit_noise_numerics import (  # noqa: E402
    center_logits, fit_platt, fit_temperature, group_logit, residual_tau,
    tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b2_detect"

# Pre-registered thresholds, fixed before any diagnostic was computed.
CRITERIA = {
    "d1_separation_min": 1.5,      # mismatched / matched, in the diagnostic
    "d2_within_band_min": 1.3,     # same, inside one band of the true tau^2
    "d3_r2_gain_min": 0.15,        # R^2 added over log(tau^2) alone
}
TAU_BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0)]


def predicted_error_rate(a: np.ndarray, tau_sq: float, var_hat: float,
                         mean_a: float) -> float:
    """Error rate the FITTED logit-noise model implies for thresholding a_hat at 0.

    With a_hat = a* + eps, a* ~ N(mean_a, s^2), eps ~ N(0, tau^2) and y|a* ~
    Bern(sigmoid(a*)), the posterior mean of a* given a_hat is the shrinkage
    m = mean_a + A (a_hat - mean_a), A = s^2/(s^2+tau^2) = (V - tau^2)/V, and the
    MacKay/probit approximation gives P(y=1|a_hat) = sigmoid(m / sqrt(1+pi v^2/8))
    with v^2 = tau^2 A. Everything here comes from the fit, never from theta*.
    """
    if not np.isfinite(tau_sq) or tau_sq <= 0 or tau_sq >= var_hat:
        return np.nan
    A = (var_hat - tau_sq) / var_hat
    v_sq = tau_sq * A
    m = mean_a + A * (a - mean_a)
    q = 1.0 / (1.0 + np.exp(-m / np.sqrt(1.0 + np.pi * v_sq / 8.0)))
    return float(np.mean(np.where(a > 0, 1.0 - q, q)))


def run_cell(dataset: str, condition: str, seed: int, te: int, se: int,
             verbose: bool = True) -> pd.DataFrame:
    cfg = DATASETS[dataset]
    M = cfg["M"]
    torch.manual_seed(seed)
    d = load_views(dataset, condition, seed)
    T_, S_ = d["teacher"], d["student"]

    teacher = Trunk(T_["Xtr"].shape[1], M).to(DEVICE)
    best = train(teacher, T_["Xtr"], torch.from_numpy(d["ytr"]), nn.CrossEntropyLoss(),
                 te, seed, val=lambda m: _multiclass_nll(infer(m, T_["Xval"]), d["yval"]))
    teacher.load_state_dict(best[2])
    z_t = {k: infer(teacher, T_[f"X{k}"]) for k in ("tr", "val", "cal", "test")}

    chosen = None
    for T in T_TEACH_GRID:
        if check_validity(build_pstar(z_t["cal"], T), z_t["cal"])["valid"]:
            chosen = T
            break
    if chosen is None:
        raise RuntimeError(f"{dataset}/{condition}/seed{seed}: no valid T_teach")

    p_star = {k: build_pstar(z_t[k], chosen) for k in z_t}
    theta_star = {k: center_logits(np.log(np.clip(p_star[k], 1e-300, None)))
                  for k in p_star}
    rng = np.random.default_rng(9_000 + seed)
    y_new = {k: np.array([rng.choice(M, p=p) for p in p_star[k]]) for k in p_star}

    n, k_ = cfg["code"]
    code = lc.make_code(lc.bch_code(n, k_), M, seed=0)
    student = Trunk(S_["Xtr"].shape[1], code.shape[1]).to(DEVICE)
    rows = []

    def measure(ep, model):
        a_hat = infer(model, S_["Xcal"]).astype(np.float64)
        recs = []
        for j in range(code.shape[1]):
            mask = code[:, j].astype(bool)
            a = a_hat[:, j]
            y_bin = mask[y_new["cal"]].astype(np.float64)
            V = float(np.var(a))
            mean_a = float(np.mean(a))
            T_nll = fit_temperature(a, y_bin)
            w, b = fit_platt(a, y_bin)
            tau2_obs = float(tau_sq_from_T_and_var(1.0 / w if w > 0 else np.inf, V))

            # ---- the diagnostic: observed vs model-implied error rate ----------
            pred_err = predicted_error_rate(a, tau2_obs, V, mean_a)
            act_err = float(np.mean((a > 0) != (y_bin > 0.5)))

            # ---- oracle scoring, for grading the diagnostic only ---------------
            a_star = group_logit(theta_star["cal"], mask)
            tau2_oracle = residual_tau(a, a_star) ** 2
            recs.append({
                "T_nll": T_nll, "platt_b": b, "var_hat": V,
                "tau2_obs": tau2_obs, "tau2_oracle": tau2_oracle,
                "pred_err": pred_err, "act_err": act_err,
                "undef": float(not np.isfinite(tau2_obs)),
                "relerr_obs": abs(tau2_obs - tau2_oracle) / tau2_oracle,
                "shrink_slope": float(np.polyfit(a_star, a, 1)[0]),  # oracle-only
            })
        r = pd.DataFrame(recs)
        fin = r[np.isfinite(r.pred_err) & (r.pred_err > 0)]
        rows.append({
            "dataset": dataset, "condition": condition, "seed": seed, "epoch": ep,
            "T_frac_above_1": float((r.T_nll > 1).mean()),
            # ---- OBSERVABLE diagnostics (no theta*) --------------------------
            "err_ratio": float(np.median(fin.act_err / fin.pred_err)) if len(fin) else np.nan,
            "err_gap": float(np.median(fin.act_err - fin.pred_err)) if len(fin) else np.nan,
            "T_spread": float(r.T_nll.std() / max(r.T_nll.median(), 1e-9)),
            "platt_b_abs": float(np.median(np.abs(r.platt_b))),
            "undef_frac": float(r.undef.mean()),
            "act_err_median": float(r.act_err.median()),
            # ---- oracle quantities, used ONLY to grade the diagnostics -------
            "tau2_oracle_median": float(r.tau2_oracle.median()),
            "relerr_obs": float(np.nanmedian(r.relerr_obs)),
            "shrink_slope": float(r.shrink_slope.median()),
        })

    train(student, S_["Xtr"], torch.from_numpy(code[y_new["tr"]].astype(np.float32)),
          nn.BCEWithLogitsLoss(), se, seed, per_epoch=measure)
    out = pd.DataFrame(rows)
    if verbose:
        ok = out[out.T_frac_above_1 >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1]
        if len(ok):
            print(f"    {dataset:9s} {condition:15s} seed{seed}: "
                  f"err_ratio={ok.err_ratio.median():.3f} "
                  f"shrink={ok.shrink_slope.median():.3f} "
                  f"relerr={ok.relerr_obs.median():.3f}", flush=True)
        else:
            print(f"    {dataset:9s} {condition:15s} seed{seed}: never in regime",
                  flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    seeds = (0,) if args.smoke else SEEDS
    te, se = (4, 4) if args.smoke else (TEACHER_EPOCHS, STUDENT_EPOCHS)
    datasets = ("cifar10",) if args.smoke else tuple(DATASETS)
    print(f"device={DEVICE}  seeds={list(seeds)}  te={te} se={se}\n")

    t0, parts = time.time(), []
    for ds in datasets:
        for cond in CONDITIONS:
            if cond == "cross-backbone" and DATASETS[ds]["mobilenet"] is None:
                continue
            for s in seeds:
                parts.append(run_cell(ds, cond, s, te, se))
    df = pd.concat(parts, ignore_index=True)
    tag = "_smoke" if args.smoke else ""
    df.to_excel(RESULTS / f"b2_detect_raw{tag}.xlsx", index=False)
    if not args.smoke:
        _verdict(df)
        _plot(df)
    print(f"\nWrote {RESULTS}  ({time.time() - t0:.0f}s)")


def _verdict(df: pd.DataFrame) -> None:
    d = df[(df.T_frac_above_1 >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1)
           & df.err_ratio.notna()].copy()
    d["mm"] = (d.condition != "matched").astype(float)
    print("\n" + "=" * 92)
    print("CAN A REPRESENTATION DEFICIT BE SEEN WITHOUT theta*?")
    print("=" * 92)
    print("\nPer condition (in-regime epochs; err_ratio is the observable diagnostic):\n")
    t = d.groupby(["dataset", "condition"]).agg(
        n=("epoch", "size"),
        err_ratio=("err_ratio", "median"), T_spread=("T_spread", "median"),
        platt_b=("platt_b_abs", "median"), undef=("undef_frac", "median"),
        tau2=("tau2_oracle_median", "median"),
        shrink=("shrink_slope", "median"), relerr=("relerr_obs", "median"))
    print(t.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\n  shrink = slope of a_hat on a*; needs theta*, shown only to confirm the")
    print("  conditions really do differ in representation adequacy (1.0 = adequate).")

    cands = ["err_ratio", "T_spread", "platt_b_abs", "undef_frac"]
    print("\n" + "-" * 92)
    print("D1  separation, mismatched / matched:")
    d1 = {}
    for c in cands:
        mm = d[d.mm == 1][c].median()
        ma = d[d.mm == 0][c].median()
        d1[c] = float(mm / ma) if ma not in (0.0,) and np.isfinite(ma) else np.nan
        print(f"     {c:14s} matched {ma:8.4f}   mismatched {mm:8.4f}   "
              f"ratio {d1[c]:6.2f}")

    print("\nD2  the same ratio INSIDE one band of the true tau^2")
    print("    (a diagnostic that only tracks the noise level fails here):")
    d2 = {c: [] for c in cands}
    for lo, hi in TAU_BANDS:
        s = d[(d.tau2_oracle_median > lo) & (d.tau2_oracle_median <= hi)]
        if s.mm.nunique() < 2 or len(s) < 20:
            continue
        line = f"     tau^2 ({lo},{hi}]  n={len(s):4d}  "
        for c in cands:
            ma, mm = s[s.mm == 0][c].median(), s[s.mm == 1][c].median()
            rr = float(mm / ma) if ma else np.nan
            d2[c].append(rr)
            line += f"{c}={rr:5.2f}  "
        print(line)

    print("\nD3  does it predict the estimator's error beyond the noise level?")
    y = np.log(d.relerr_obs.clip(1e-6))
    X0 = np.column_stack([np.ones(len(d)), np.log(d.tau2_oracle_median)])
    b0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    r2_0 = 1 - np.sum((y - X0 @ b0) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"     baseline  log(tau^2) only                      R^2 = {r2_0:.3f}")
    d3 = {}
    for c in cands:
        X = np.column_stack([X0, d[c].values])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2 = 1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2)
        d3[c] = r2 - r2_0
        print(f"     + {c:14s} R^2 = {r2:.3f}   gain {d3[c]:+.3f}")
    Xm = np.column_stack([X0, d.mm.values])
    bm, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    r2m = 1 - np.sum((y - Xm @ bm) ** 2) / np.sum((y - y.mean()) ** 2)
    print(f"     + {'TRUE mismatch':14s} R^2 = {r2m:.3f}   gain {r2m - r2_0:+.3f}  "
          f"<- the ceiling an observable diagnostic could reach")

    print("-" * 92)
    best, verdict = None, []
    for c in cands:
        ok1 = np.isfinite(d1[c]) and (d1[c] >= CRITERIA["d1_separation_min"]
                                      or d1[c] <= 1 / CRITERIA["d1_separation_min"])
        band = [v for v in d2[c] if np.isfinite(v)]
        ok2 = bool(band) and all(v >= CRITERIA["d2_within_band_min"]
                                 or v <= 1 / CRITERIA["d2_within_band_min"]
                                 for v in band)
        ok3 = d3[c] >= CRITERIA["d3_r2_gain_min"]
        verdict.append((c, ok1, ok2, ok3))
        print(f"  {c:14s} D1 {'PASS' if ok1 else 'FAIL'}  "
              f"D2 {'PASS' if ok2 else 'FAIL'}  D3 {'PASS' if ok3 else 'FAIL'}")
        if ok1 and ok2 and ok3:
            best = c
    print("-" * 92)
    if best:
        print(f"VERDICT: '{best}' detects a representation deficit from observable")
        print( "         quantities alone. The estimator can carry an applicability test.")
    else:
        print("VERDICT: no candidate passes all three. A representation deficit is NOT")
        print("         detectable this way, and the scope condition (S3) stays")
        print("         unverifiable in practice -- which must be stated as such.")
    print("=" * 92)


def _plot(df: pd.DataFrame) -> None:
    d = df[(df.T_frac_above_1 >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1)
           & df.err_ratio.notna()].copy()
    d["mm"] = d.condition != "matched"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

    ax = axes[0]
    for lab, g in d.groupby(d.mm.map({False: "matched", True: "mismatched"})):
        ax.scatter(g.err_ratio, g.relerr_obs, s=12, alpha=0.5, label=lab)
    ax.set_xlabel("observable diagnostic:  actual / model-implied error rate")
    ax.set_ylabel(r"relative error in $\hat\tau^2$")
    ax.set_yscale("log")
    ax.axvline(1.0, color="k", ls=":", lw=0.9)
    ax.set_title("does the observable diagnostic track the failure?", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    for lab, g in d.groupby(d.mm.map({False: "matched", True: "mismatched"})):
        ax.scatter(g.tau2_oracle_median, g.err_ratio, s=12, alpha=0.5, label=lab)
    ax.set_xscale("log")
    ax.set_xlabel(r"true $\tau^2$")
    ax.set_ylabel("actual / model-implied error rate")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_title("separation must survive at fixed noise level\n"
                 "(vertical gap between the clouds, not left-right)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    fig.suptitle("Detecting a representation deficit without access to "
                 r"$\theta^*$", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"fig_b2_detect.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
