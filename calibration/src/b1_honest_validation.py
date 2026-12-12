"""Does the observable estimator survive HONEST conditions?

The basic validation (b0_realfeature_validation.py) scores the estimator on real
features against a known theta*, and passes. But that run is easier than it looks
in three ways:

  (1) The teacher and the student read the SAME frozen ResNet-50 features. So
      theta* is, up to the head, inside the student's reach. The residual eps is
      then whatever the student's optimisation leaves behind -- not a
      representation gap. A reviewer will call this circular.
  (2) Variability is reported over 120 epoch x seed points, but those are not 120
      independent draws. There are 3 independent models. That is pseudo-replication
      and the error bars are too small.
  (3) One dataset.

This script fixes all three at once, and adds the negative control that the earlier
runs lacked.

REPRESENTATION MISMATCH is graded, not binary, so the estimator's degradation can
be traced rather than just observed:

    matched         teacher and student both on ResNet-50 PCA[0:256]   (the old design)
    disjoint-pca    teacher on PCA[0:128], student on PCA[128:256]     (no shared coordinate)
    cross-backbone  teacher on MobileNetV2, student on ResNet-50       (different network)

REPLICATION is at the model level. Each seed trains its own teacher and its own
student and contributes EXACTLY ONE number; the spread across seeds is the error
bar. The epoch is picked by a rule that looks only at T (the theory's own
applicability condition), never at the estimator's accuracy, so it is not
selection on the outcome.

NEGATIVE CONTROLS, because a metric can look good while having no power at all.
Three, measuring different things:

    flat-prior      the tau <- T map the manuscript warns about (a real rival method)
    shuffled-col    each column scored against ANOTHER column's oracle tau.
                    This is EXPECTED to be weak and is reported as a diagnostic,
                    not as a criterion: sigma_j across balanced columns is already
                    known to be homogeneous to 3.4%, so
                    there is almost no between-column variance to resolve. What it
                    measures is level recovery, not column resolution.
    wrong-epoch     tau-hat from the LAST epoch scored against THIS epoch's truth.
                    This one has real variance to resolve -- the true tau moves
                    ~1.8x over training (U-shaped) -- so it is the honest power
                    check, and it is the pre-registered criterion C4.

Run from repo root::

    uv run python calibration/src/b1_honest_validation.py --smoke
    uv run python calibration/src/b1_honest_validation.py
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent / "O(logM)"))

import linear_codes as lc  # noqa: E402
from b4_epoch_sweep_cifar100 import (  # noqa: E402
    BATCH, DEVICE, LR, NPCA, N_CAL, N_VAL, WD, Trunk, _multiclass_nll,
)
from b0_realfeature_validation import (  # noqa: E402
    T_TEACH_GRID, build_pstar, check_validity, infer, residual_diagnostics, train,
)
from logit_noise_numerics import (  # noqa: E402
    center_logits, fit_platt, fit_temperature, group_logit, residual_tau,
    tau_from_T, tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b1_honest"
_ROOT = _HERE.parent.parent / "results"

TEACHER_EPOCHS = 40
STUDENT_EPOCHS = 40
SEEDS = (0, 1, 2, 3, 4)            # model-level replication: 5 independent pairs

# Each entry: (dataset, condition) -> how to build the teacher's and student's views.
DATASETS = {
    "cifar100": {
        "M": 100,
        "code": (31, 11),
        "resnet": _ROOT / "real_cifar100" / "cache_resnet50",
        "mobilenet": (_ROOT / "real_cifar100" / "cache" / "cifar100_mobilenet_train.npy",
                      _ROOT / "real_cifar100" / "cache" / "cifar100_mobilenet_test.npy"),
    },
    "cifar10": {
        "M": 10,
        "code": (15, 5),
        "resnet": _ROOT / "real_cifar10" / "cache_resnet50",
        "mobilenet": None,          # not extracted; cross-backbone unavailable here
    },
}
CONDITIONS = ("matched", "disjoint-pca", "cross-backbone")

# ── pre-registered, fixed before any estimate was looked at ──────────────────
# The epoch is chosen by the theory's own applicability condition (T > 1 on
# essentially every column), never by the estimator's error.
EPOCH_RULE_MIN_FRAC_T_ABOVE_1 = 0.95

SUCCESS_CRITERIA = {
    # C1: the estimator still works when the representations genuinely differ.
    #     Relaxed from the matched-condition 0.25 because the task is harder.
    "cross_backbone_rel_err_median_max": 0.35,
    # C2: the flat-prior map stays clearly worse in EVERY condition.
    "flat_over_obs_ratio_min": 2.0,
    # C3: the estimator degrades gracefully rather than collapsing.
    "max_degradation_matched_to_mismatched": 3.0,
    # C4: POWER. tau-hat must TRACK the true tau as it moves over training, not
    #     merely sit near its average. Using the last epoch's estimate for the
    #     current epoch's truth must be clearly worse than using the current one.
    #     If it is not, the estimator is reporting a constant and C1 is vacuous.
    "wrongepoch_over_obs_ratio_min": 2.0,
}


def _pca_views(Xtr_fit: np.ndarray, seed: int, n_comp: int):
    sc = StandardScaler().fit(Xtr_fit)
    pca = PCA(n_comp, random_state=seed).fit(sc.transform(Xtr_fit))
    return lambda X: pca.transform(sc.transform(X)).astype(np.float32)


def load_views(dataset: str, condition: str, seed: int) -> dict:
    """Return the teacher's and the student's feature views over the SAME samples.

    The split (train/val/cal/test) is shared, so p* built from the teacher's view
    lines up sample-by-sample with the student's view. Only the representation
    differs between the two networks.
    """
    cfg = DATASETS[dataset]
    rng = np.random.default_rng(seed)
    Xr_tr = np.load(cfg["resnet"] / "train_feats.npy")
    ytr = np.load(cfg["resnet"] / "train_labels.npy").astype(np.int64)
    Xr_te = np.load(cfg["resnet"] / "test_feats.npy")
    yte = np.load(cfg["resnet"] / "test_labels.npy").astype(np.int64)

    perm = rng.permutation(Xr_tr.shape[0])
    i_val, i_cal, i_tr = perm[:N_VAL], perm[N_VAL:N_VAL + N_CAL], perm[N_VAL + N_CAL:]
    idx = {"tr": i_tr, "val": i_val, "cal": i_cal}

    if condition == "matched":
        p = _pca_views(Xr_tr[i_tr], seed, NPCA)
        tf = sf = (p(Xr_tr), p(Xr_te))
    elif condition == "disjoint-pca":
        # One PCA basis, then two DISJOINT halves of it. The two networks share no
        # coordinate, so nothing the teacher uses is directly available downstream.
        sc = StandardScaler().fit(Xr_tr[i_tr])
        pca = PCA(NPCA, random_state=seed).fit(sc.transform(Xr_tr[i_tr]))
        h = NPCA // 2
        full_tr = pca.transform(sc.transform(Xr_tr)).astype(np.float32)
        full_te = pca.transform(sc.transform(Xr_te)).astype(np.float32)
        tf = (full_tr[:, :h], full_te[:, :h])
        sf = (full_tr[:, h:], full_te[:, h:])
    elif condition == "cross-backbone":
        mb = DATASETS[dataset]["mobilenet"]
        if mb is None:
            raise ValueError(f"cross-backbone unavailable for {dataset}")
        Xm_tr, Xm_te = np.load(mb[0]), np.load(mb[1])
        pt = _pca_views(Xm_tr[i_tr], seed, NPCA)
        ps = _pca_views(Xr_tr[i_tr], seed, NPCA)
        tf = (pt(Xm_tr), pt(Xm_te))       # teacher sees MobileNetV2
        sf = (ps(Xr_tr), ps(Xr_te))       # student sees ResNet-50
    else:
        raise ValueError(condition)

    def pack(feats):
        tr, te = feats
        return {"Xtr": tr[i_tr], "Xval": tr[i_val], "Xcal": tr[i_cal], "Xtest": te}

    out = {"teacher": pack(tf), "student": pack(sf),
           "ytr": ytr[i_tr], "yval": ytr[i_val], "ycal": ytr[i_cal], "ytest": yte}
    out["idx"] = idx
    return out


def run_cell(dataset: str, condition: str, seed: int, te: int, se: int,
             verbose: bool = True) -> tuple[dict | None, dict]:
    cfg = DATASETS[dataset]
    M = cfg["M"]
    torch.manual_seed(seed)
    d = load_views(dataset, condition, seed)
    T_, S_ = d["teacher"], d["student"]

    # ── teacher on the real labels, in ITS OWN representation ────────────────
    teacher = Trunk(T_["Xtr"].shape[1], M).to(DEVICE)
    best = train(teacher, T_["Xtr"], torch.from_numpy(d["ytr"]), nn.CrossEntropyLoss(),
                 te, seed, val=lambda m: _multiclass_nll(infer(m, T_["Xval"]), d["yval"]))
    teacher.load_state_dict(best[2])
    z_t = {k: infer(teacher, T_[f"X{k}"]) for k in ("tr", "val", "cal", "test")}
    acc = float(np.mean(z_t["test"].argmax(1) == d["ytest"]))

    chosen, table = None, []
    for T in T_TEACH_GRID:
        v = check_validity(build_pstar(z_t["cal"], T), z_t["cal"])
        v["T_teach"] = T
        table.append(v)
        if v["valid"] and chosen is None:
            chosen = T
    if chosen is None:
        raise RuntimeError(f"{dataset}/{condition}/seed{seed}: no valid T_teach: {table}")

    p_star = {k: build_pstar(z_t[k], chosen) for k in z_t}
    theta_star = {k: center_logits(np.log(np.clip(p_star[k], 1e-300, None)))
                  for k in p_star}
    rng = np.random.default_rng(9_000 + seed)
    y_new = {k: np.array([rng.choice(M, p=p) for p in p_star[k]]) for k in p_star}

    # ── student on the redrawn labels, in a DIFFERENT representation ─────────
    n, k_ = cfg["code"]
    code = lc.make_code(lc.bch_code(n, k_), M, seed=0)
    student = Trunk(S_["Xtr"].shape[1], code.shape[1]).to(DEVICE)
    per_epoch, per_col = [], []

    def measure(ep, model):
        a_hat = infer(model, S_["Xcal"]).astype(np.float64)
        recs = []
        for j in range(code.shape[1]):
            mask = code[:, j].astype(bool)
            a_star = group_logit(theta_star["cal"], mask)
            y_bin = mask[y_new["cal"]].astype(np.float64)
            a = a_hat[:, j]
            tau2_oracle = residual_tau(a, a_star) ** 2
            T_nll = fit_temperature(a, y_bin)
            w, _ = fit_platt(a, y_bin)
            V = float(np.var(a))
            tau2_obs = float(tau_sq_from_T_and_var(1.0 / w if w > 0 else np.inf, V))
            tau2_flat = float(tau_from_T(T_nll))
            rec = {"col": j, "tau2_oracle": tau2_oracle, "tau2_obs": tau2_obs,
                   "tau2_flat": tau2_flat, "T_nll": T_nll,
                   "undef_obs": float(not np.isfinite(tau2_obs))}
            rec.update(residual_diagnostics(a - a_star, a_star))
            recs.append(rec)
        r = pd.DataFrame(recs)
        # NEGATIVE CONTROL: score each column against a DIFFERENT column's truth.
        # A fixed derangement, so it is deterministic and not a lucky draw.
        roll = np.roll(r.tau2_oracle.values, 1)
        rel = lambda est, truth: np.abs(est - truth) / truth  # noqa: E731
        per_col.append({"epoch": ep, "tau2_obs": r.tau2_obs.values.copy(),
                        "tau2_oracle": r.tau2_oracle.values.copy()})
        per_epoch.append({
            "epoch": ep,
            "T_frac_above_1": float((r.T_nll > 1).mean()),
            "tau2_oracle_median": float(r.tau2_oracle.median()),
            "tau2_obs_median": float(np.nanmedian(r.tau2_obs.values)),
            "relerr_obs": float(np.nanmedian(rel(r.tau2_obs.values, r.tau2_oracle.values))),
            "relerr_flat": float(np.nanmedian(rel(r.tau2_flat.values, r.tau2_oracle.values))),
            "relerr_shuffled": float(np.nanmedian(rel(r.tau2_obs.values, roll))),
            "undef_frac": float(r.undef_obs.mean()),
            **{c: float(r[c].median()) for c in r.columns if c.startswith("resid_")},
        })

    train(student, S_["Xtr"], torch.from_numpy(code[y_new["tr"]].astype(np.float32)),
          nn.BCEWithLogitsLoss(), se, seed, per_epoch=measure)

    ep_df = pd.DataFrame(per_epoch)
    # ── C4's power control: does tau-hat TRACK tau, or just sit near its mean? ──
    # Use the LAST epoch's per-column estimate against every epoch's truth. The
    # true tau moves ~1.8x over training, so a tracking estimator must beat this.
    last = per_col[-1]["tau2_obs"]
    ep_df["relerr_wrongepoch"] = [
        float(np.nanmedian(np.abs(last - c["tau2_oracle"]) / c["tau2_oracle"]))
        for c in per_col]
    # and the direct question: does the estimate follow the truth across epochs?
    inreg_mask = ep_df.T_frac_above_1 >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1
    if inreg_mask.sum() >= 4:
        from scipy.stats import spearmanr as _sp
        sub = ep_df[inreg_mask]
        track = float(_sp(sub.tau2_obs_median, sub.tau2_oracle_median).statistic)
        tau_span = float(sub.tau2_oracle_median.max() / max(sub.tau2_oracle_median.min(),
                                                            1e-12))
    else:
        track, tau_span = np.nan, np.nan

    # ── the pre-registered epoch rule: first epoch in the theory's regime ────
    ok = ep_df[inreg_mask]
    meta = {"dataset": dataset, "condition": condition, "seed": seed,
            "teacher_acc": acc, "T_teach": chosen,
            "n_epochs_in_regime": int(len(ok)),
            "teacher_dim": int(T_["Xtr"].shape[1]),
            "student_dim": int(S_["Xtr"].shape[1])}
    for c in ("dataset", "condition", "seed"):
        ep_df[c] = meta[c]
    if not len(ok):
        if verbose:
            print(f"    {dataset:9s} {condition:15s} seed{seed}: NEVER enters the "
                  f"theory's regime (max frac T>1 = {ep_df.T_frac_above_1.max():.2f})")
        return None, meta, ep_df
    row = ok.iloc[0].to_dict()
    row.update({k: meta[k] for k in ("dataset", "condition", "seed", "teacher_acc",
                                     "T_teach", "teacher_dim", "student_dim")})
    row["track_spearman"] = track
    row["tau2_span_in_regime"] = tau_span
    if verbose:
        print(f"    {dataset:9s} {condition:15s} seed{seed}: teacher acc={acc:.3f} "
              f"T_teach={chosen}  ep{int(row['epoch']):>2}  "
              f"obs={row['relerr_obs']:.3f} flat={row['relerr_flat']:.3f} "
              f"wrongep={row['relerr_wrongepoch']:.3f} "
              f"shuf={row['relerr_shuffled']:.3f}  track={track:+.2f}", flush=True)
    return row, meta, ep_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    seeds = (0,) if args.smoke else SEEDS
    te, se = (4, 4) if args.smoke else (TEACHER_EPOCHS, STUDENT_EPOCHS)
    datasets = ("cifar10",) if args.smoke else tuple(DATASETS)
    print(f"device={DEVICE}  seeds={list(seeds)}  teacher_epochs={te} student_epochs={se}")
    print(f"replication unit = SEED (one number per seed); epoch chosen by "
          f"frac(T>1) >= {EPOCH_RULE_MIN_FRAC_T_ABOVE_1}\n")

    t0, rows, metas, curves = time.time(), [], [], []
    for ds in datasets:
        for cond in CONDITIONS:
            if cond == "cross-backbone" and DATASETS[ds]["mobilenet"] is None:
                print(f"    {ds:9s} {cond:15s}: skipped (no second backbone cached)")
                continue
            for s in seeds:
                r, m, ep = run_cell(ds, cond, s, te, se)
                metas.append(m)
                curves.append(ep)
                if r is not None:
                    rows.append(r)

    df = pd.DataFrame(rows)
    curve = pd.concat(curves, ignore_index=True)
    tag = "_smoke" if args.smoke else ""
    df.to_excel(RESULTS / f"b1_honest_raw{tag}.xlsx", index=False)
    curve.to_excel(RESULTS / f"b1_honest_curves{tag}.xlsx", index=False)
    pd.DataFrame(metas).to_excel(RESULTS / f"b1_honest_meta{tag}.xlsx", index=False)
    if not args.smoke and len(df):
        _verdict(df)
        _secondary(curve)
        _plot(df, curve)
    print(f"\nWrote {RESULTS}  ({time.time() - t0:.0f}s)")


def _seed_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, condition): mean +- sd ACROSS SEEDS, n = #seeds."""
    g = df.groupby(["dataset", "condition"])
    out = g.agg(n_seeds=("seed", "nunique"),
                obs=("relerr_obs", "mean"), obs_sd=("relerr_obs", "std"),
                flat=("relerr_flat", "mean"),
                wrongep=("relerr_wrongepoch", "mean"),
                shuf=("relerr_shuffled", "mean"),
                epoch=("epoch", "mean"),
                undef=("undef_frac", "mean"),
                track=("track_spearman", "mean"),
                span=("tau2_span_in_regime", "mean"),
                tau2=("tau2_oracle_median", "mean")).reset_index()
    out["obs_se"] = out.obs_sd / np.sqrt(out.n_seeds)
    out["flat/obs"] = out.flat / out.obs
    out["wrongep/obs"] = out.wrongep / out.obs
    out["shuf/obs"] = out.shuf / out.obs
    return out


def _verdict(df: pd.DataFrame) -> None:
    s = _seed_level(df)
    print("\n" + "=" * 96)
    print("PRE-REGISTERED CRITERIA -- replication at the MODEL level (n = seeds)")
    print("=" * 96)
    print("\nRelative error in tau^2, mean +- s.e. over independent seeds:\n")
    show = s[["dataset", "condition", "n_seeds", "epoch", "obs", "obs_se",
              "flat", "wrongep", "shuf", "flat/obs", "wrongep/obs", "shuf/obs",
              "undef"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    cx = s[s.condition == "cross-backbone"]
    ok1 = bool(len(cx)) and float(cx.obs.max()) < \
        SUCCESS_CRITERIA["cross_backbone_rel_err_median_max"]
    print(f"\n[{'PASS' if ok1 else 'FAIL'}] C1 cross-backbone rel err "
          f"{float(cx.obs.max()) if len(cx) else float('nan'):.3f} < "
          f"{SUCCESS_CRITERIA['cross_backbone_rel_err_median_max']}")

    ok2 = bool((s["flat/obs"] > SUCCESS_CRITERIA["flat_over_obs_ratio_min"]).all())
    print(f"[{'PASS' if ok2 else 'FAIL'}] C2 flat-prior worse in every condition "
          f"(min ratio {s['flat/obs'].min():.2f} > "
          f"{SUCCESS_CRITERIA['flat_over_obs_ratio_min']})")

    deg = []
    for ds, g in s.groupby("dataset"):
        base = g[g.condition == "matched"].obs
        if not len(base):
            continue
        for _, r in g[g.condition != "matched"].iterrows():
            deg.append((ds, r.condition, float(r.obs / base.iloc[0])))
    ok3 = bool(deg) and max(d[2] for d in deg) < \
        SUCCESS_CRITERIA["max_degradation_matched_to_mismatched"]
    print(f"[{'PASS' if ok3 else 'FAIL'}] C3 degradation matched -> mismatched "
          f"< {SUCCESS_CRITERIA['max_degradation_matched_to_mismatched']}x: "
          + ", ".join(f"{a}/{b} {c:.2f}x" for a, b, c in deg))

    ok4 = bool((s["wrongep/obs"] > SUCCESS_CRITERIA["wrongepoch_over_obs_ratio_min"]).all())
    print(f"[{'PASS' if ok4 else 'FAIL'}] C4 POWER: the last epoch's estimate is worse "
          f"for the current epoch's truth\n           (min ratio "
          f"{s['wrongep/obs'].min():.2f} > "
          f"{SUCCESS_CRITERIA['wrongepoch_over_obs_ratio_min']}); "
          f"true tau^2 spans {s.span.min():.2f}-{s.span.max():.2f}x in the regime")

    print("-" * 96)
    if ok1 and ok2 and ok3 and ok4:
        print("VERDICT: the estimator survives a genuine representation gap, it TRACKS")
        print("         the moving noise rather than reporting a constant, and the")
        print("         error bars are model-level.")
    elif not ok4:
        print("VERDICT: C4 FAILED -- tau-hat does not resolve the change in tau over")
        print("         training, so the headline accuracy may only reflect the level.")
    else:
        print("VERDICT: NOT fully supported; see the failing criteria above.")

    print(f"\nDiagnostics (reported, NOT pass/fail):")
    print(f"  tracking: Spearman(tau2_obs, tau2_oracle) across epochs in the regime = "
          + ", ".join(f"{r.dataset}/{r.condition} {r.track:+.2f}"
                      for _, r in s.iterrows()))
    print(f"  shuffled-column ratio {s['shuf/obs'].min():.2f}-{s['shuf/obs'].max():.2f}x. "
          f"Expected to be weak:")
    print( "    sigma_j across balanced columns is homogeneous to 3.4% "
           "(an earlier analysis),")
    print( "    so there is almost no between-column variance to resolve. This measures")
    print( "    level recovery, not column resolution -- it is not evidence either way.")

    print("\nPseudo-replication check -- what the OLD (epoch-pooled) error bar would be:")
    for (ds, c), g in df.groupby(["dataset", "condition"]):
        print(f"  {ds:9s} {c:15s}  seed-level s.e. "
              f"{g.relerr_obs.std()/np.sqrt(g.seed.nunique()):.4f}  "
              f"(n={g.seed.nunique()} models)")
    print("=" * 96)


def _secondary(curve: pd.DataFrame) -> None:
    """POST-HOC, and labelled as such.

    The pre-registered epoch rule takes the FIRST epoch inside the theory's regime.
    That is defensible -- it uses only T, never the estimator's error -- but it is
    also the WORST checkpoint available: it lands right where the U-shaped tau is
    near its minimum and the student is barely trained. The pre-registered numbers
    above stand as the headline. This block asks the separate question of how the
    estimator behaves across the regime as a whole, which is the protocol
    b0_realfeature_validation.py used (median over in-regime epochs).

    This was added after seeing the first cell of the run. It is reported as a
    secondary analysis and does not replace any criterion.
    """
    print("\n" + "=" * 96)
    print("SECONDARY (POST-HOC): the whole in-regime window, not just its first epoch")
    print("=" * 96)
    print("  The pre-registered rule picks the first epoch with frac(T>1) >= "
          f"{EPOCH_RULE_MIN_FRAC_T_ABOVE_1}, which")
    print("  is the least-trained checkpoint the method applies to at all. This asks")
    print("  instead how it does over the regime as a whole (b0's protocol).\n")
    inreg = curve[curve.T_frac_above_1 >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1]
    if not len(inreg):
        print("  no in-regime epochs")
        return
    # per seed first (model-level), then across seeds
    per_seed = inreg.groupby(["dataset", "condition", "seed"]).agg(
        obs=("relerr_obs", "median"), flat=("relerr_flat", "median"),
        first_ep=("epoch", "min"), last_ep=("epoch", "max"),
        n_ep=("epoch", "size")).reset_index()
    out = per_seed.groupby(["dataset", "condition"]).agg(
        n_seeds=("seed", "nunique"), obs=("obs", "mean"), obs_sd=("obs", "std"),
        flat=("flat", "mean"), first_ep=("first_ep", "mean"),
        n_ep=("n_ep", "mean")).reset_index()
    out["obs_se"] = out.obs_sd / np.sqrt(out.n_seeds)
    out["flat/obs"] = out.flat / out.obs
    print(out[["dataset", "condition", "n_seeds", "first_ep", "n_ep", "obs", "obs_se",
               "flat", "flat/obs"]].to_string(index=False,
                                              float_format=lambda x: f"{x:.4f}"))
    print("\n  Compare with the pre-registered (first-epoch-only) table above. A large")
    print("  gap means the estimator is unreliable at the EDGE of its applicability")
    print("  region but fine inside it -- which is itself a scope statement worth")
    print("  writing, not a reason to change the criterion.")
    print("=" * 96)


def _plot(df: pd.DataFrame, curve: pd.DataFrame | None = None) -> None:
    s = _seed_level(df)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.4))

    ax = axes[0]
    order = [c for c in CONDITIONS if c in set(s.condition)]
    w, xs = 0.35, np.arange(len(order))
    for i, (ds, g) in enumerate(s.groupby("dataset")):
        g = g.set_index("condition").reindex(order)
        ax.bar(xs + (i - 0.5) * w, g.obs, w, yerr=g.obs_se, capsize=3, label=ds)
    ax.axhline(SUCCESS_CRITERIA["cross_backbone_rel_err_median_max"], color="k",
               ls=":", lw=0.9, label="pre-registered C1")
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel(r"relative error in $\hat\tau^2$")
    ax.set_title("the estimator under a graded representation gap\n"
                 "(error bars = s.e. over independent models)", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for i, (ds, g) in enumerate(s.groupby("dataset")):
        g = g.set_index("condition").reindex(order)
        for col, lab, mk in (("obs", "observable", "o"),
                             ("flat", "flat-prior (rival method)", "s"),
                             ("wrongep", "last-epoch estimate (power check)", "^"),
                             ("shuf", "shuffled column (diagnostic)", "v")):
            ax.plot(xs, g[col], marker=mk, ms=5, ls="-" if i == 0 else "--",
                    label=f"{ds}: {lab}" if len(s.dataset.unique()) > 1 else lab)
    ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel(r"relative error in $\hat\tau^2$ (log)")
    ax.set_title("both controls must sit clearly above the estimator", fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    if curve is not None and len(curve):
        for (ds, c), g in curve.groupby(["dataset", "condition"]):
            m = g.groupby("epoch").tau2_oracle_median.mean()
            ax.plot(m.index, np.sqrt(m), lw=1.4, label=f"{ds}/{c}")
        # shade the region the estimator cannot see
        blind = curve.groupby(["dataset", "condition", "epoch"]).T_frac_above_1.mean()
        cut = blind[blind >= EPOCH_RULE_MIN_FRAC_T_ABOVE_1].reset_index()
        if len(cut):
            ax.axvspan(0, float(cut.epoch.min()), color="grey", alpha=0.18,
                       label=r"$T<1$: estimator undefined")
        ax.set_xlabel("student epoch"); ax.set_ylabel(r"true (oracle) $\tau$")
        ax.set_title("the true noise is U-shaped in training time;\n"
                     "the pre-registered rule samples its left edge", fontsize=10)
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

    fig.suptitle("The observable estimator under mismatched teacher/student "
                 "representations, with model-level error bars", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"fig_b1_honest.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
