"""Does the paper hold when the student is a CNN trained end-to-end on raw images?

The feature-based experiment's explanation ("no advantage on CIFAR-10 because
alpha != 1") was found AFTER looking at results. This run fixes it as a PREDICTION
before any number is seen, on new data.

Semi-synthetic, as in b1_honest_validation.py: teacher on real labels -> p* by a
teacher temperature chosen by a validity rule -> labels redrawn from p* -> student on the
redrawn labels, one sigmoid head per BCH code column. Measured on the 5,000-image
calibration split, un-augmented, every epoch, per column.

Conditions (5 seeds each; each seed trains its own teacher and student; unit = pair):

    feat->cnn   teacher = frozen ResNet-50 PCA-256 + MLP (b1 'matched', same p*)
                student = ResNet-18 (CIFAR stem) from scratch on pixels
    cnn->cnn    teacher = ResNet-18 on pixels (real labels); student = ResNet-18
    cnn->small  teacher = the cnn->cnn teacher (re-used); student = small CNN

Training (teachers and students): SGD momentum 0.9, lr 0.1 cosine, wd 5e-4, batch 256,
40 epochs, random crop (pad 4) + horizontal flip on the GPU. The redrawn label is fixed
per image and reused under augmentation (p* assumed augmentation-invariant).

── Hypotheses and criteria, FIXED BEFORE THE FIRST RUN ──────────────────────────────
In-regime epoch: >= 95% of columns have T > 1. Two aggregations, both always reported:
 (i) first in-regime epoch, (ii) per-pair median over in-regime epochs (primary).

 H1  (replication of the epoch-axis findings) ResNet-18 students (feat->cnn, cnn->cnn): in each dataset x
     condition, >= 4 of 5 pairs satisfy all of
       (a) column-median T is < 1 at some epoch and > 1 at a later epoch,
       (b) column-median alpha is < 1 at some epoch and > 1 at a later epoch,
       (c) argmin over epochs of column-median tau2_oracle lies in [4, E-3].
     cnn->small: descriptive only.
 H2  (primary) Over in-regime pairs, Spearman(rho_alpha, relerr_obs) > 0, one-sided
     p < 0.05, aggregation (ii); rho_alpha = column median of (1-alpha)^2 s^2 / tau2_oracle.
     Also reported: Spearman(rho_alpha, log(relerr_obs / relerr_flat)), predicted > 0.
     Pairs that never enter the regime are excluded and counted.
 H3  Pairs with >= 1 in-regime epoch where column-median |alpha - 1| < 0.15: over those
     epochs only, relerr_obs < relerr_flat in >= 80% of such pairs. < 5 such pairs ->
     reported as UNTESTABLE (the threshold is not relaxed).
 H4  (descriptive) at the student's min-validation-loss epoch: frac T>1, alpha, relerr.
 H5  (descriptive) pair-level R^2 of alpha on |Platt b|; b1 gave 0.63.
 Teacher validity: b1's rule; grid {1,1.5,2,3,4,6,8} for CNN teachers (b1's grid for
 the feature teacher, to reproduce b1's p*). No valid T -> that cell is reported as
 'not constructible'; the rule is not relaxed.
──────────────────────────────────────────────────────────────────────────────────────

Run from repo root::

    uv run python calibration/src/b8_cnn_rawimage.py --smoke
    uv run python calibration/src/b8_cnn_rawimage.py            # resumable
    uv run python calibration/src/b8_cnn_rawimage.py --analyse
"""
from __future__ import annotations

import argparse
import copy
import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.stats import kurtosis, skew, spearmanr

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent / "O(logM)"))

import linear_codes as lc  # noqa: E402
import b1_honest_validation as b1  # noqa: E402
from b0_realfeature_validation import (  # noqa: E402
    T_TEACH_GRID, build_pstar, check_validity, infer, residual_diagnostics, train,
)
from b4_epoch_sweep_cifar100 import DEVICE, N_CAL, N_VAL, Trunk, _multiclass_nll  # noqa: E402
from b5_location_identifiability import invert  # noqa: E402
from logit_noise_numerics import (  # noqa: E402
    center_logits, fit_platt, fit_temperature, group_logit, tau_from_T,
    tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b8_cnn"
KERAS = pathlib.Path.home() / ".keras" / "datasets"
RAW = {
    "cifar10": KERAS / "cifar-10-batches-py-target" / "cifar-10-batches-py",
    "cifar100": KERAS / "cifar-100-python-target" / "cifar-100-python",
}
CODE = {"cifar100": (100, (31, 11)), "cifar10": (10, (15, 5))}
CONDITIONS = ("feat->cnn", "cnn->cnn", "cnn->small")
SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 40
CNN_T_GRID = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
BATCH, LR, MOM, WD = 256, 0.1, 0.9, 5e-4
IN_REGIME = 0.95
ALPHA_WINDOW = 0.15
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# ─── data ──────────────────────────────────────────────────────────────────

def _unpickle(p):
    with open(p, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_images(ds: str):
    """uint8 (N, 3, 32, 32) train/test and labels, in the same order as the feature cache."""
    r = RAW[ds]
    if ds == "cifar10":
        bs = [_unpickle(r / f"data_batch_{i}") for i in range(1, 6)]
        xtr = np.concatenate([b["data"] for b in bs])
        ytr = np.concatenate([b["labels"] for b in bs])
        t = _unpickle(r / "test_batch")
        xte, yte = t["data"], np.array(t["labels"])
    else:
        tr, t = _unpickle(r / "train"), _unpickle(r / "test")
        xtr, ytr = tr["data"], np.array(tr["fine_labels"])
        xte, yte = t["data"], np.array(t["fine_labels"])
    f = lambda x: x.reshape(-1, 3, 32, 32).astype(np.uint8)  # noqa: E731
    return f(xtr), ytr.astype(np.int64), f(xte), yte.astype(np.int64)


def split_index(seed: int, n: int = 50_000) -> dict:
    """Identical to b1.load_views's split, so feat->cnn shares b1's samples."""
    perm = np.random.default_rng(seed).permutation(n)
    return {"val": perm[:N_VAL], "cal": perm[N_VAL:N_VAL + N_CAL], "tr": perm[N_VAL + N_CAL:]}


def _norm(xu8: torch.Tensor) -> torch.Tensor:
    return (xu8.float() / 255.0 - MEAN.to(xu8.device)) / STD.to(xu8.device)


def augment(xu8: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random crop with 4-pixel zero padding + horizontal flip, on the device."""
    B = xu8.shape[0]
    x = F.pad(_norm(xu8), (4, 4, 4, 4))
    oy = torch.randint(0, 9, (B,), generator=g).to(x.device)
    ox = torch.randint(0, 9, (B,), generator=g).to(x.device)
    base = torch.arange(32, device=x.device)
    rows = (oy[:, None] + base)[:, :, None]                      # (B, 32, 1)
    cols = (ox[:, None] + base)[:, None, :]                      # (B, 1, 32)
    bi = torch.arange(B, device=x.device)[:, None, None]
    x = x.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2)  # (B, 3, 32, 32)
    flip = (torch.rand(B, generator=g) < 0.5).to(x.device)
    return torch.where(flip[:, None, None, None], x.flip(3), x).contiguous()


# ─── models ────────────────────────────────────────────────────────────────

def resnet18(out: int) -> nn.Module:
    m = torchvision.models.resnet18(num_classes=out)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


class SmallCNN(nn.Module):
    def __init__(self, out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, out))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def infer_cnn(model, xu8: torch.Tensor) -> np.ndarray:
    model.eval()
    out = [model(_norm(xu8[i:i + 1024])).cpu().double() for i in range(0, xu8.shape[0], 1024)]
    return torch.cat(out).numpy()


def train_cnn(model, xu8, target, loss_fn, epochs, seed, val=None, per_epoch=None):
    """SGD + cosine. Returns (best_val, best_epoch, best_state) when val is given."""
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOM, weight_decay=WD,
                          nesterov=True)
    n = xu8.shape[0]
    steps = epochs * ((n + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    g = torch.Generator().manual_seed(10_000 + seed)
    target = target.to(xu8.device)
    best = (np.inf, 0, None)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(xu8.device)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss_fn(model(augment(xu8[idx], g)), target[idx]).backward()
            opt.step()
            sched.step()
        if val is not None:
            v = val(model)
            if v < best[0]:
                best = (v, ep, copy.deepcopy(model.state_dict()))
        if per_epoch is not None:
            per_epoch(ep, model)
    return best


# ─── teachers ──────────────────────────────────────────────────────────────

def choose_T(z_cal: np.ndarray, grid) -> tuple[float | None, list]:
    table, chosen = [], None
    for T in grid:
        v = check_validity(build_pstar(z_cal, T), z_cal)
        v["T_teach"] = T
        table.append(v)
        if v["valid"] and chosen is None:
            chosen = T
    return chosen, table


def teacher_feat(ds: str, seed: int, epochs: int) -> dict:
    """b1 'matched' teacher, reproduced exactly (same split, seed, recipe)."""
    torch.manual_seed(seed)
    d = b1.load_views(ds, "matched", seed)
    for k in ("tr", "val", "cal"):
        assert np.array_equal(d["idx"][k], split_index(seed)[k]), "split mismatch with b1_honest_validation"
    T_ = d["teacher"]
    M = CODE[ds][0]
    t = Trunk(T_["Xtr"].shape[1], M).to(DEVICE)
    best = train(t, T_["Xtr"], torch.from_numpy(d["ytr"]), nn.CrossEntropyLoss(), epochs,
                 seed, val=lambda m: _multiclass_nll(infer(m, T_["Xval"]), d["yval"]))
    t.load_state_dict(best[2])
    z = {k: infer(t, T_[f"X{k}"]).astype(np.float64) for k in ("tr", "val", "cal", "test")}
    acc = float(np.mean(z["test"].argmax(1) == d["ytest"]))
    return {"z": z, "acc": acc, "grid": T_TEACH_GRID, "best_epoch": best[1]}


def teacher_cnn(ds: str, seed: int, epochs: int, X: dict, y: dict) -> dict:
    """ResNet-18 on real labels; cached to disk so cnn->small reuses it."""
    cache = RESULTS / "teachers" / f"{ds}_seed{seed}_ep{epochs}.npz"
    if cache.exists():
        f = np.load(cache)
        return {"z": {k: f[k] for k in ("tr", "val", "cal", "test")}, "acc": float(f["acc"]),
                "grid": CNN_T_GRID, "best_epoch": int(f["best_epoch"])}
    torch.manual_seed(seed)
    M = CODE[ds][0]
    t = resnet18(M).to(DEVICE)
    best = train_cnn(t, X["tr"], torch.from_numpy(y["tr"]), nn.CrossEntropyLoss(), epochs,
                     seed, val=lambda m: _multiclass_nll(infer_cnn(m, X["val"]), y["val"]))
    t.load_state_dict(best[2])
    z = {k: infer_cnn(t, X[k]) for k in ("tr", "val", "cal", "test")}
    acc = float(np.mean(z["test"].argmax(1) == y["test"]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **z, acc=acc, best_epoch=best[1])
    return {"z": z, "acc": acc, "grid": CNN_T_GRID, "best_epoch": best[1]}


# ─── one model pair ────────────────────────────────────────────────────────

def run_pair(ds: str, cond: str, seed: int, epochs: int, imgs) -> tuple[list, dict]:
    M, (n, k) = CODE[ds]
    xtr_all, ytr_all, xte, yte = imgs
    idx = split_index(seed)
    X = {kk: torch.from_numpy(xtr_all[idx[kk]]).to(DEVICE) for kk in idx}
    X["test"] = torch.from_numpy(xte).to(DEVICE)
    y = {kk: ytr_all[idx[kk]] for kk in idx}
    y["test"] = yte

    tch = teacher_feat(ds, seed, epochs) if cond == "feat->cnn" else \
        teacher_cnn(ds, seed, epochs, X, y)
    T_teach, table = choose_T(tch["z"]["cal"], tch["grid"])
    meta = {"dataset": ds, "condition": cond, "seed": seed, "teacher_acc": tch["acc"],
            "teacher_best_epoch": tch["best_epoch"], "T_teach": T_teach,
            "validity_table": str(table)}
    if T_teach is None:
        print(f"    {ds} {cond} seed{seed}: NOT CONSTRUCTIBLE (no valid T_teach)", flush=True)
        return [], meta

    p_star = {kk: build_pstar(tch["z"][kk], T_teach) for kk in ("tr", "val", "cal")}
    theta_star = {kk: center_logits(np.log(np.clip(p_star[kk], 1e-300, None)))
                  for kk in p_star}
    rng = np.random.default_rng(9_000 + seed)              # same as b1
    y_new = {kk: np.array([rng.choice(M, p=p) for p in p_star[kk]]) for kk in p_star}

    code = lc.make_code(lc.bch_code(n, k), M, seed=0)
    ncol = code.shape[1]
    torch.manual_seed(1_000 + seed)
    student = (SmallCNN(ncol) if cond == "cnn->small" else resnet18(ncol)).to(DEVICE)
    bce = nn.BCEWithLogitsLoss()
    tgt = {kk: torch.from_numpy(code[y_new[kk]].astype(np.float32)) for kk in y_new}
    a_star = {j: group_logit(theta_star["cal"], code[:, j].astype(bool)) for j in range(ncol)}
    rows: list[dict] = []

    def measure(ep, model):
        a_hat = infer_cnn(model, X["cal"])
        with torch.no_grad():
            vl = float(bce(torch.from_numpy(infer_cnn(model, X["val"])).float(), tgt["val"]))
        for j in range(ncol):
            mask = code[:, j].astype(bool)
            a, ts = a_hat[:, j], a_star[j]
            yb = mask[y_new["cal"]].astype(np.float64)
            mu, s2 = float(ts.mean()), float(ts.var())
            alpha = float(np.cov(a, ts, bias=True)[0, 1] / s2)
            m, V = float(a.mean()), float(a.var())
            delta = m - alpha * mu
            T_nll = fit_temperature(a, yb)
            w, b = fit_platt(a, yb)
            tau2_oracle = float(np.var(a - ts))
            tau2_obs = float(tau_sq_from_T_and_var(1.0 / w if w > 0 else np.inf, V))
            loc = invert(m, V, w, b)
            rows.append({
                "dataset": ds, "condition": cond, "seed": seed, "epoch": ep, "col": j,
                "val_bce": vl, "mu": mu, "s_sq": s2, "skew_theta": float(skew(ts)),
                "exkurt_theta": float(kurtosis(ts, fisher=True)), "alpha": alpha,
                "delta": delta, "tau_sq_struct": float(np.var(a - alpha * ts - delta)),
                "tau2_oracle": tau2_oracle, "tau2_obs": tau2_obs,
                "tau2_flat": float(tau_from_T(T_nll)), "T_nll": T_nll, "m": m, "V": V,
                "platt_w": w, "platt_b": b, "alpha_loc": loc["alpha_hat"],
                **residual_diagnostics(a - ts, ts)})

    t0 = time.time()
    train_cnn(student, X["tr"], tgt["tr"], bce, epochs, seed, per_epoch=measure)
    print(f"    {ds} {cond} seed{seed}: teacher acc={tch['acc']:.3f} T_teach={T_teach} "
          f"student {time.time() - t0:.0f}s", flush=True)
    return rows, meta


# ─── analysis ──────────────────────────────────────────────────────────────

def epoch_table(cols: pd.DataFrame) -> pd.DataFrame:
    c = cols.copy()
    c["rho_alpha"] = (1 - c.alpha) ** 2 * c.s_sq / c.tau2_oracle
    rel = lambda e: (e - c.tau2_oracle).abs() / c.tau2_oracle  # noqa: E731
    c["relerr_obs"], c["relerr_flat"] = rel(c.tau2_obs), rel(c.tau2_flat)
    c["T_gt1"] = (c.T_nll > 1).astype(float)
    c["abs_b"] = c.platt_b.abs()
    key = ["dataset", "condition", "seed", "epoch"]
    g = c.groupby(key)
    e = pd.DataFrame({
        "frac_T_gt1": g.T_gt1.mean(), "T_med": g.T_nll.median(), "alpha": g.alpha.median(),
        "rho_alpha": g.rho_alpha.median(), "tau2_oracle": g.tau2_oracle.median(),
        "relerr_obs": g.relerr_obs.apply(lambda s: np.nanmedian(s)),
        "relerr_flat": g.relerr_flat.median(), "abs_b": g.abs_b.median(),
        "abs_delta": g.delta.apply(lambda s: s.abs().median()),
        "val_bce": g.val_bce.first()}).reset_index()
    e["in_regime"] = e.frac_T_gt1 >= IN_REGIME
    return e


def _crosses(s: pd.Series) -> bool:
    v = s.values
    below = np.where(v < 1)[0]
    return bool(len(below) and (v[below[0]:] > 1).any())


def analyse(cols: pd.DataFrame, meta: pd.DataFrame | None = None) -> None:
    e = epoch_table(cols)
    pk = ["dataset", "condition", "seed"]
    E = int(e.epoch.max())
    out = {}

    # H1
    h1 = []
    for key, d in e.sort_values("epoch").groupby(pk):
        am = int(d.epoch.values[np.argmin(d.tau2_oracle.values)])
        h1.append(dict(zip(pk, key), T_cross=_crosses(d.T_med), alpha_cross=_crosses(d.alpha),
                       tau_min_epoch=am, tau_interior=(4 <= am <= E - 3)))
    h1 = pd.DataFrame(h1)
    h1["all3"] = h1.T_cross & h1.alpha_cross & h1.tau_interior
    h1s = h1.groupby(["dataset", "condition"]).agg(n=("all3", "size"), n_pass=("all3", "sum"))
    h1s["H1_pass"] = np.where(h1s.index.get_level_values(1) == "cnn->small", "descriptive",
                              np.where(h1s.n_pass >= 4, "PASS", "FAIL"))
    print("\nH1  Epoch-axis replication (per pair: T crosses 1, alpha crosses 1, interior tau min)")
    print(h1.to_string(index=False))
    print(h1s.to_string())
    out["H1_pairs"], out["H1"] = h1, h1s.reset_index()

    # pair-level aggregations
    reg = e[e.in_regime]
    agg_cols = ["rho_alpha", "relerr_obs", "relerr_flat", "alpha", "abs_b", "abs_delta"]
    pair_ii = reg.groupby(pk)[agg_cols].median().reset_index()
    pair_i = reg.sort_values("epoch").groupby(pk).head(1)[pk + agg_cols + ["epoch"]]
    n_all = e.groupby(pk).ngroups
    print(f"\npairs: {n_all} total, {len(pair_ii)} enter the regime, "
          f"{n_all - len(pair_ii)} excluded")
    for name, p in (("(ii) in-regime median [PRIMARY]", pair_ii), ("(i) first in-regime", pair_i)):
        p = p.copy()
        p["log_ratio"] = np.log(p.relerr_obs / p.relerr_flat)
        r1 = spearmanr(p.rho_alpha, p.relerr_obs, alternative="greater", nan_policy="omit")
        r2 = spearmanr(p.rho_alpha, p.log_ratio, alternative="greater", nan_policy="omit")
        print(f"\nH2 {name}: n={len(p)}  Spearman(rho_alpha, relerr_obs) = "
              f"{r1.statistic:+.3f} (one-sided p={r1.pvalue:.4f})  "
              f"Spearman(rho_alpha, log ratio) = {r2.statistic:+.3f} (p={r2.pvalue:.4f})")
        if name.startswith("(ii)"):
            out["H2"] = pd.DataFrame([{"n": len(p), "rho": r1.statistic, "p": r1.pvalue,
                                       "rho_logratio": r2.statistic, "p_logratio": r2.pvalue,
                                       "verdict": "PASS" if (r1.statistic > 0 and r1.pvalue < 0.05)
                                       else "FAIL"}])
        print(p.groupby(["dataset", "condition"])[["relerr_obs", "relerr_flat", "alpha",
                                                   "rho_alpha"]].median()
              .to_string(float_format=lambda x: f"{x:.3f}"))
        out[f"pairs_{name[:4].strip('( )')}"] = p

    # H3
    win = reg[(reg.alpha - 1).abs() < ALPHA_WINDOW]
    h3 = win.groupby(pk)[["relerr_obs", "relerr_flat"]].median().reset_index()
    h3["obs_better"] = h3.relerr_obs < h3.relerr_flat
    if len(h3) < 5:
        verdict = f"UNTESTABLE ({len(h3)} pairs)"
    else:
        verdict = "PASS" if h3.obs_better.mean() >= 0.8 else "FAIL"
    print(f"\nH3  |alpha-1|<{ALPHA_WINDOW}: {len(h3)} pairs, estimator better in "
          f"{int(h3.obs_better.sum())}  -> {verdict}")
    out["H3"] = h3.assign(verdict=verdict)

    # H4
    h4 = e.loc[e.groupby(pk).val_bce.idxmin(), pk + ["epoch", "frac_T_gt1", "alpha",
                                                    "relerr_obs", "relerr_flat"]]
    print("\nH4  at the student's min-validation-loss epoch")
    print(h4.groupby(["dataset", "condition"])[["epoch", "frac_T_gt1", "alpha", "relerr_obs",
                                                "relerr_flat"]].median()
          .to_string(float_format=lambda x: f"{x:.3f}"))
    out["H4"] = h4

    # H5
    p = pair_ii
    X = np.column_stack([np.ones(len(p)), p.abs_b.values])
    beta = np.linalg.lstsq(X, p.alpha.values, rcond=None)[0]
    r2 = 1 - np.var(p.alpha.values - X @ beta) / np.var(p.alpha.values)
    print(f"\nH5  pair-level R^2 of alpha on |b| = {r2:.3f}  (frozen features: 0.63)")
    out["H5"] = pd.DataFrame([{"R2": r2, "n": len(p)}])

    with pd.ExcelWriter(RESULTS / "b8_cnn_analysis.xlsx") as w:
        for k, v in out.items():
            v.to_excel(w, sheet_name=k[:31], index=False)
        e.to_excel(w, sheet_name="epochs", index=False)
        if meta is not None:
            meta.to_excel(w, sheet_name="meta", index=False)


# ─── main ──────────────────────────────────────────────────────────────────

def main() -> None:
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        RESULTS = RESULTS.parent / "b8_cnn_smoke"
    RESULTS.mkdir(parents=True, exist_ok=True)
    cols_p, meta_p = RESULTS / "b8_columns.parquet", RESULTS / "b8_meta.xlsx"
    if args.analyse:
        analyse(pd.read_parquet(cols_p), pd.read_excel(meta_p) if meta_p.exists() else None)
        return

    epochs = 3 if args.smoke else EPOCHS
    seeds = (0,) if args.smoke else SEEDS
    cols = pd.read_parquet(cols_p) if cols_p.exists() else pd.DataFrame()
    meta = pd.read_excel(meta_p) if meta_p.exists() else pd.DataFrame()
    done = set() if meta.empty else set(zip(meta.dataset, meta.condition, meta.seed))
    print(f"device={DEVICE} epochs={epochs} seeds={list(seeds)} done={len(done)}", flush=True)
    t0 = time.time()
    for ds in ("cifar100", "cifar10"):
        imgs = load_images(ds)
        for s in seeds:
            for cond in CONDITIONS:            # cnn->cnn before cnn->small: teacher reuse
                if (ds, cond, s) in done:
                    continue
                rows, m = run_pair(ds, cond, s, epochs, imgs)
                cols = pd.concat([cols, pd.DataFrame(rows)], ignore_index=True)
                meta = pd.concat([meta, pd.DataFrame([m])], ignore_index=True)
                cols.to_parquet(cols_p)
                meta.to_excel(meta_p, index=False)
                print(f"  [{time.time() - t0:.0f}s] saved {ds} {cond} seed{s}", flush=True)
                if DEVICE == "mps":
                    torch.mps.empty_cache()
    analyse(cols, meta)


if __name__ == "__main__":
    main()
