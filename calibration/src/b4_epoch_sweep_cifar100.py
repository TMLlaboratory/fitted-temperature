"""Semi-real epoch sweep on CIFAR-100: discrimination and calibration move in
opposite directions along the epoch axis, measured on real data with an
OBSERVABLE noise estimate.

Background
----------
Prior work on ECOC conjectured that a *good* DNN binary classifier is almost
noiseless, without measuring the noise for a DNN, and treated the log-odds noise
variance as not estimable from a trained classifier's outputs on real data.

The synthetic experiments remove that obstacle: with a Platt slope (labels) and
Var(theta_hat) (logits) the noise variance is observable, to ~10% where
correction matters. So we can put an actual number on the conjecture, on real
data, as a function of training.

The distinction being measured
------------------------------
  DISCRIMINATION -- per-bit error, Brier, and the bit-error-derived sigma_eff
      (sigma = 1/Phi^{-1}(1-p_e)). This is what "low-noise classifier" has meant
      in ECOC analyses.
  CALIBRATION -- ECE, the NLL-fitted temperature, and the observable tau-hat.

Guo et al. (2017, Fig. 3) and Duan (2020) report that NLL/reliability overfits
while accuracy/resolution keeps improving. If that holds here, the two families
separate along the epoch axis and "low-noise" is true only of the first.

A single-epoch-count ECOC run already hints at it (LR: bit-error 0.245 / ECE
0.0047; MLP: bit-error 0.136 / ECE 0.0200 at 40 epochs, no validation split).
This script adds the epoch axis and a proper validation split.

Run from repo root::

    uv run python calibration/src/b4_epoch_sweep_cifar100.py
    uv run python calibration/src/b4_epoch_sweep_cifar100.py --smoke   # quick check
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
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent.parent / "O(logM)"))

import ecoc_lib as ecoc  # noqa: E402
import linear_codes as lc  # noqa: E402
from logit_noise_numerics import (  # noqa: E402
    fit_platt, fit_temperature, tau_from_T, tau_sq_from_T_and_var,
)

RESULTS = _HERE.parent / "results" / "b4_epoch"
CACHE = _HERE.parent.parent / "results" / "real_cifar100" / "cache_resnet50"

M = 100
NPCA = 256
EPOCHS = 60
BATCH = 512
LR = 1e-3
WD = 1e-4
HIDDEN = (1024, 512)
DROPOUT = 0.3
SEEDS = (0, 1, 2)
N_VAL, N_CAL = 5_000, 5_000       # carved out of the 50,000 training images
DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")


class Trunk(nn.Module):
    """Shared MLP trunk; the output layer is either N sigmoid heads or M softmax."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        layers, d = [], in_dim
        for h in HIDDEN:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(DROPOUT)]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ─── metrics ──────────────────────────────────────────────────────────────

def ece(p: np.ndarray, t: np.ndarray, bins: int = 15) -> float:
    p, t = p.ravel(), t.ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)
    out, n = 0.0, p.size
    for i in range(bins):
        hi = p <= edges[i + 1] if i == bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if m.sum():
            out += m.sum() / n * abs(t[m].mean() - p[m].mean())
    return float(out)


def sigma_eff_biterror(p_err: float) -> float:
    """The bit-error definition: sigma = 1/Phi^{-1}(1 - p_e) at unit signal.

    This is a DISCRIMINATION quantity -- a deterministic function of the bit-error
    rate, carrying no calibration information. Kept here precisely so it can be
    plotted against the calibration-side tau-hat.
    """
    pe = float(np.clip(p_err, 1e-4, 0.49))
    return float(1.0 / norm.ppf(1.0 - pe))


def _multiclass_nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    z = logits.astype(np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(axis=1)) - z[np.arange(y.size), y]))


def fit_multiclass_T(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda lt: _multiclass_nll(logits, y, float(np.exp(lt))),
                        bounds=(np.log(0.05), np.log(20.0)), method="bounded",
                        options={"xatol": 1e-8})
    return float(np.exp(r.x))


# ─── per-epoch measurement ────────────────────────────────────────────────

def measure_ecoc(logits_cal, y_cal_bits, logits_test, y_test_bits, y_test,
                 code) -> dict:
    """Everything measured from one checkpoint of the ECOC-head model.

    Logits are converted to float64 before any calibration arithmetic. Fitting a
    temperature through probabilities in float32 silently saturates above logit
    16.64 and biases tau-hat by ~20%.
    """
    a_cal = logits_cal.astype(np.float64)
    a_test = logits_test.astype(np.float64)
    p_test = 1.0 / (1.0 + np.exp(-a_test))

    bit_err = float(np.mean((p_test >= 0.5).astype(np.int64) != y_test_bits))
    brier = float(np.mean((p_test - y_test_bits) ** 2))

    Ts, Ws, taus, undef = [], [], [], 0
    for j in range(a_cal.shape[1]):
        T = fit_temperature(a_cal[:, j], y_cal_bits[:, j])
        w, _ = fit_platt(a_cal[:, j], y_cal_bits[:, j])
        V = float(np.var(a_cal[:, j]))
        t2 = tau_sq_from_T_and_var(1.0 / w if w > 0 else np.inf, V)
        Ts.append(T)
        Ws.append(w)
        if np.isfinite(t2):
            taus.append(float(t2))
        else:
            undef += 1

    dec = ecoc.decode_ecoc(p_test, code, M)
    return {
        "bit_error": bit_err,
        "brier": brier,
        "ece_bit": ece(p_test, y_test_bits),
        "sigma_eff_biterror": sigma_eff_biterror(bit_err),
        "T_nll_median": float(np.median(Ts)),
        "T_nll_frac_below_1": float(np.mean(np.asarray(Ts) < 1.0)),
        "platt_slope_median": float(np.median(Ws)),
        "tau_hat_median": float(np.sqrt(np.median(taus))) if taus else np.nan,
        "tau2_flat_median": float(np.median(tau_from_T(np.asarray(Ts)))),
        "tau_undefined_frac": undef / a_cal.shape[1],
        "ecoc_decode_error": float(np.mean(dec != y_test)),
    }


def run_seed(seed: int, epochs: int, verbose: bool = True) -> list[dict]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    Xtr_all = np.load(CACHE / "train_feats.npy")
    ytr_all = np.load(CACHE / "train_labels.npy").astype(np.int64)
    Xte = np.load(CACHE / "test_feats.npy")
    yte = np.load(CACHE / "test_labels.npy").astype(np.int64)

    perm = rng.permutation(Xtr_all.shape[0])
    i_val, i_cal, i_tr = perm[:N_VAL], perm[N_VAL:N_VAL + N_CAL], perm[N_VAL + N_CAL:]

    sc = StandardScaler().fit(Xtr_all[i_tr])
    pca = PCA(NPCA, random_state=seed).fit(sc.transform(Xtr_all[i_tr]))

    def prep(X):
        return pca.transform(sc.transform(X)).astype(np.float32)

    Xtr, Xval, Xcal, Xtest = (prep(Xtr_all[i_tr]), prep(Xtr_all[i_val]),
                              prep(Xtr_all[i_cal]), prep(Xte))
    ytr, yval, ycal = ytr_all[i_tr], ytr_all[i_val], ytr_all[i_cal]

    code = lc.make_code(lc.bch_code(31, 11), M, seed=0)
    N_COLS = code.shape[1]
    bits = lambda y: code[y].astype(np.float64)           # noqa: E731

    models = {
        "ecoc": (Trunk(NPCA, N_COLS).to(DEVICE), nn.BCEWithLogitsLoss(),
                 torch.from_numpy(code[ytr].astype(np.float32))),
        "softmax": (Trunk(NPCA, M).to(DEVICE), nn.CrossEntropyLoss(),
                    torch.from_numpy(ytr)),
    }
    opts = {k: torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
            for k, (m, _, _) in models.items()}

    Xtr_t = torch.from_numpy(Xtr)
    g = torch.Generator().manual_seed(seed)
    n = Xtr.shape[0]
    rows = []

    for ep in range(1, epochs + 1):
        for key, (model, loss_fn, target) in models.items():
            model.train()
            idx_all = torch.randperm(n, generator=g)
            for i in range(0, n, BATCH):
                idx = idx_all[i:i + BATCH]
                xb, tb = Xtr_t[idx].to(DEVICE), target[idx].to(DEVICE)
                opts[key].zero_grad()
                loss_fn(model(xb), tb).backward()
                opts[key].step()

        @torch.no_grad()
        def infer(model, X):
            model.eval()
            out = []
            for i in range(0, X.shape[0], 4096):
                out.append(model(torch.from_numpy(X[i:i + 4096]).to(DEVICE)).cpu())
            return torch.cat(out).numpy()

        m_ecoc = models["ecoc"][0]
        row = measure_ecoc(infer(m_ecoc, Xcal), bits(ycal),
                           infer(m_ecoc, Xtest), bits(yte), yte, code)

        m_soft = models["softmax"][0]
        z_cal, z_test, z_tr = (infer(m_soft, Xcal), infer(m_soft, Xtest),
                               infer(m_soft, Xtr[:10_000]))
        T_mc = fit_multiclass_T(z_cal, ycal)
        conf = np.exp(z_test - z_test.max(1, keepdims=True))
        conf = conf / conf.sum(1, keepdims=True)
        pred = conf.argmax(1)
        row.update({
            "softmax_top1_error": float(np.mean(pred != yte)),
            "softmax_ece": ece(conf.max(1), (pred == yte).astype(np.float64)),
            "softmax_T_nll": T_mc,
            "nll_train": _multiclass_nll(z_tr, ytr[:10_000]),
            "nll_val": _multiclass_nll(infer(m_soft, Xval), yval),
            "nll_test": _multiclass_nll(z_test, yte),
        })
        row.update({"epoch": ep, "seed": seed})
        rows.append(row)

        if verbose and (ep <= 5 or ep % 5 == 0 or ep == epochs):
            print(f"    ep{ep:>3}  bit_err={row['bit_error']:.4f} "
                  f"ECE={row['ece_bit']:.4f}  T_med={row['T_nll_median']:.3f} "
                  f"(T<1: {row['T_nll_frac_below_1']:.0%})  "
                  f"tau_hat={row['tau_hat_median']:.3f}  "
                  f"sig_eff={row['sigma_eff_biterror']:.3f}  "
                  f"nll val={row['nll_val']:.3f}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 seed, 3 epochs")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    seeds = (0,) if args.smoke else SEEDS
    epochs = 3 if args.smoke else EPOCHS

    print(f"device={DEVICE}  M={M}  PCA={NPCA}  epochs={epochs}  seeds={list(seeds)}")
    t0, rows = time.time(), []
    for s in seeds:
        print(f"  seed {s}")
        rows.extend(run_seed(s, epochs))

    df = pd.DataFrame(rows)
    tag = "_smoke" if args.smoke else ""
    df.to_excel(RESULTS / f"b4_epoch_raw{tag}.xlsx", index=False)
    df.groupby("epoch").agg(["mean", "std"]).to_excel(
        RESULTS / f"b4_epoch_summary{tag}.xlsx")

    if not args.smoke:
        _report(df)
        _plot(df)
    print(f"\nWrote {RESULTS}  ({time.time() - t0:.0f}s)")


def _report(df: pd.DataFrame) -> None:
    g = df.groupby("epoch").mean(numeric_only=True)
    print("\n" + "=" * 78)
    print("Do discrimination and calibration move in opposite directions?")
    print("=" * 78)
    first, last = g.iloc[0], g.iloc[-1]
    best_val = int(g.nll_val.idxmin())
    print(f"  validation NLL is minimised at epoch {best_val} "
          f"(of {int(g.index.max())})")
    for name, col, kind in (
            ("per-bit error", "bit_error", "discrimination"),
            ("per-bit Brier", "brier", "discrimination"),
            ("sigma_eff (bit-error)", "sigma_eff_biterror", "discrimination"),
            ("ECOC decode error", "ecoc_decode_error", "discrimination"),
            ("per-bit ECE", "ece_bit", "calibration"),
            ("median T (NLL)", "T_nll_median", "calibration"),
            ("median tau-hat", "tau_hat_median", "calibration"),
            ("softmax top-1 error", "softmax_top1_error", "discrimination"),
            ("softmax ECE", "softmax_ece", "calibration"),
            ("validation NLL", "nll_val", "calibration")):
        arrow = "down" if last[col] < first[col] else "up  "
        print(f"  {kind:15s} {name:22s} {first[col]:8.4f} -> {last[col]:8.4f}  {arrow}"
              f"   (at best-val epoch: {g.loc[best_val, col]:.4f})")

    below = g.T_nll_frac_below_1
    crossed = below.iloc[0] > 0.5 and below.iloc[-1] < 0.5
    print(f"\n  fraction of columns with T < 1: {below.iloc[0]:.0%} (ep1) -> "
          f"{below.iloc[-1]:.0%} (ep{int(g.index.max())})")
    print(f"  -> temperature crosses 1 during training: {crossed}")
    print(f"  tau-hat undefined fraction: {g.tau_undefined_frac.mean():.1%} of columns")
    print("=" * 78)


def _plot(df: pd.DataFrame) -> None:
    g = df.groupby("epoch")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    for col, lab in (("bit_error", "per-bit error"), ("brier", "per-bit Brier"),
                     ("ecoc_decode_error", "ECOC decode error"),
                     ("softmax_top1_error", "softmax top-1 error")):
        ax.plot(g[col].mean().index, g[col].mean(), label=lab)
    ax.set_xlabel("epoch"); ax.set_ylabel("error")
    ax.set_title("discrimination improves monotonically", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    for col, lab in (("ece_bit", "per-bit ECE"), ("softmax_ece", "softmax ECE")):
        ax.plot(g[col].mean().index, g[col].mean(), label=lab)
    ax2 = ax.twinx()
    m, s = g.nll_val.mean(), g.nll_val.std()
    ax2.errorbar(m.index, m, yerr=s, color="tab:red", alpha=0.5, lw=1,
                 label="validation NLL")
    ax2.set_ylabel("validation NLL", color="tab:red")
    ax.set_xlabel("epoch"); ax.set_ylabel("ECE")
    ax.set_title("calibration does not", fontsize=10)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)

    ax = axes[2]
    m, s = g.sigma_eff_biterror.mean(), g.sigma_eff_biterror.std()
    ax.errorbar(m.index, m, yerr=s, marker="o", ms=3, capsize=2,
                label=r"$\sigma_{\rm eff}$ from bit error (discrimination)")
    m, s = g.tau_hat_median.mean(), g.tau_hat_median.std()
    ax.errorbar(m.index, m, yerr=s, marker="s", ms=3, capsize=2,
                label=r"observable $\hat\tau$ (calibration)")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel("epoch"); ax.set_ylabel("noise scale")
    ax.set_title("two different 'noises', measured on the same model", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("CIFAR-100, frozen ResNet-50 features, shared-trunk MLP with "
                 "BCH(31,11) heads: discrimination vs calibration along the epoch axis",
                 fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"fig_b4_epoch.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
