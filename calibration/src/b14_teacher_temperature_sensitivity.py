"""How much does alpha depend on the teacher temperature?

In b1 / b7 the teacher temperature T_teach is chosen per model pair by the validity
rule (first valid value of the grid), and every reported alpha (CIFAR-100 1.09,
CIFAR-10 1.66 in the matched condition) is conditional on that choice. The grid itself
was only used to check validity of p*; no student was ever trained at another T_teach.

This script re-runs the b1 pipeline UNCHANGED (via b7's taps, which record alpha,
tau^2_oracle, Platt etc. per column x epoch) with T_teach FORCED to each value of a
small grid, for the matched condition only. The validity verdict of p* at the forced
T_teach is recorded but does not stop the run.

Pre-registered (fixed before the run):
  * unit = model pair; per pair, the median over in-regime ("S1") epochs (>= 95% of
    columns with T_nll > 1) of the per-epoch column median of alpha, rho_alpha, rel. error;
  * report, per dataset and T_teach, the median over the 5 pairs;
  * sensitivity = max/min over the grid of that median alpha. No pass/fail criterion:
    this is a descriptive robustness check for the limitations section.

Run from repo root::

    uv run python calibration/src/b14_teacher_temperature_sensitivity.py [--smoke]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import b7_column_anatomy as b7  # noqa: E402  (patches b1 with the per-column taps)

b1 = b7.b1
RESULTS = _HERE.parent / "results" / "b14_teacher_T"

GRID = {"cifar100": (1.5, 2.0, 3.0, 4.0), "cifar10": (1.5, 2.0, 3.0, 4.0)}

_orig_check = b1.check_validity


def _forced_check(pstar, z):
    v = _orig_check(pstar, z)
    b7.CTX["pstar_valid"] = bool(v["valid"])
    v = dict(v)
    v["valid"] = True              # force the grid's single value to be used
    return v


b1.check_validity = _forced_check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    seeds = (0,) if args.smoke else b1.SEEDS
    te, se = (4, 4) if args.smoke else (b1.TEACHER_EPOCHS, b1.STUDENT_EPOCHS)
    datasets = ("cifar10",) if args.smoke else ("cifar100", "cifar10")
    t0 = time.time()
    for ds in datasets:
        ncols = b1.DATASETS[ds]["code"][0]
        for T in GRID[ds][:1] if args.smoke else GRID[ds]:
            b1.T_TEACH_GRID = (T,)
            for s in seeds:
                b7.CTX.update(dataset=ds, condition="matched", seed=s, ncols=ncols,
                              col_counter=0, epoch=None, T_teach_forced=T)
                b1.run_cell(ds, "matched", s, te, se, verbose=False)
                print(f"  {ds} T_teach={T} seed{s} valid={b7.CTX.get('pstar_valid')} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(b7.ROWS).to_parquet(RESULTS / "b14_columns_partial.parquet")
    cols = pd.DataFrame(b7.ROWS)
    cols.to_parquet(RESULTS / ("b14_columns_smoke.parquet" if args.smoke
                               else "b14_columns.parquet"))
    analyse(cols)


def analyse(cols: pd.DataFrame) -> None:
    key = ["dataset", "T_teach_forced", "seed"]
    cols = cols.copy()
    cols["rho_alpha"] = (1 - cols.alpha) ** 2 * cols.s_sq / cols.tau_sq_oracle
    frac = cols.groupby(key + ["epoch"]).T_nll.apply(lambda t: (t > 1).mean()).rename("frac")
    cols = cols.join(frac, on=key + ["epoch"])
    reg = cols[cols.frac >= b1.EPOCH_RULE_MIN_FRAC_T_ABOVE_1]
    ep = reg.groupby(key + ["epoch", "pstar_valid"])[["alpha", "rho_alpha"]].median()
    pair = ep.groupby(key + ["pstar_valid"]).median().reset_index()
    n_ep = reg.groupby(key).epoch.nunique().rename("n_s1_epochs")
    pair = pair.join(n_ep, on=key)
    out = (pair.groupby(["dataset", "T_teach_forced"])
           .agg(n_pairs=("seed", "size"), pstar_valid=("pstar_valid", "mean"),
                alpha_med=("alpha", "median"), alpha_min=("alpha", "min"),
                alpha_max=("alpha", "max"), rho_alpha_med=("rho_alpha", "median"))
           .reset_index())
    print("\npair-level medians over (S1) epochs, matched condition")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for ds, g in out.groupby("dataset"):
        print(f"{ds}: alpha range over T_teach grid {g.alpha_med.min():.3f}"
              f"--{g.alpha_med.max():.3f} (ratio {g.alpha_med.max() / g.alpha_med.min():.2f})")
    with pd.ExcelWriter(RESULTS / "b14_summary.xlsx") as w:
        out.to_excel(w, sheet_name="summary", index=False)
        pair.to_excel(w, sheet_name="pairs", index=False)


if __name__ == "__main__":
    main()
