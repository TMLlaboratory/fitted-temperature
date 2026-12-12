"""Why the representation-mismatch failure cannot be fixed by a better diagnostic.

b1_honest_validation.py found the observable estimator breaks when the
representation that produced theta* and the one estimating it differ.
b2_detect_mismatch.py then tried four observable diagnostics to flag that
condition and none of them worked. This script shows the
reason is not a shortage of ingenuity: the condition is NOT IDENTIFIABLE from the
classifier's outputs and labels.

THE COUNT. The manuscript's model has the classifier report

    a_hat = a* + eps,        a* ~ N(0, s^2),  eps ~ N(0, tau^2)

so two unknowns, and two observables to pin them down: V = Var(a_hat) and the
slope of the calibration curve. Exactly determined -- this is what makes the
observable estimator possible.

With a representation that cannot express theta*, the classifier reports instead

    a_hat = alpha a* + eps,  alpha < 1

which is THREE unknowns (s^2, alpha, tau^2) against the SAME two observables. One
degree of freedom is left free, and it is precisely the one that separates a
narrow prior from a deficient representation.

The quantity the estimator is graded against in b1_honest_validation.py is
    tau^2_oracle = Var(a_hat - a*) = (1-alpha)^2 s^2 + tau^2
whose first term lives entirely in the unidentified direction.

WHAT THIS SCRIPT DOES. It solves for a family of (alpha, s^2, tau^2) triples that
all produce the same V and the same calibration slope -- hence, to the precision
of the probit approximation, the same joint law of (a_hat, y) -- and then runs the
actual estimator on data simulated from each. The estimator must return the same
answer for all of them, because its inputs are the same; meanwhile the truth it is
scored against varies several-fold.

Run from repo root::

    uv run python calibration/src/b2_identifiability_proof.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import fsolve

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from logit_noise_numerics import fit_platt, tau_sq_from_T_and_var  # noqa: E402

RESULTS = _HERE.parent / "results" / "b2_detect"
ALPHAS = (1.0, 0.8, 0.6, 0.4)
BASE = {"alpha": 1.0, "s_sq": 2.0, "tau_sq": 1.0}
N = 800_000


def observables(alpha: float, s_sq: float, tau_sq: float) -> tuple[float, float]:
    """(V, calibration slope) -- everything a practitioner can measure.

    (a_hat, a*) is jointly Gaussian with Var(a*) = s^2, Var(a_hat) = alpha^2 s^2 +
    tau^2 and Cov = alpha s^2. Then a* | a_hat is Gaussian and the MacKay/probit
    approximation gives P(y=1 | a_hat) = sigmoid(k a_hat) with the k below.
    """
    V = alpha ** 2 * s_sq + tau_sq
    C = alpha * s_sq
    resid = s_sq - C ** 2 / V
    return V, (C / V) / np.sqrt(1.0 + np.pi * resid / 8.0)


def matching_family(target_V: float, target_k: float) -> list[dict]:
    """Triples with different alpha that reproduce the SAME two observables."""
    out = []
    for a in ALPHAS:
        def eqs(p, a=a):
            V, k = observables(a, abs(p[0]), abs(p[1]))
            return [V - target_V, k - target_k]
        s_sq, tau_sq = np.abs(fsolve(eqs, [BASE["s_sq"], BASE["tau_sq"]]))
        V, k = observables(a, s_sq, tau_sq)
        out.append({"alpha": a, "s_sq": s_sq, "tau_sq": tau_sq, "V": V, "slope": k,
                    "tau_sq_oracle": (1 - a) ** 2 * s_sq + tau_sq})
    return out


def simulate(alpha: float, s_sq: float, tau_sq: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    a_star = rng.normal(0.0, np.sqrt(s_sq), N)
    y = (rng.random(N) < 1.0 / (1.0 + np.exp(-a_star))).astype(np.float64)
    a = alpha * a_star + rng.normal(0.0, np.sqrt(tau_sq), N)
    w, _ = fit_platt(a, y)
    V = float(np.var(a))
    return {"V_sim": V, "slope_sim": float(w),
            "tau_sq_hat": float(tau_sq_from_T_and_var(1.0 / w if w > 0 else np.inf, V)),
            "tau_sq_oracle_sim": float(np.var(a - a_star))}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tV, tk = observables(**{"alpha": BASE["alpha"], "s_sq": BASE["s_sq"],
                            "tau_sq": BASE["tau_sq"]})
    fam = matching_family(tV, tk)
    for i, row in enumerate(fam):
        row.update(simulate(row["alpha"], row["s_sq"], row["tau_sq"], seed=100 + i))
    df = pd.DataFrame(fam)
    df["relerr_if_graded_against_oracle"] = (
        (df.tau_sq_hat - df.tau_sq_oracle_sim).abs() / df.tau_sq_oracle_sim)

    print("=" * 88)
    print("A representation deficit is NOT identifiable from (a_hat, y)")
    print("=" * 88)
    print("\nFour configurations constructed to share the same two observables:\n")
    print(df[["alpha", "s_sq", "tau_sq", "V_sim", "slope_sim", "tau_sq_hat",
              "tau_sq_oracle_sim", "relerr_if_graded_against_oracle"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    spread_obs = float(df.tau_sq_hat.max() / df.tau_sq_hat.min())
    spread_true = float(df.tau_sq_oracle_sim.max() / df.tau_sq_oracle_sim.min())
    v_spread = float(df.V_sim.max() / df.V_sim.min())
    k_spread = float(df.slope_sim.max() / df.slope_sim.min())
    print(f"\n  observables agree:   Var(a_hat) varies {v_spread:.4f}x, "
          f"calibration slope {k_spread:.4f}x")
    print(f"  the estimator returns essentially one number: spread {spread_obs:.3f}x")
    print(f"  the truth it is graded against spans:                 {spread_true:.3f}x")
    print(f"  induced relative error: {df.relerr_if_graded_against_oracle.min():.3f} "
          f"to {df.relerr_if_graded_against_oracle.max():.3f}")

    print("\n" + "-" * 88)
    print("CONSEQUENCE")
    print("-" * 88)
    print("  No function of (a_hat, y) can separate these four cases, because they")
    print("  induce the same law. The four diagnostics of b2_detect_mismatch did not fail through bad")
    print("  luck; no observable diagnostic can succeed.")
    print()
    print("  So the estimator identifies tau^2 only UNDER THE ASSUMPTION that the")
    print("  classifier's representation can express theta* (alpha = 1), and that")
    print("  assumption is not testable from the classifier's own outputs. It has to")
    print("  be argued from how the model was built, or bounded by other means.")
    print("=" * 88)
    df.to_excel(RESULTS / "b2_identifiability_proof.xlsx", index=False)
    print(f"\nWrote {RESULTS / 'b2_identifiability_proof.xlsx'}")


if __name__ == "__main__":
    main()
