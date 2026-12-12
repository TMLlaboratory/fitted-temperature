"""Numerically careful primitives for the logit-noise calibration experiments.

Everything here is float64 by construction. This matters: an earlier float32 run
underestimated tau-hat by ~20% because sklearn's ``predict_proba`` inherits the
input dtype, and float32 saturates at logit 16.64 -- inside the 1e-8 clip bound
of 18.42, so the clip never fires and the saturation is silent.

Group logits are computed as LSE_{k in S}(z) - LSE_{k not in S}(z), never by
subtracting probabilities. Binary NLL uses logaddexp so it does not saturate.

Run the self-tests with::

    uv run python calibration/src/logit_noise_numerics.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

__all__ = [
    "center_logits",
    "group_logit",
    "group_logit_grad",
    "binary_nll",
    "fit_temperature",
    "fit_platt",
    "tau_from_T",
    "T_from_tau",
    "residual_tau",
    "T_proper_prior",
    "tau_sq_from_T_and_var",
    "gauge_basis",
    "design_matrix",
    "solve_sigma",
]


# ─── logit-space helpers ──────────────────────────────────────────────────

def center_logits(z: np.ndarray) -> np.ndarray:
    """Remove the softmax gauge freedom by centering each row.

    softmax(z) == softmax(z + c*1), so only the centered part of z is
    identifiable. Centering makes that explicit everywhere downstream.
    """
    z = np.asarray(z, dtype=np.float64)
    return z - z.mean(axis=-1, keepdims=True)


def group_logit(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """logit of Pr(Y in S) implied by logits ``z``.

    For z = log p (up to a constant), LSE_S(z) - LSE_Sc(z) is exactly
    log( sum_{k in S} p_k / sum_{k not in S} p_k ), i.e. the true group logit.
    Computed via logsumexp so it is exact for extreme logits.

    Parameters
    ----------
    z : (N, M) logits
    mask : (M,) boolean, True for classes in the positive group S

    Returns
    -------
    (N,) group logits
    """
    z = np.asarray(z, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or mask.all():
        raise ValueError("mask must select a proper non-empty subset")
    return logsumexp(z[:, mask], axis=1) - logsumexp(z[:, ~mask], axis=1)


def group_logit_grad(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gradient of :func:`group_logit` w.r.t. z.

    d/dz_k [LSE_S(z) - LSE_Sc(z)] = softmax_S(z)_k  if k in S
                                    -softmax_Sc(z)_k if k not in S

    where softmax_S is the softmax restricted to (and normalised within) S.
    The result sums to 1 - 1 = 0 for every sample, so it lies in the identifiable
    subspace 1-perp -- consistent with the softmax gauge.

    Returns
    -------
    (N, M) gradients
    """
    z = np.asarray(z, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    g = np.zeros_like(z)
    for sel, sign in ((mask, 1.0), (~mask, -1.0)):
        sub = z[:, sel]
        w = np.exp(sub - logsumexp(sub, axis=1, keepdims=True))
        g[:, sel] = sign * w
    return g


# ─── temperature fitting (labels only -- no theta* required) ──────────────

def binary_nll(a: np.ndarray, y: np.ndarray, T: float) -> float:
    """Mean binary NLL of sigmoid(a / T) against labels y in {0, 1}.

    Uses logaddexp(0, -s*a/T) with s = 2y-1, which never saturates. Computing
    this through probabilities instead saturates for |a| > 18.42 and silently
    biases the fitted temperature.
    """
    a = np.asarray(a, dtype=np.float64)
    s = 2.0 * np.asarray(y, dtype=np.float64) - 1.0
    return float(np.mean(np.logaddexp(0.0, -s * a / T)))


def fit_temperature(a: np.ndarray, y: np.ndarray,
                    bounds: tuple[float, float] = (0.02, 50.0)) -> float:
    """Temperature minimising binary NLL. Uses labels only, never theta*.

    This is the observable counterpart of the oracle tau-hat = std(theta_hat - theta*).
    T < 1 is allowed and returned as-is: it signals underconfidence, which the
    T = sqrt(1 + pi*tau^2/8) correspondence cannot represent, and we want to see it
    rather than clip it away.
    """
    res = minimize_scalar(lambda logT: binary_nll(a, y, np.exp(logT)),
                          bounds=(np.log(bounds[0]), np.log(bounds[1])),
                          method="bounded",
                          options={"xatol": 1e-8})
    return float(np.exp(res.x))


def fit_platt(a: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit sigmoid(w*a + b) by NLL. Returns (slope w, intercept b). Labels only.

    Under a Gaussian prior theta* ~ N(m, s^2) the MacKay-approximated Bayes
    estimator is sigma(A*theta_hat + (1-A)m) / sqrt(1+pi v^2/8)), so the Platt
    slope is w = A/sqrt(1+pi v^2/8) = 1/T_eff and the intercept absorbs the prior
    mean. For an unbalanced code column m is far from 0, and a temperature-only
    fit (forced through b = 0) mis-estimates the slope badly. Use 1/w, not the
    temperature-only T, as the input to :func:`tau_sq_from_T_and_var`.
    """
    a = np.asarray(a, dtype=np.float64)
    s = 2.0 * np.asarray(y, dtype=np.float64) - 1.0

    def nll(p):
        return float(np.mean(np.logaddexp(0.0, -s * (p[0] * a + p[1]))))

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="Nelder-Mead",
                   options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
    return float(res.x[0]), float(res.x[1])


def tau_from_T(T: np.ndarray | float) -> np.ndarray | float:
    """tau^2 = (8/pi)(T^2 - 1). Returns tau^2, which is NEGATIVE when T < 1.

    We deliberately return the signed value. A negative entry means the column
    needs sharpening, which the generative model cannot produce -- that is a
    diagnostic, not an error to be swallowed.
    """
    T = np.asarray(T, dtype=np.float64)
    return (8.0 / np.pi) * (T ** 2 - 1.0)


def T_from_tau(tau: np.ndarray | float) -> np.ndarray | float:
    """T = sqrt(1 + pi*tau^2/8)."""
    tau = np.asarray(tau, dtype=np.float64)
    return np.sqrt(1.0 + np.pi * tau ** 2 / 8.0)


def residual_tau(a_hat: np.ndarray, a_star: np.ndarray) -> float:
    """Oracle noise SD: std of the group-logit residual. Requires theta*."""
    return float(np.std(np.asarray(a_hat, dtype=np.float64)
                        - np.asarray(a_star, dtype=np.float64)))


# ─── proper-prior temperature: what an NLL fit actually estimates ─────────

def T_proper_prior(tau_sq: np.ndarray | float, var_hat: np.ndarray | float
                   ) -> np.ndarray | float:
    """Effective temperature under a zero-mean Gaussian prior on theta*.

    The paper's correspondence T = sqrt(1 + pi*tau^2/8) is the FLAT-prior limit.
    A temperature fitted by validation NLL does not estimate that: with a proper
    prior theta* ~ N(0, s^2) the posterior mean is A*theta_hat with the shrinkage
    A = s^2/(s^2 + tau^2), so the MacKay-approximated Bayes estimator is
    sigma(theta_hat / T_eff) with

        T_eff = sqrt(1 + pi*v^2/8) / A,   v^2 = s^2 tau^2 / (s^2 + tau^2).

    The fitted temperature therefore conflates NOISE with PRIOR SHRINKAGE.

    The key observation making this useful: s^2 + tau^2 = Var(theta_hat) is
    OBSERVABLE from the model's logits alone -- no labels and no theta*. Writing
    V = Var(theta_hat) and eliminating s^2 = V - tau^2 gives a one-unknown
    equation, inverted by :func:`tau_sq_from_T_and_var`.

    Parameters
    ----------
    tau_sq : noise variance (must satisfy 0 <= tau_sq < var_hat)
    var_hat : observed variance of the predicted logit
    """
    tau_sq = np.asarray(tau_sq, dtype=np.float64)
    V = np.asarray(var_hat, dtype=np.float64)
    A = (V - tau_sq) / V
    v_sq = tau_sq * A
    return np.sqrt(1.0 + np.pi * v_sq / 8.0) / A


def tau_sq_from_T_and_var(T: np.ndarray | float, var_hat: np.ndarray | float
                          ) -> np.ndarray | float:
    """Invert :func:`T_proper_prior` for tau^2, using only observable quantities.

    T comes from a validation-NLL fit (labels only); var_hat from the logits.
    Neither requires theta*, so this is an OBSERVABLE noise-variance estimator --
    the thing the reviewers asked for and the flat-prior formula cannot provide.

    T_eff is strictly increasing in tau^2 on [0, V), from 1 to +infinity, so the
    inverse is unique. Solved by bisection. Returns NaN where T <= 1 (which means
    the column needs sharpening -- outside the model, and reported as such).
    """
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    V = np.atleast_1d(np.asarray(var_hat, dtype=np.float64))
    T, V = np.broadcast_arrays(T, V)
    out = np.full(T.shape, np.nan, dtype=np.float64)

    ok = (T > 1.0) & (V > 0)
    lo = np.zeros(T.shape)
    hi = V * (1.0 - 1e-12)
    for _ in range(200):                       # bisection: ~1e-60 relative width
        mid = 0.5 * (lo + hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            too_small = T_proper_prior(mid, V) < T
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    out[ok] = (0.5 * (lo + hi))[ok]
    return out if out.size > 1 else float(out[0])


# ─── identifying Sigma from many columns ──────────────────────────────────

def gauge_basis(M: int) -> np.ndarray:
    """Orthonormal basis U (M x M-1) of the subspace orthogonal to the all-ones vector.

    Sigma only ever enters through g^T Sigma g with 1^T g = 0, so only the
    centered part C Sigma C is identifiable (C = I - 11^T/M). Writing
    Sigma_c = U W U^T reduces the unknowns to the M(M-1)/2 free entries of the
    symmetric (M-1)x(M-1) matrix W, with no residual gauge freedom.
    """
    Q, _ = np.linalg.qr(np.column_stack([np.ones(M), np.random.default_rng(0)
                                         .standard_normal((M, M - 1))]))
    return Q[:, 1:]


def _sym_index(d: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(d)


def design_matrix(grads: list[np.ndarray], U: np.ndarray) -> np.ndarray:
    """Rows are the linear functionals mapping W to tau_j^2.

    For column j, tau_j^2 ~= E_x[ g_j(x)^T Sigma g_j(x) ] = <B_j, W> with
    h_j = U^T g_j and B_j = E_x[h_j h_j^T]. Off-diagonal entries of the
    symmetric parametrisation get a factor of 2 so that <B, W> is recovered by a
    plain dot product over the upper triangle.

    Parameters
    ----------
    grads : list of (N, M) gradient arrays, one per code column
    U : (M, M-1) gauge basis from :func:`gauge_basis`

    Returns
    -------
    (n_cols, M(M-1)/2) design matrix
    """
    d = U.shape[1]
    iu, ju = _sym_index(d)
    rows = []
    for g in grads:
        h = np.asarray(g, dtype=np.float64) @ U          # (N, d)
        B = (h.T @ h) / h.shape[0]                        # (d, d) = E[h h^T]
        w = B[iu, ju] * np.where(iu == ju, 1.0, 2.0)
        rows.append(w)
    return np.asarray(rows, dtype=np.float64)


def solve_sigma(design: np.ndarray, tau_sq: np.ndarray, U: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-squares recovery of the identifiable part of Sigma.

    Returns
    -------
    sigma_c : (M, M) estimate of C Sigma C
    resid : (n_cols,) residuals of the linear system
    rel_resid : ||resid|| / ||tau_sq||, the goodness-of-fit statistic. Because
        the system is heavily over-determined this is a genuine test of the
        generative model that never touches theta*.
    """
    d = U.shape[1]
    iu, ju = _sym_index(d)
    w, *_ = np.linalg.lstsq(design, np.asarray(tau_sq, dtype=np.float64), rcond=None)
    W = np.zeros((d, d), dtype=np.float64)
    W[iu, ju] = w
    W = W + W.T - np.diag(np.diag(W))
    sigma_c = U @ W @ U.T
    resid = design @ w - tau_sq
    denom = np.linalg.norm(tau_sq)
    return sigma_c, resid, float(np.linalg.norm(resid) / denom) if denom > 0 else np.inf


# ─── self-tests ───────────────────────────────────────────────────────────

def _test_group_logit_matches_probabilities():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((500, 6)) * 2.0
    mask = np.array([True, True, False, False, True, False])
    p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    pS = p[:, mask].sum(1)
    expected = np.log(pS) - np.log1p(-pS)
    got = group_logit(z, mask)
    assert np.allclose(got, expected, atol=1e-10), np.abs(got - expected).max()


def _test_group_logit_survives_extreme_logits():
    # float32 would round these; the probability route would saturate.
    z = np.array([[300.0, -300.0, 0.0, 0.0]])
    mask = np.array([True, False, False, False])
    got = group_logit(z, mask)
    assert np.isfinite(got).all() and got[0] > 290.0, got


def _test_grad_matches_finite_differences():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((4, 7))
    mask = np.array([True, False, True, True, False, False, True])
    ana = group_logit_grad(z, mask)
    eps = 1e-6
    num = np.zeros_like(z)
    for k in range(z.shape[1]):
        dz = np.zeros_like(z)
        dz[:, k] = eps
        num[:, k] = (group_logit(z + dz, mask) - group_logit(z - dz, mask)) / (2 * eps)
    assert np.allclose(ana, num, atol=1e-6), np.abs(ana - num).max()


def _test_grad_is_gauge_consistent():
    rng = np.random.default_rng(2)
    z = rng.standard_normal((50, 5))
    mask = np.array([True, True, False, False, False])
    g = group_logit_grad(z, mask)
    assert np.allclose(g.sum(axis=1), 0.0, atol=1e-12)


def _test_nll_does_not_saturate():
    a = np.array([-60.0, 60.0])
    y = np.array([1.0, 0.0])            # both maximally wrong
    v = binary_nll(a, y, 1.0)
    assert np.isfinite(v) and v > 50.0, v


def _test_fit_temperature_recovers_injected_scaling():
    rng = np.random.default_rng(3)
    n = 400_000
    a_true = rng.uniform(-6, 6, n)
    p = 1.0 / (1.0 + np.exp(-a_true))
    y = (rng.random(n) < p).astype(np.float64)
    T_true = 1.7
    T_hat = fit_temperature(a_true * T_true, y)   # observed logits are inflated
    assert abs(T_hat - T_true) < 0.03, (T_hat, T_true)


def _test_tau_T_roundtrip():
    tau = np.array([0.0, 0.3, 1.0, 2.5])
    assert np.allclose(tau_from_T(T_from_tau(tau)), tau ** 2, atol=1e-12)
    assert tau_from_T(0.5) < 0.0          # underconfidence -> negative tau^2


def _test_platt_recovers_slope_and_intercept():
    rng = np.random.default_rng(11)
    n, w_true, b_true = 400_000, 0.6, -0.9
    a = rng.uniform(-8, 8, n)
    p = 1.0 / (1.0 + np.exp(-(w_true * a + b_true)))
    y = (rng.random(n) < p).astype(np.float64)
    w, b = fit_platt(a, y)
    assert abs(w - w_true) < 0.02 and abs(b - b_true) < 0.03, (w, b)


def _test_platt_beats_temperature_when_prior_mean_is_offset():
    # Unbalanced column: the prior over the true logit is centred away from 0.
    rng = np.random.default_rng(12)
    n, m, s, tau = 400_000, -2.2, 1.3, 0.9
    theta_star = m + rng.standard_normal(n) * s
    theta_hat = theta_star + rng.standard_normal(n) * tau
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-theta_star))).astype(np.float64)
    V = float(np.var(theta_hat))
    w, _ = fit_platt(theta_hat, y)
    err_platt = abs(tau_sq_from_T_and_var(1.0 / w, V) - tau ** 2) / tau ** 2
    err_temp = abs(tau_sq_from_T_and_var(fit_temperature(theta_hat, y), V)
                   - tau ** 2) / tau ** 2
    assert err_platt < 0.15, err_platt
    assert err_platt < err_temp, (err_platt, err_temp)


def _test_proper_prior_roundtrip():
    V = np.array([0.5, 1.0, 4.0, 12.0])
    tau_sq = np.array([0.1, 0.4, 1.0, 6.0])
    T = T_proper_prior(tau_sq, V)
    assert np.all(T > 1.0)
    back = tau_sq_from_T_and_var(T, V)
    assert np.allclose(back, tau_sq, rtol=1e-8), np.abs(back - tau_sq).max()


def _test_proper_prior_reduces_to_flat_prior_when_prior_is_diffuse():
    # s^2 >> tau^2  =>  shrinkage A -> 1, v^2 -> tau^2, T_eff -> flat-prior T.
    tau_sq = 0.5
    flat = float(T_from_tau(np.sqrt(tau_sq)))
    for V in (10.0, 100.0, 1e4):
        assert abs(T_proper_prior(tau_sq, V) - flat) < 3.0 / V, V


def _test_proper_prior_recovers_a_simulated_nll_fit():
    # Simulate the exact generative story and check the observable estimator
    # returns the injected tau^2 from (NLL-fitted T, observed logit variance).
    rng = np.random.default_rng(7)
    n, s, tau = 600_000, 1.4, 0.8
    theta_star = rng.standard_normal(n) * s
    theta_hat = theta_star + rng.standard_normal(n) * tau
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-theta_star))).astype(np.float64)
    T_hat = fit_temperature(theta_hat, y)
    tau_sq_hat = tau_sq_from_T_and_var(T_hat, float(np.var(theta_hat)))
    assert abs(tau_sq_hat - tau ** 2) / tau ** 2 < 0.08, (tau_sq_hat, tau ** 2)
    # and the flat-prior formula must be materially WORSE, which is the point
    flat = float(tau_from_T(T_hat))
    assert abs(flat - tau ** 2) > 3 * abs(tau_sq_hat - tau ** 2), (flat, tau_sq_hat)


def _test_gauge_basis_is_orthonormal_and_centered():
    U = gauge_basis(9)
    assert np.allclose(U.T @ U, np.eye(8), atol=1e-12)
    assert np.allclose(U.sum(axis=0), 0.0, atol=1e-10)


def _test_solve_sigma_recovers_a_known_matrix():
    rng = np.random.default_rng(4)
    M, N = 8, 3000
    A = rng.standard_normal((M, M))
    Sigma = A @ A.T / M + 0.2 * np.eye(M)
    C = np.eye(M) - np.ones((M, M)) / M
    Sigma_c = C @ Sigma @ C
    U = gauge_basis(M)
    grads, tau_sq = [], []
    for _ in range(120):                      # over-determined: 120 >> 28 unknowns
        mask = np.zeros(M, dtype=bool)
        k = rng.integers(1, M)
        mask[rng.choice(M, size=k, replace=False)] = True
        g = rng.standard_normal((N, M))
        g -= g.mean(axis=1, keepdims=True)    # gauge-consistent, like real grads
        grads.append(g)
        tau_sq.append(np.mean(np.einsum("ni,ij,nj->n", g, Sigma, g)))
    design = design_matrix(grads, U)
    est, _, rel = solve_sigma(design, np.asarray(tau_sq), U)
    err = np.linalg.norm(est - Sigma_c) / np.linalg.norm(Sigma_c)
    assert err < 1e-8, err
    assert rel < 1e-10, rel


def _run_self_tests():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("_test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_self_tests()
