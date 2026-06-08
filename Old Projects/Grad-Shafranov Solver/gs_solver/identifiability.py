"""identifiability.py — Phase 11: two-layer identifiability analysis.

The central intellectual core of the thesis.  Computes which directions
in parameter space (Layer 1, basis-dependent) and which profile shapes
j_φ(ψ̄) (Layer 2, basis-independent in the large-K limit) are visible to
sparse external magnetics.

Two layers
----------
Layer 1 — parameterization-dependent.  At a fixed K, eigen-decompose
the Fisher information I(θ) = Jᵀ Σ⁻¹ J.  Eigenvectors with small
eigenvalues are *sloppy* directions in θ-space (poorly informed by data);
eigenvectors with large eigenvalues are *stiff* (well informed).  Which
specific eigenvectors are sloppy depends on the basis.

Layer 2 — parameterization-independent.  As K → ∞, the right singular
vectors of J ∈ ℝ^(m×K) (treated as profile shapes via the spline basis
matrix) converge to the principal modes of the observation operator
G : j_φ(·) → y.  The rank r = rank(I(θ)) saturates at some r < K once
K is fine enough to resolve the null space — that saturation value r is
the number of *functionally identifiable* profile degrees of freedom from
the given sensors, and it is invariant under smooth reparameterization
(Rothenberg 1971).

Numerics conventions
--------------------
- All pure-math here is NumPy/SciPy.  No JAX.  JAX-traced surrogate
  Jacobians come in via ``surrogate.jacobian(theta)`` returning a NumPy
  array, which we then consume.
- ``Sigma_inv`` may be a (m,) diagonal vector or a (m, m) matrix —
  GS diagnostics are diagonal in practice, so the vector path is the
  fast path.
- Effective rank uses a *relative* threshold: count of eigenvalues
  exceeding ``eps_rel * lambda_max``.  Invariant under uniform σ
  rescaling — captures the *structural* rank of I(θ).
- The thesis also reports *informed* rank: count of I(θ) eigenvalues
  exceeding the corresponding prior precision eigenvalue along the same
  eigenvector.  Sensitive to σ — used for the noise sweep where the
  whole point is to track how data informativeness scales.

NaN propagation
---------------
Any NaN in a Jacobian fed in propagates to the Fisher matrix (NaN +
finite = NaN).  ``eigenspectrum_analysis`` raises ValueError on NaN
input rather than returning garbage rank numbers — callers should
filter or impute before calling.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TYPE_CHECKING

import numpy as np
from scipy.interpolate import BSpline

from .profiles import PolynomialProfile, SplineProfile, _make_clamped_knots

if TYPE_CHECKING:                                           # pragma: no cover
    from .diagnostics import NoiseModel
    from .forward_model import ForwardModel


# ────────────────────────────────────────────────────────────────────────────
# Layer 1 — Fisher information & eigenspectrum
# ────────────────────────────────────────────────────────────────────────────

def compute_fisher_information(
    J: np.ndarray, Sigma_inv: np.ndarray
) -> np.ndarray:
    """Expected Fisher information I(θ) = Jᵀ Σ⁻¹ J for Gaussian noise.

    Parameters
    ----------
    J : (m, K) ndarray
        Forward Jacobian ∂G/∂θ.
    Sigma_inv : (m,) or (m, m) ndarray
        Diagonal vector or full inverse-covariance matrix of the
        observation noise.

    Returns
    -------
    I_theta : (K, K) ndarray, symmetric, PSD.
    """
    J = np.asarray(J, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J must be 2-D, got shape {J.shape}.")
    m, _ = J.shape
    Sigma_inv = np.asarray(Sigma_inv, dtype=float)
    if Sigma_inv.shape == (m,):
        I = J.T @ (J * Sigma_inv[:, None])
    elif Sigma_inv.shape == (m, m):
        I = J.T @ Sigma_inv @ J
    else:
        raise ValueError(
            f"Sigma_inv must be ({m},) or ({m},{m}), got {Sigma_inv.shape}."
        )
    # Symmetrise against round-off so eigvalsh returns real values.
    return 0.5 * (I + I.T)


@dataclass
class EigenSpectrum:
    """Result of an eigendecomposition of I(θ).

    Eigenvalues are sorted in *descending* order (largest first).
    ``rank`` counts eigenvalues exceeding ``eps_rel * λ_max``.
    ``stiff_directions`` are the columns of ``eigenvectors`` corresponding
    to the first ``rank`` eigenvalues; ``sloppy_directions`` are the rest.
    """
    eigenvalues: np.ndarray            # (K,) descending
    eigenvectors: np.ndarray           # (K, K) cols = eigvecs
    rank: int
    condition_number: float            # λ_max / max(λ_min, eps)
    stiff_directions: np.ndarray       # (K, rank)
    sloppy_directions: np.ndarray      # (K, K - rank)
    eps_rel: float
    threshold: float                   # eps_rel * λ_max


def eigenspectrum_analysis(
    I_theta: np.ndarray, eps_rel: float = 1e-3
) -> EigenSpectrum:
    """Eigendecompose I(θ) and split into stiff / sloppy subspaces.

    Parameters
    ----------
    I_theta : (K, K) symmetric ndarray
        Fisher information.
    eps_rel : float
        Relative threshold for the effective rank.  Default 1e-3 — chosen
        so that two eigenvalues counted as "stiff" differ by at most 3
        decades, matching the conventional "sloppy model" scale (Brown &
        Sethna 2003).

    Returns
    -------
    EigenSpectrum.

    Raises
    ------
    ValueError if ``I_theta`` contains NaN/Inf.
    """
    I_theta = np.asarray(I_theta, dtype=float)
    if I_theta.ndim != 2 or I_theta.shape[0] != I_theta.shape[1]:
        raise ValueError(f"I_theta must be square, got {I_theta.shape}.")
    if not np.all(np.isfinite(I_theta)):
        raise ValueError("I_theta contains NaN or Inf.")

    # eigvalsh assumes symmetric; we already symmetrised above but force again.
    M = 0.5 * (I_theta + I_theta.T)
    w, V = np.linalg.eigh(M)                       # ascending
    idx = np.argsort(w)[::-1]                      # descending
    w = w[idx]
    V = V[:, idx]

    lam_max = float(w[0]) if w.size else 0.0
    threshold = float(eps_rel) * max(lam_max, 0.0)
    rank = int(np.sum(w > threshold))

    lam_min_pos = float(w[w > 0].min()) if np.any(w > 0) else float("inf")
    if lam_min_pos == float("inf") or lam_max <= 0:
        cond = float("inf")
    else:
        cond = lam_max / lam_min_pos

    return EigenSpectrum(
        eigenvalues=w,
        eigenvectors=V,
        rank=rank,
        condition_number=cond,
        stiff_directions=V[:, :rank].copy(),
        sloppy_directions=V[:, rank:].copy(),
        eps_rel=float(eps_rel),
        threshold=threshold,
    )


# ────────────────────────────────────────────────────────────────────────────
# Layer 2 — SVD profile modes (basis-independent in the large-K limit)
# ────────────────────────────────────────────────────────────────────────────

def spline_basis_matrix(
    K: int, psi_bar: np.ndarray, degree: int = 3
) -> np.ndarray:
    """Linear B-spline evaluation matrix B ∈ ℝ^(n_psi, K).

    Matches ``SplineProfile``'s parameterization: K free coefficients +
    one boundary coefficient pinned to 0 (so j_φ(1) = 0).  The returned
    B satisfies   ``j_φ_linear(ψ̄) = B @ θ`` (no positivity clip).
    """
    psi = np.clip(np.asarray(psi_bar, dtype=float), 0.0, 1.0)
    knots = _make_clamped_knots(K + 1, degree)
    B = np.empty((psi.size, K), dtype=float)
    for k in range(K):
        c = np.zeros(K + 1, dtype=float)
        c[k] = 1.0
        spl = BSpline(knots, c, degree, extrapolate=False)
        B[:, k] = spl(psi)
    return B


def polynomial_basis_matrix(
    K: int, psi_bar: np.ndarray
) -> np.ndarray:
    """Linear PolynomialProfile evaluation matrix B ∈ ℝ^(n_psi, K).

    Matches ``PolynomialProfile``: j_φ(ψ̄) = (1 − ψ̄) Σ θ_k ψ̄^k.
    """
    psi = np.clip(np.asarray(psi_bar, dtype=float), 0.0, 1.0)
    B = np.empty((psi.size, K), dtype=float)
    for k in range(K):
        B[:, k] = (1.0 - psi) * (psi ** k)
    return B


@dataclass
class SVDProfileModes:
    """SVD of the Jacobian J = U Σ Vᵀ, with V-modes evaluated on a ψ̄ grid."""
    U: np.ndarray                      # (m, K) left singular vectors
    singular_values: np.ndarray        # (K,) descending
    V: np.ndarray                      # (K, K) right singular vectors (columns)
    psi_bar: np.ndarray                # (n_psi,)
    basis_matrix: np.ndarray           # (n_psi, K)
    profile_modes: np.ndarray          # (n_psi, K)  = B @ V (columns = modes)
    r: int                             # # identifiable modes


def svd_profile_modes(
    J: np.ndarray,
    psi_bar: np.ndarray,
    r: int,
    basis: str | Callable[[int, np.ndarray], np.ndarray] = "spline",
    degree: int = 3,
) -> SVDProfileModes:
    """SVD of J → right singular vectors as profile shapes j_φ(ψ̄).

    The first ``r`` columns of the returned ``profile_modes`` are the
    *identifiable* profile shapes; the remaining (K − r) columns are
    the *null-space* (invisible-to-sensors) shapes.  These are the
    canonical "what the sensors see vs. don't see" plot.

    Parameters
    ----------
    J : (m, K) ndarray
    psi_bar : (n_psi,) ndarray
        Normalised flux grid on [0, 1].
    r : int
        Effective rank (from ``eigenspectrum_analysis``).  Used only to
        partition modes for plotting; the SVD itself returns all K.
    basis : {"spline", "polynomial"} or callable
        Which profile basis was used to parameterize θ.  A custom
        callable ``basis(K, psi_bar) → (n_psi, K)`` is also accepted.
    degree : int
        B-spline degree (only used for ``basis="spline"``).
    """
    J = np.asarray(J, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J must be 2-D, got {J.shape}.")
    if not np.all(np.isfinite(J)):
        raise ValueError("J contains NaN or Inf.")

    m, K = J.shape
    if not 0 <= r <= K:
        raise ValueError(f"r must be in [0, K]={K}, got {r}.")

    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    V = Vt.T                                            # (K, K_eff)

    # SVD returns min(m, K) components; pad V to (K, K) for the basis matrix
    # convention even when m < K (so V is square in the parameter space).
    if V.shape[1] < K:
        V_full = np.zeros((K, K))
        V_full[:, : V.shape[1]] = V
        s_full = np.zeros(K)
        s_full[: s.size] = s
        V = V_full
        singular_values = s_full
    else:
        singular_values = s

    if callable(basis):
        B = np.asarray(basis(K, psi_bar), dtype=float)
    elif basis == "spline":
        B = spline_basis_matrix(K, psi_bar, degree=degree)
    elif basis == "polynomial":
        B = polynomial_basis_matrix(K, psi_bar)
    else:
        raise ValueError(
            f"basis must be 'spline', 'polynomial', or a callable; got {basis!r}."
        )

    if B.shape != (np.asarray(psi_bar).size, K):
        raise ValueError(
            f"basis matrix shape {B.shape} does not match "
            f"(n_psi={np.asarray(psi_bar).size}, K={K})."
        )

    profile_modes = B @ V                                # (n_psi, K)

    return SVDProfileModes(
        U=U,
        singular_values=singular_values,
        V=V,
        psi_bar=np.asarray(psi_bar, dtype=float),
        basis_matrix=B,
        profile_modes=profile_modes,
        r=int(r),
    )


# ────────────────────────────────────────────────────────────────────────────
# Sweeps
# ────────────────────────────────────────────────────────────────────────────

def rank_saturation_sweep(
    build_forward_model: Callable[[int], "ForwardModel"],
    theta_factory: Callable[[int], np.ndarray],
    sigma_factory: Callable[[int], np.ndarray],
    K_values: Sequence[int] = (6, 8, 10, 20),
    eps_rel: float = 1e-3,
    eps_jac: float = 1e-5,
    verbose: bool = False,
) -> dict:
    """Sweep effective rank of I(θ) as K (basis dimension) grows.

    For each K in ``K_values``:
      1. Build a fresh ``ForwardModel`` via ``build_forward_model(K)``.
      2. Evaluate J = ForwardModel.jacobian(θ_K, eps=eps_jac) where
         θ_K = ``theta_factory(K)`` (typically the prior mean at K).
      3. Compute I(θ_K) = Jᵀ diag(1/σ²) J using σ = ``sigma_factory(K)``.
      4. Record the full eigenspectrum and the effective rank.

    The headline thesis result is the *plateau value* — once the rank
    stops growing with K, that plateau equals the number of
    physically identifiable profile degrees of freedom.

    Returns
    -------
    dict with keys:
        K_values        list[int]
        ranks           dict[K] → int      (effective rank)
        eigenvalues     dict[K] → ndarray (K-vector, descending)
        condition_numbers dict[K] → float
        jacobians       dict[K] → ndarray (m, K)        ← kept for plotting
        thetas          dict[K] → ndarray (K,)
        sigmas          dict[K] → ndarray (m,)
        eps_rel         float
        notes           str
    """
    K_values = list(K_values)
    ranks: dict[int, int] = {}
    eigs:  dict[int, np.ndarray] = {}
    conds: dict[int, float] = {}
    jacs:  dict[int, np.ndarray] = {}
    thetas: dict[int, np.ndarray] = {}
    sigmas: dict[int, np.ndarray] = {}

    for K in K_values:
        fm     = build_forward_model(K)
        theta  = np.asarray(theta_factory(K), dtype=float).ravel()
        sigma  = np.asarray(sigma_factory(K), dtype=float).ravel()
        if theta.shape != (fm.n_params,):
            raise ValueError(
                f"theta_factory({K}) shape {theta.shape} ≠ ({fm.n_params},)."
            )
        if sigma.shape != (fm.n_obs,):
            raise ValueError(
                f"sigma_factory({K}) shape {sigma.shape} ≠ ({fm.n_obs},)."
            )
        J = np.asarray(fm.jacobian(theta, eps=eps_jac), dtype=float)
        if np.any(np.isnan(J)):
            raise RuntimeError(
                f"FD Jacobian returned NaN at K={K}; check solver convergence."
            )
        Sinv = 1.0 / (sigma * sigma)
        I = compute_fisher_information(J, Sinv)
        spec = eigenspectrum_analysis(I, eps_rel=eps_rel)
        ranks[K]  = int(spec.rank)
        eigs[K]   = spec.eigenvalues
        conds[K]  = float(spec.condition_number)
        jacs[K]   = J
        thetas[K] = theta
        sigmas[K] = sigma
        if verbose:
            print(f"  K={K:3d}  rank={spec.rank}  λ_max={spec.eigenvalues[0]:.3e}  "
                  f"cond={spec.condition_number:.3e}")

    return {
        "K_values":         K_values,
        "ranks":            ranks,
        "eigenvalues":      eigs,
        "condition_numbers": conds,
        "jacobians":        jacs,
        "thetas":           thetas,
        "sigmas":           sigmas,
        "eps_rel":          float(eps_rel),
        "notes":            (
            "rank(I(θ)) computed with relative threshold eps_rel·λ_max. "
            "Plateau as K grows is the parameterization-independent rank r — "
            "the number of profile DOFs that sparse external sensors resolve."
        ),
    }


def cross_basis_rank_check(
    fm_basis_a: "ForwardModel",
    theta_a:    np.ndarray,
    fm_basis_b: "ForwardModel",
    theta_b:    np.ndarray,
    sigma:      np.ndarray,
    eps_rel:    float = 1e-3,
    eps_jac:    float = 1e-5,
    label_a:    str = "basis_A",
    label_b:    str = "basis_B",
) -> dict:
    """Compare rank(I(θ)) across two parameterizations at the same K.

    Rothenberg invariance: rank(I) is a smooth-reparameterization
    invariant.  If the two bases parameterize the same profile family
    at the same K and the same nominal profile, their ranks must agree.
    Disagreement signals either a basis-truncation artifact (one basis
    can't represent profiles the other can) or a numerical-threshold
    knife-edge.

    Parameters
    ----------
    fm_basis_a, fm_basis_b : ForwardModel
        Forward models sharing the same grid, geometry, and sensors,
        but using different profile classes (e.g. SplineProfile vs
        PolynomialProfile).  Must have identical ``n_obs``.
    theta_a, theta_b : ndarray
        Parameter vectors for each basis at which to evaluate J.
        Recommended: build each so that the implied j_φ(ψ̄) shapes are
        as close as possible (e.g. prior means designed to be matched
        between bases).
    sigma : (m,) ndarray
        Shared noise standard deviations.
    """
    if fm_basis_a.n_obs != fm_basis_b.n_obs:
        raise ValueError(
            f"n_obs mismatch: {fm_basis_a.n_obs} vs {fm_basis_b.n_obs}.  "
            "Cross-basis check requires identical sensor layouts."
        )
    sigma = np.asarray(sigma, dtype=float).ravel()
    Sinv = 1.0 / (sigma * sigma)
    out: dict[str, Any] = {}
    for label, fm, theta in [(label_a, fm_basis_a, theta_a),
                             (label_b, fm_basis_b, theta_b)]:
        theta = np.asarray(theta, dtype=float).ravel()
        if theta.shape != (fm.n_params,):
            raise ValueError(
                f"theta for {label} shape {theta.shape} ≠ ({fm.n_params},)."
            )
        J = np.asarray(fm.jacobian(theta, eps=eps_jac), dtype=float)
        if np.any(np.isnan(J)):
            raise RuntimeError(f"FD Jacobian NaN for {label}.")
        I = compute_fisher_information(J, Sinv)
        spec = eigenspectrum_analysis(I, eps_rel=eps_rel)
        out[label] = {
            "K":             int(fm.n_params),
            "rank":          int(spec.rank),
            "eigenvalues":   spec.eigenvalues,
            "condition_number": float(spec.condition_number),
            "jacobian":      J,
            "theta":         theta,
        }
    out["ranks_agree"] = bool(out[label_a]["rank"] == out[label_b]["rank"])
    out["eps_rel"]     = float(eps_rel)
    out["notes"] = (
        "Two-basis Rothenberg check.  rank(I(θ)) is parameterization-"
        "invariant under smooth reparameterizations; disagreement at the "
        "same K usually means one basis truncates a profile mode the other "
        "represents."
    )
    return out


def noise_sweep(
    J: np.ndarray,
    sigma_base: np.ndarray,
    sigma_scales: Sequence[float],
    prior_precision: np.ndarray | None = None,
    eps_rel: float = 1e-3,
) -> dict:
    """Track eigenvalues / effective rank of I(θ) as noise rescales.

    The *relative* effective rank (count above eps_rel·λ_max) is
    invariant under uniform σ rescaling — eigenvalues all scale by
    the same factor.  The *informed* rank (count of eigvals of I that
    exceed the corresponding prior precision projection) IS sensitive
    to σ and is the physically meaningful "more signal → more
    resolvable modes" metric.  Both are reported.

    Parameters
    ----------
    J : (m, K) ndarray
        Jacobian at a fixed θ (reused across scales; doesn't depend on σ).
    sigma_base : (m,) ndarray
        Baseline noise standard deviations.
    sigma_scales : iterable of float
        Multipliers applied to ``sigma_base``: σ' = scale · sigma_base.
    prior_precision : (K, K) ndarray, optional
        C₀⁻¹.  Required for ``informed_rank``.  If None, only the
        relative effective rank is computed.

    Returns
    -------
    dict with keys:
        sigma_scales        list[float]
        eigenvalues         dict[scale] → (K,) descending
        effective_ranks     dict[scale] → int (relative-threshold rank)
        informed_ranks      dict[scale] → int (vs prior precision), or {} if no prior
        eps_rel             float
    """
    J = np.asarray(J, dtype=float)
    sigma_base = np.asarray(sigma_base, dtype=float).ravel()
    if sigma_base.shape != (J.shape[0],):
        raise ValueError(
            f"sigma_base shape {sigma_base.shape} ≠ (m={J.shape[0]},)."
        )

    eigs: dict[float, np.ndarray] = {}
    eff_ranks: dict[float, int] = {}
    inf_ranks: dict[float, int] = {}

    for scale in sigma_scales:
        s = float(scale)
        sigma = s * sigma_base
        Sinv = 1.0 / (sigma * sigma)
        I = compute_fisher_information(J, Sinv)
        spec = eigenspectrum_analysis(I, eps_rel=eps_rel)
        eigs[s] = spec.eigenvalues
        eff_ranks[s] = int(spec.rank)
        if prior_precision is not None:
            C0_inv = np.asarray(prior_precision, dtype=float)
            # Project the prior precision onto each Fisher eigvec direction;
            # an eigvec direction is "informed" if v.T I v  >  v.T C0_inv v.
            inf = 0
            for k in range(spec.eigenvalues.size):
                v = spec.eigenvectors[:, k]
                fisher_proj = spec.eigenvalues[k]
                prior_proj  = float(v @ C0_inv @ v)
                if fisher_proj > prior_proj:
                    inf += 1
            inf_ranks[s] = inf

    return {
        "sigma_scales":    [float(s) for s in sigma_scales],
        "eigenvalues":     eigs,
        "effective_ranks": eff_ranks,
        "informed_ranks":  inf_ranks,
        "eps_rel":         float(eps_rel),
        "notes": (
            "effective_rank uses a relative threshold and is invariant "
            "under uniform σ rescaling.  informed_rank counts eigvecs "
            "where v.T I(θ) v > v.T C0^-1 v and IS σ-sensitive."
        ),
    }


def sensor_ablation_sweep(
    J: np.ndarray,
    sigma: np.ndarray,
    sensor_subsets: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    eps_rel: float = 1e-3,
) -> dict:
    """Track rank(I(θ)) as the active sensor set is varied.

    For each subset of row indices into J (= sensors kept), compute
    I = J_sub.T diag(1/σ_sub²) J_sub and its effective rank.  Reveals
    which sensors carry the bulk of the identifiability budget.

    Parameters
    ----------
    J : (m, K) ndarray
        Full Jacobian.
    sigma : (m,) ndarray
        Noise standard deviations for the full sensor set.
    sensor_subsets : mapping {label: indices} OR sequence of index lists
        Each entry selects a subset of rows of J / σ.  If a sequence,
        labels are auto-generated as ``"subset_{i}"``.

    Returns
    -------
    dict with keys:
        labels              list[str]
        sensor_counts       dict[label] → int
        ranks               dict[label] → int
        eigenvalues         dict[label] → ndarray
        condition_numbers   dict[label] → float
        eps_rel             float
    """
    J = np.asarray(J, dtype=float)
    sigma = np.asarray(sigma, dtype=float).ravel()
    if sigma.shape != (J.shape[0],):
        raise ValueError(
            f"sigma shape {sigma.shape} ≠ (m={J.shape[0]},)."
        )
    if isinstance(sensor_subsets, Mapping):
        items = list(sensor_subsets.items())
    else:
        items = [(f"subset_{i}", list(s)) for i, s in enumerate(sensor_subsets)]

    labels: list[str] = []
    counts: dict[str, int] = {}
    ranks:  dict[str, int] = {}
    eigs:   dict[str, np.ndarray] = {}
    conds:  dict[str, float] = {}

    for label, idx in items:
        idx_arr = np.asarray(list(idx), dtype=int).ravel()
        if idx_arr.size == 0:
            raise ValueError(f"sensor subset {label!r} is empty.")
        if np.any(idx_arr < 0) or np.any(idx_arr >= J.shape[0]):
            raise ValueError(
                f"sensor subset {label!r} contains out-of-range indices."
            )
        J_sub = J[idx_arr, :]
        s_sub = sigma[idx_arr]
        Sinv = 1.0 / (s_sub * s_sub)
        I = compute_fisher_information(J_sub, Sinv)
        spec = eigenspectrum_analysis(I, eps_rel=eps_rel)
        labels.append(label)
        counts[label] = int(idx_arr.size)
        ranks[label]  = int(spec.rank)
        eigs[label]   = spec.eigenvalues
        conds[label]  = float(spec.condition_number)

    return {
        "labels":            labels,
        "sensor_counts":     counts,
        "ranks":             ranks,
        "eigenvalues":       eigs,
        "condition_numbers": conds,
        "eps_rel":           float(eps_rel),
    }


# ────────────────────────────────────────────────────────────────────────────
# Sobol indices (analytic from PCE; MC fallback from any surrogate)
# ────────────────────────────────────────────────────────────────────────────

def sobol_indices(surrogate, prior=None, n_samples: int = 10_000,
                  seed: int = 0) -> dict:
    """First-order (S1) and total (ST) Sobol indices per θ component.

    If ``surrogate.sobol_indices()`` is available (PCE), use the analytic
    form (no MC noise, exact for PCE truncation).  Otherwise, fall back
    to a Saltelli MC estimator through ``surrogate.predict``.

    Parameters
    ----------
    surrogate :
        A fitted forward surrogate with at least ``.n_params``,
        ``.n_obs``, and ``.predict(theta)``.  PCE additionally exposes
        ``.sobol_indices()``.
    prior : PriorSpec, required for MC fallback
        Used to sample θ.  For PCE the prior was burned in at fit time.
    n_samples : int
        Saltelli base sample size (each component then gets n_samples · (K + 2)
        forward calls).
    """
    if hasattr(surrogate, "sobol_indices") and callable(surrogate.sobol_indices):
        S1, ST = surrogate.sobol_indices()
        return {
            "S1": np.asarray(S1, dtype=float).ravel(),
            "ST": np.asarray(ST, dtype=float).ravel(),
            "method": "analytic_pce",
        }

    if prior is None:
        raise ValueError(
            "MC Sobol estimator requires a `prior` argument (used to sample θ)."
        )
    rng = np.random.default_rng(seed)
    K = int(surrogate.n_params)
    A = np.empty((n_samples, K))
    B = np.empty((n_samples, K))
    for i in range(n_samples):
        A[i] = prior.sample(rng)
        B[i] = prior.sample(rng)
    yA = np.asarray(surrogate.predict(A), dtype=float)         # (n, m)
    yB = np.asarray(surrogate.predict(B), dtype=float)
    # Aggregate sensors by total variance (mirrors PCESurrogate's weighting).
    var_per = yA.var(axis=0)
    if var_per.sum() <= 0:
        return {"S1": np.zeros(K), "ST": np.zeros(K), "method": "mc_saltelli"}
    w = var_per / var_per.sum()
    S1 = np.zeros(K); ST = np.zeros(K)
    for k in range(K):
        AB = A.copy(); AB[:, k] = B[:, k]
        yAB = np.asarray(surrogate.predict(AB), dtype=float)
        num_S1 = ((yB - yA) * yAB).mean(axis=0) / np.maximum(var_per, 1e-30)
        num_ST = 0.5 * ((yA - yAB) ** 2).mean(axis=0) / np.maximum(var_per, 1e-30)
        S1[k] = float((num_S1 * w).sum())
        ST[k] = float((num_ST * w).sum())
    return {"S1": S1, "ST": ST, "method": "mc_saltelli"}


# ────────────────────────────────────────────────────────────────────────────
# Plotting helpers — matplotlib imported lazily to keep gs_solver headless-safe
# ────────────────────────────────────────────────────────────────────────────

def _ensure_dir(p: str | Path) -> Path:
    path = Path(p)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_profile_modes(
    modes:        SVDProfileModes,
    save_path:    str | Path,
    n_null_show:  int = 2,
    title_suffix: str = "",
) -> Path:
    """Two-panel main thesis figure.

    Left  — eigenspectrum of I(θ) = J^T J (singular values squared) on a
            log scale, with a vertical dashed line at the effective rank
            r.  Stiff / sloppy halves labelled.
    Right — the first r right singular vectors of J plotted as profiles
            j_φ(ψ̄) (identifiable, colored) plus the next
            ``n_null_show`` null-space modes (dashed gray).
    """
    import matplotlib.pyplot as plt

    save_path = _ensure_dir(save_path)
    s = modes.singular_values
    K = s.size
    sv2 = s ** 2

    fig, (ax_e, ax_p) = plt.subplots(1, 2, figsize=(11, 4.2))

    # ── Left panel: eigenspectrum ──
    idx = np.arange(1, K + 1)
    ax_e.semilogy(idx, np.maximum(sv2, 1e-300), "o-", color="black",
                  markersize=5)
    ax_e.axvline(modes.r + 0.5, color="crimson", linestyle="--",
                 label=f"effective rank r = {modes.r}")
    if modes.r > 0:
        ax_e.axvspan(0.5, modes.r + 0.5, alpha=0.08, color="tab:blue",
                     label="stiff")
    if modes.r < K:
        ax_e.axvspan(modes.r + 0.5, K + 0.5, alpha=0.08, color="tab:gray",
                     label="sloppy")
    ax_e.set_xlabel("singular value index $k$")
    ax_e.set_ylabel(r"$\sigma_k^2(J)$  (eigenvalue of $J^\top J$)")
    ax_e.set_title("Fisher eigenspectrum" + (f" — {title_suffix}" if title_suffix else ""))
    ax_e.set_xlim(0.5, K + 0.5)
    ax_e.grid(True, which="both", alpha=0.3)
    ax_e.legend(loc="best", fontsize=9)

    # ── Right panel: profile modes ──
    psi = modes.psi_bar
    M = modes.profile_modes
    # Normalise each mode for visual comparability (max |·| = 1).
    M_norm = np.where(np.max(np.abs(M), axis=0, keepdims=True) > 0,
                      M / np.maximum(np.max(np.abs(M), axis=0, keepdims=True), 1e-300),
                      M)
    cmap = plt.get_cmap("viridis")
    for k in range(modes.r):
        ax_p.plot(psi, M_norm[:, k],
                  color=cmap(0.05 + 0.9 * (k / max(modes.r - 1, 1))),
                  lw=1.8, label=f"identifiable mode {k+1}")
    n_null = min(n_null_show, K - modes.r)
    for j in range(n_null):
        k = modes.r + j
        ax_p.plot(psi, M_norm[:, k],
                  color="gray", lw=1.2, linestyle="--",
                  label=f"null-space mode {j+1}" if j == 0 else None)
    ax_p.axhline(0, color="black", lw=0.5, alpha=0.4)
    ax_p.set_xlabel(r"$\bar\psi$")
    ax_p.set_ylabel(r"$j_\phi(\bar\psi)$ mode (normalised)")
    ax_p.set_title(f"Identifiable profile modes (r = {modes.r})")
    ax_p.set_xlim(0, 1)
    ax_p.grid(True, alpha=0.3)
    ax_p.legend(loc="best", fontsize=8, ncol=1)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_rank_vs_K(
    sweep_result: Mapping,
    save_path:    str | Path,
) -> Path:
    """Effective rank vs K plot — the rank-saturation diagnostic."""
    import matplotlib.pyplot as plt

    save_path = _ensure_dir(save_path)
    K_vals = sweep_result["K_values"]
    ranks  = [sweep_result["ranks"][K] for K in K_vals]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(K_vals, K_vals, "k--", lw=0.8, label="rank = K (max possible)")
    ax.plot(K_vals, ranks, "o-", color="crimson", lw=1.8, ms=7,
            label="rank(I(θ))")
    ax.set_xlabel("K (spline knots = θ-dim)")
    ax.set_ylabel("effective rank")
    ax.set_title("Rank saturation: physically identifiable DOFs")
    ax.set_xticks(K_vals)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_sobol(
    sobol_result: Mapping, save_path: str | Path, param_labels: Sequence[str] | None = None,
) -> Path:
    """Side-by-side bar chart of S1 and ST per θ component."""
    import matplotlib.pyplot as plt

    save_path = _ensure_dir(save_path)
    S1 = np.asarray(sobol_result["S1"], dtype=float)
    ST = np.asarray(sobol_result["ST"], dtype=float)
    K = S1.size
    if param_labels is None:
        param_labels = [f"$c_{{{k}}}$" for k in range(K)]
    x = np.arange(K)
    w = 0.4
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - w/2, S1, width=w, label="$S_1$ (first-order)", color="tab:blue")
    ax.bar(x + w/2, ST, width=w, label="$S_T$ (total)",        color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(param_labels)
    ax.set_ylabel("Sobol index")
    ax.set_title(f"Sobol sensitivity ({sobol_result.get('method', '')})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_noise_sweep(
    sweep_result: Mapping, save_path: str | Path,
) -> Path:
    """Eigenvalue trajectories vs σ-scale + informed rank (if available)."""
    import matplotlib.pyplot as plt

    save_path = _ensure_dir(save_path)
    scales = np.asarray(sweep_result["sigma_scales"], dtype=float)
    eigs_by_scale = sweep_result["eigenvalues"]
    K = next(iter(eigs_by_scale.values())).size

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: eigenvalue trajectories
    ax = axes[0]
    eigs_mat = np.array([eigs_by_scale[s] for s in scales])     # (n_scales, K)
    cmap = plt.get_cmap("viridis")
    for k in range(K):
        ax.loglog(scales, np.maximum(eigs_mat[:, k], 1e-300),
                  "o-", color=cmap(0.05 + 0.9 * k / max(K - 1, 1)), lw=1.2,
                  label=f"$\\lambda_{{{k+1}}}$")
    ax.set_xlabel(r"noise scale  $\sigma / \sigma_{med}$")
    ax.set_ylabel(r"eigenvalues of $I(\theta)$")
    ax.set_title("Fisher eigenvalues vs noise level")
    ax.grid(True, which="both", alpha=0.3)
    if K <= 10:
        ax.legend(loc="best", fontsize=7, ncol=2)

    # Right: rank curves (relative + informed)
    ax = axes[1]
    eff = np.array([sweep_result["effective_ranks"][s] for s in scales])
    ax.plot(scales, eff, "o-", color="tab:blue", lw=1.8, label="effective rank (rel.)")
    inf = sweep_result.get("informed_ranks") or {}
    if inf:
        inf_arr = np.array([inf[s] for s in scales])
        ax.plot(scales, inf_arr, "s-", color="tab:red", lw=1.8,
                label=r"informed rank ($v^\top I v > v^\top C_0^{-1} v$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"noise scale  $\sigma / \sigma_{med}$")
    ax.set_ylabel("rank")
    ax.set_title("Identifiable DOFs vs noise")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_sensor_ablation(
    ablation: Mapping, save_path: str | Path,
) -> Path:
    """Rank vs sensor count bar chart with labels."""
    import matplotlib.pyplot as plt

    save_path = _ensure_dir(save_path)
    labels = list(ablation["labels"])
    counts = [ablation["sensor_counts"][l] for l in labels]
    ranks  = [ablation["ranks"][l] for l in labels]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(labels))
    ax.bar(x, ranks, color="tab:purple")
    for i, (c, r) in enumerate(zip(counts, ranks)):
        ax.text(i, r + 0.05, f"m={c}\nr={r}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("effective rank")
    ax.set_title("Sensor ablation — identifiable DOFs vs sensor subset")
    ax.set_ylim(0, max(ranks) + 1.5)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


__all__ = [
    "compute_fisher_information",
    "eigenspectrum_analysis", "EigenSpectrum",
    "spline_basis_matrix", "polynomial_basis_matrix",
    "svd_profile_modes", "SVDProfileModes",
    "rank_saturation_sweep", "cross_basis_rank_check",
    "noise_sweep", "sensor_ablation_sweep",
    "sobol_indices",
    "plot_profile_modes", "plot_rank_vs_K", "plot_sobol",
    "plot_noise_sweep", "plot_sensor_ablation",
]
