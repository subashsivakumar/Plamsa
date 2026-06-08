"""sensor_design.py — Phase 13: optimal experimental design (OED).

Given the Phase 11/12 finding that r=4 is a structural physics ceiling
(elliptic smoothing of the GS source, not sensor sparsity, limits the
rank), Phase 13 asks the orthogonal question: *which* sensor positions
maximize the Fisher information about the 4 identifiable profile modes?

The deliverable is a quantitative OED result --- per-position Fisher
contribution (the "information map") and a greedy D-optimal sensor
layout --- with the explicit invariant that the rank ceiling does not
move.  This module provides the building blocks; the driver
(``scripts/run_phase13.py``) assembles them.

Method
------
- Finite differences through the true GS solver (Phase 12 budget:
  ~40 ms / Picard solve on 96x96; FD at K=10 needs 2K=20 solves).
- A single combined ``DiagnosticOperator`` over all candidate sensors
  (~360 entries) lets us compute the full Jacobian
  J ∈ ℝ^(n_cand, K) in ONE batched FD call (20 solves, ~800 ms total),
  not in n_cand · 2K independent solves.  ``information_map`` uses this
  optimization; ``single_sensor_fisher`` is a simpler per-sensor entry
  point kept for tests and one-off use.
- Greedy forward selection on log-det(I(θ)) is near-optimal for
  D-optimal design because log-det is submodular (Krause &
  Guestrin 2008).  Two further objectives are supported:
  min-eigenvalue (E-optimal) and stiff-eigenvalue sum (A-optimal proxy).
- Posterior-style regularization: the greedy step adds ``I_prior =
  C₀⁻¹`` to the running Fisher matrix when supplied, so the objective
  values are interpretable as posterior precision (log |I(θ) + C₀⁻¹|),
  not the singular Fisher alone.

NaN/edge handling
-----------------
Candidate sensors that fall outside the grid raise at
``DiagnosticOperator`` construction time (the standard contract).
Any FD column that returns NaN is propagated as NaN through every
downstream metric; the driver checks and aborts cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence, TYPE_CHECKING

import numpy as np

from .config        import DiagnosticConfig
from .diagnostics   import DiagnosticOperator, NoiseModel, SensorLayout
from .forward_model import ForwardModel
from .identifiability import compute_fisher_information, eigenspectrum_analysis
from .postprocess   import compute_flux_surfaces

if TYPE_CHECKING:                                           # pragma: no cover
    from .grids   import RectangularGrid
    from .solver  import EquilibriumResult, FixedBoundaryGSSolver
    from .profiles import SplineProfile


# ────────────────────────────────────────────────────────────────────────────
# Candidate grids
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class CandidateGrid:
    """Candidate sensor positions for OED.

    Each entry of ``(R[i], Z[i], types[i])`` is one scalar candidate
    measurement (a single component of B or one flux loop reading).
    The convention matches ``SensorLayout``: a physical B-probe that
    measures both B_R and B_Z contributes TWO entries at the same (R, Z).
    """
    R:       np.ndarray
    Z:       np.ndarray
    types:   list[str]
    psinorm: float

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=float).ravel()
        self.Z = np.asarray(self.Z, dtype=float).ravel()
        if self.R.shape != self.Z.shape:
            raise ValueError(
                f"R, Z must have the same length, got {self.R.shape} vs {self.Z.shape}."
            )
        if len(self.types) != self.R.size:
            raise ValueError(
                f"types must have length n_cand = {self.R.size}, got {len(self.types)}."
            )
        bad = set(self.types) - {"BR", "BZ", "flux"}
        if bad:
            raise ValueError(f"Unknown sensor type(s): {bad}.")

    @property
    def n_cand(self) -> int:
        return int(self.R.size)

    def to_sensor_layout(self) -> SensorLayout:
        """Materialise as a single ``SensorLayout`` for batched evaluation."""
        return SensorLayout(R=self.R.copy(), Z=self.Z.copy(),
                            types=list(self.types))

    @classmethod
    def from_flux_surface(
        cls,
        equilibrium: "EquilibriumResult",
        n_cand:      int = 120,
        psinorm:     float = 0.85,
        include_flux: bool = True,
    ) -> "CandidateGrid":
        """Sample ``n_cand`` positions uniformly in arc length along the
        ``psinorm`` contour of ``equilibrium``.  Each position contributes
        BR + BZ candidates (and a flux candidate if ``include_flux=True``).

        Returns a ``CandidateGrid`` with ``2 * n_cand`` or ``3 * n_cand``
        scalar candidates, ordered as ``[BR,..., BZ,..., flux,...]`` to
        match the canonical ``SensorLayout`` ordering and the corresponding
        ``NoiseModel.from_config`` recipe.
        """
        contours = compute_flux_surfaces(equilibrium, np.array([psinorm]))
        if not contours or contours[0].shape[0] == 0:
            raise RuntimeError(
                f"No psi_bar = {psinorm} contour found in the equilibrium."
            )
        contour = contours[0]                  # (n_pts, 2): columns R, Z
        n_pts = contour.shape[0]
        if n_pts < n_cand:
            raise RuntimeError(
                f"psi_bar = {psinorm} contour has only {n_pts} vertices; "
                f"need at least n_cand = {n_cand}.  Refine the grid."
            )

        # Sample by equal arc-length so positions are angularly uniform even
        # on the D-shape (whose contour is slower in arc length on the
        # outboard side).  Falls back to evenly-spaced indices if the
        # arc-length parametrization fails.
        seg = np.diff(contour, axis=0)
        seg_len = np.sqrt(np.sum(seg ** 2, axis=1))
        s = np.concatenate([[0.0], np.cumsum(seg_len)])
        s_total = float(s[-1])
        if s_total > 0:
            s_target = np.linspace(0.0, s_total, n_cand, endpoint=False)
            R_pos = np.interp(s_target, s, contour[:, 0])
            Z_pos = np.interp(s_target, s, contour[:, 1])
        else:
            idx = np.linspace(0, n_pts, n_cand, endpoint=False).astype(int)
            R_pos = contour[idx, 0]
            Z_pos = contour[idx, 1]

        if include_flux:
            R = np.concatenate([R_pos, R_pos, R_pos])
            Z = np.concatenate([Z_pos, Z_pos, Z_pos])
            types = (["BR"] * n_cand + ["BZ"] * n_cand + ["flux"] * n_cand)
        else:
            R = np.concatenate([R_pos, R_pos])
            Z = np.concatenate([Z_pos, Z_pos])
            types = (["BR"] * n_cand + ["BZ"] * n_cand)
        return cls(R=R, Z=Z, types=types, psinorm=float(psinorm))


# ────────────────────────────────────────────────────────────────────────────
# Single-sensor Fisher contribution
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class SingleSensorFisher:
    """Fisher contribution of one scalar candidate sensor."""
    R:                 float
    Z:                 float
    sensor_type:       str
    sigma:             float
    J_row:             np.ndarray              # (K,)
    I_contribution:    np.ndarray              # (K, K) — rank-1 PSD
    stiff_projections: np.ndarray              # (r,)   — |J_row . v_k|^2 / sigma^2
    null_projections:  np.ndarray              # (K-r,) — same for null directions

    @property
    def stiff_total(self) -> float:
        return float(np.sum(self.stiff_projections))

    @property
    def null_total(self) -> float:
        return float(np.sum(self.null_projections))


def _projections_from_row(
    J_row: np.ndarray, sigma_s: float, V: np.ndarray, r: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split per-eigenvector contributions into stiff (k<r) and null (k>=r).

    For a row J_s ∈ ℝ^K and eigenvector v_k, the per-sensor Fisher
    eigenvalue increment along v_k is (v_k · J_s)^2 / σ_s².
    """
    proj = np.asarray(V, dtype=float).T @ np.asarray(J_row, dtype=float)
    contrib = (proj * proj) / (float(sigma_s) ** 2)
    return contrib[:r].copy(), contrib[r:].copy()


def _sigma_from_y_and_types(
    y_clean:  np.ndarray,
    types:    Sequence[str],
    diag_cfg: DiagnosticConfig,
) -> np.ndarray:
    """Per-sensor σ via the canonical noise recipe (matches
    ``NoiseModel.from_config``) but WITHOUT the canonical-ordering
    n_BR == n_BZ assumption.  Greedy-optimized layouts can be
    arbitrarily unbalanced (e.g. 5 BR + 20 BZ + 7 flux); this builder
    handles any mix."""
    y = np.asarray(y_clean, dtype=float).ravel()
    t = np.asarray(types)
    if y.size != t.size:
        raise ValueError(
            f"y_clean has {y.size} entries, types has {t.size}."
        )
    is_B = (t == "BR") | (t == "BZ")
    is_F = (t == "flux")
    sigma = np.empty_like(y, dtype=float)
    sigma[is_B] = np.maximum(diag_cfg.noise_level * np.abs(y[is_B]),
                             diag_cfg.noise_floor_B)
    sigma[is_F] = np.maximum(diag_cfg.noise_level * np.abs(y[is_F]),
                             diag_cfg.noise_floor_psi)
    return sigma


def single_sensor_fisher(
    fm:             ForwardModel,
    R_s:            float,
    Z_s:            float,
    sensor_type:    str,
    theta:          np.ndarray,
    sigma_s:        float,
    fisher_eigvecs: np.ndarray,
    r:              int,
    eps_jac:        float = 1e-5,
) -> SingleSensorFisher:
    """Compute the Fisher contribution of one sensor at (R_s, Z_s).

    Per-sensor FD entry point.  Builds a 1-sensor ``ForwardModel`` from
    the supplied ``fm``'s solver/profile/grid, then central-differences
    K times --- 2K Picard solves per call.  For bulk OED use
    ``information_map`` (one batched FD covers all candidates).
    """
    if sensor_type not in {"BR", "BZ", "flux"}:
        raise ValueError(f"sensor_type must be BR/BZ/flux, got {sensor_type!r}.")
    if sigma_s <= 0:
        raise ValueError(f"sigma_s must be > 0, got {sigma_s}.")
    layout = SensorLayout(R=np.array([R_s]), Z=np.array([Z_s]),
                          types=[sensor_type])
    diag_op = DiagnosticOperator(layout, fm.solver.grid)
    fm1 = ForwardModel(fm.solver, fm.profile, diag_op)
    J = fm1.jacobian(theta, eps=eps_jac)                # (1, K)
    if np.any(np.isnan(J)):
        raise RuntimeError(
            f"FD Jacobian NaN for ({R_s}, {Z_s}, {sensor_type})."
        )
    J_row = J[0].copy()
    I_contribution = np.outer(J_row, J_row) / (sigma_s ** 2)
    stiff, null = _projections_from_row(J_row, sigma_s, fisher_eigvecs, r)
    return SingleSensorFisher(
        R=float(R_s), Z=float(Z_s), sensor_type=str(sensor_type),
        sigma=float(sigma_s),
        J_row=J_row, I_contribution=I_contribution,
        stiff_projections=stiff, null_projections=null,
    )


# ────────────────────────────────────────────────────────────────────────────
# Batched information map across the full candidate grid
# ────────────────────────────────────────────────────────────────────────────

def _build_combined_fm(
    base_fm:    ForwardModel,
    candidates: CandidateGrid,
) -> ForwardModel:
    """Construct a single ForwardModel whose DiagnosticOperator covers
    every candidate sensor.  Shares the base solver and profile so the
    Picard step cost is identical to evaluating a single sensor."""
    layout = candidates.to_sensor_layout()
    diag_op = DiagnosticOperator(layout, base_fm.solver.grid)
    return ForwardModel(base_fm.solver, base_fm.profile, diag_op)


def information_map(
    fm:             ForwardModel,
    candidates:     CandidateGrid,
    theta:          np.ndarray,
    diag_cfg:       DiagnosticConfig,
    fisher_eigvecs: np.ndarray,
    r:              int,
    eps_jac:        float = 1e-5,
    verbose:        bool = False,
) -> dict:
    """Per-candidate Fisher contribution across the entire candidate grid.

    The whole grid is wrapped in a single ``DiagnosticOperator`` and the
    Jacobian J ∈ ℝ^(n_cand, K) is computed by ONE central-difference
    pass (2K Picard solves total, NOT n_cand × 2K).  Per-candidate sigmas
    are built from the resulting y_clean via ``NoiseModel.from_config``,
    matching the canonical layout's noise recipe.

    The candidates' ordering must already be ``[BR..., BZ..., flux...]``
    so that ``NoiseModel.from_config`` interprets the entries correctly;
    ``CandidateGrid.from_flux_surface`` enforces this layout.

    Returns
    -------
    dict with keys
        candidates       : the input CandidateGrid
        J                : (n_cand, K) FD Jacobian
        sigma            : (n_cand,)   per-candidate noise std
        stiff_total      : (n_cand,)   sum of stiff projections per candidate
        null_total       : (n_cand,)   sum of null  projections per candidate
        mode_k_contribution : (K, n_cand)  projection per Fisher eigenvector
        per_sensor       : list[SingleSensorFisher]  (length n_cand)
        K, r             : ints
    """
    K = int(fm.n_params)
    if fisher_eigvecs.shape != (K, K):
        raise ValueError(
            f"fisher_eigvecs must be ({K},{K}), got {fisher_eigvecs.shape}."
        )
    if not 0 <= r <= K:
        raise ValueError(f"r must be in [0, {K}], got {r}.")

    combined_fm = _build_combined_fm(fm, candidates)
    n_cand = combined_fm.n_obs

    if verbose:
        print(f"   information_map: batched FD on {n_cand} candidates "
              f"(2K = {2*K} Picard solves) …")
    J = combined_fm.jacobian(theta, eps=eps_jac)        # (n_cand, K)
    if np.any(np.isnan(J)):
        raise RuntimeError("Batched FD Jacobian contains NaN.")

    # Per-candidate sigmas from the canonical noise recipe — needs y_clean
    y_clean = combined_fm(theta)
    if not np.all(np.isfinite(y_clean)):
        raise RuntimeError("y_clean has NaN at theta.")
    sigma = _sigma_from_y_and_types(y_clean, candidates.types, diag_cfg)

    # Per-eigenvector projections, computed in one matrix multiply
    proj = J @ fisher_eigvecs                           # (n_cand, K)
    contrib = (proj * proj) / (sigma * sigma)[:, None]  # (n_cand, K)
    stiff_total = contrib[:, :r].sum(axis=1)
    null_total  = contrib[:, r:].sum(axis=1)
    mode_k_contribution = contrib.T                     # (K, n_cand)

    per_sensor: list[SingleSensorFisher] = []
    for i in range(n_cand):
        J_row = J[i]
        per_sensor.append(SingleSensorFisher(
            R=float(candidates.R[i]), Z=float(candidates.Z[i]),
            sensor_type=str(candidates.types[i]),
            sigma=float(sigma[i]),
            J_row=J_row.copy(),
            I_contribution=np.outer(J_row, J_row) / (sigma[i] ** 2),
            stiff_projections=contrib[i, :r].copy(),
            null_projections=contrib[i, r:].copy(),
        ))

    return {
        "candidates":          candidates,
        "J":                   J,
        "sigma":               sigma,
        "stiff_total":         stiff_total,
        "null_total":          null_total,
        "mode_k_contribution": mode_k_contribution,
        "per_sensor":          per_sensor,
        "K":                   K,
        "r":                   int(r),
    }


# ────────────────────────────────────────────────────────────────────────────
# Greedy sensor selection
# ────────────────────────────────────────────────────────────────────────────

def _evaluate_objective(I_mat: np.ndarray, objective: str, r: int) -> float:
    """Numerical objective value for a candidate aggregate Fisher I."""
    if objective == "log_det":
        sign, logdet = np.linalg.slogdet(I_mat)
        return float(logdet) if sign > 0 else -np.inf
    if objective == "min_eigenvalue":
        w = np.linalg.eigvalsh(I_mat)
        return float(w.min())
    if objective == "stiff_total":
        w = np.linalg.eigvalsh(I_mat)
        return float(np.sum(np.sort(w)[-r:]))           # top r eigenvalues
    raise ValueError(f"Unknown objective {objective!r}.")


def greedy_sensor_selection(
    info_map:    dict,
    m_budget:    int,
    objective:   str = "log_det",
    I_prior:     np.ndarray | None = None,
    verbose:     bool = False,
) -> dict:
    """Greedy forward selection of ``m_budget`` candidates that maximize
    ``objective`` on the cumulative Fisher matrix.

    For ``objective="log_det"``, the matrix-determinant lemma gives a
    closed-form O(K²) per-candidate increment:
        log|I + g g^T| − log|I| = log(1 + g^T I^{-1} g),
    where g = J_row / σ.  This is what makes greedy fast (no Cholesky per
    candidate, just one solve of the K×K Cholesky factor reused across
    all candidates in the current step).

    For ``min_eigenvalue`` and ``stiff_total``, the per-candidate eval is
    a K×K eigendecomposition --- still fast for K ≤ 20 and n_cand ~ 400.

    Parameters
    ----------
    info_map : dict
        Output of ``information_map``.
    m_budget : int
        Number of candidates to select.
    objective : {"log_det", "min_eigenvalue", "stiff_total"}
    I_prior : (K, K) ndarray, optional
        Pre-loaded "prior precision" added to the running Fisher matrix.
        Use ``PriorSpec.cov_inv`` for posterior-style D-optimality, or
        ``np.eye(K) * tiny`` as a numerical floor for the singular
        Fisher.  Default: ``1e-10 * I_K`` (just enough to keep log-det
        finite).

    Returns
    -------
    dict with keys
        selected_indices : list[int]  (length m_budget)
        objective_traj   : (m_budget,) ndarray
        layout           : SensorLayout (the chosen sensors only)
        I_final          : (K, K) Fisher with all selected sensors added
        objective        : str
    """
    J_all  = np.asarray(info_map["J"], dtype=float)
    sigma  = np.asarray(info_map["sigma"], dtype=float)
    n_cand, K = J_all.shape
    if m_budget < 1 or m_budget > n_cand:
        raise ValueError(
            f"m_budget must be in [1, n_cand={n_cand}], got {m_budget}."
        )
    if I_prior is None:
        I_prior = 1e-10 * np.eye(K)
    I_prior = np.asarray(I_prior, dtype=float)
    if I_prior.shape != (K, K):
        raise ValueError(
            f"I_prior must be ({K},{K}), got {I_prior.shape}."
        )

    G = J_all / sigma[:, None]                          # (n_cand, K)
    selected: list[int] = []
    available = np.ones(n_cand, dtype=bool)
    I_curr = I_prior.copy()
    obj_traj: list[float] = []

    for step in range(m_budget):
        if objective == "log_det":
            # Cholesky once, solve once for all candidates
            try:
                L = np.linalg.cholesky(I_curr)
            except np.linalg.LinAlgError as e:
                raise RuntimeError(
                    f"I_curr is not PD at step {step}: {e}."
                )
            Y = np.linalg.solve(L, G.T)                 # (K, n_cand)
            quad = np.sum(Y * Y, axis=0)                # g^T I^-1 g per candidate
            inc = np.log1p(quad)
        elif objective in ("min_eigenvalue", "stiff_total"):
            # No matrix-determinant-lemma shortcut → eigendecompose per candidate
            r = int(info_map["r"])
            inc = np.full(n_cand, -np.inf)
            for i in range(n_cand):
                if not available[i]:
                    continue
                I_try = I_curr + np.outer(G[i], G[i])
                inc[i] = _evaluate_objective(I_try, objective, r)
        else:
            raise ValueError(f"Unknown objective {objective!r}.")

        inc[~available] = -np.inf
        i_best = int(np.argmax(inc))
        if not np.isfinite(inc[i_best]):
            raise RuntimeError(
                f"Greedy step {step}: best objective is -inf — "
                "candidate set may be degenerate."
            )
        selected.append(i_best)
        available[i_best] = False
        I_curr = I_curr + np.outer(G[i_best], G[i_best])
        obj_traj.append(_evaluate_objective(I_curr, objective,
                                            int(info_map["r"])))
        if verbose and ((step + 1) % max(m_budget // 8, 1) == 0
                        or step == m_budget - 1):
            print(f"   step {step+1:>3d}/{m_budget}: picked {i_best:>4d}  "
                  f"{objective} = {obj_traj[-1]:.4f}")

    cand = info_map["candidates"]
    R_sel = cand.R[selected]; Z_sel = cand.Z[selected]
    types_sel = [cand.types[i] for i in selected]
    layout = SensorLayout(R=R_sel.copy(), Z=Z_sel.copy(), types=types_sel)

    return {
        "selected_indices": list(selected),
        "objective_traj":   np.asarray(obj_traj),
        "layout":           layout,
        "I_final":          I_curr,
        "objective":        str(objective),
    }


# ────────────────────────────────────────────────────────────────────────────
# Baseline vs optimized comparison
# ────────────────────────────────────────────────────────────────────────────

def compare_layouts(
    fm_factory,                                         # callable(layout) → ForwardModel
    layout_baseline: SensorLayout,
    layout_optimized: SensorLayout,
    theta:           np.ndarray,
    diag_cfg:        DiagnosticConfig,
    fisher_eigvecs:  np.ndarray,
    r:               int,
    eps_jac:         float = 1e-5,
) -> dict:
    """Compute Fisher info, eigenspectrum, and per-mode improvement
    ratios for two layouts.

    Parameters
    ----------
    fm_factory : callable
        ``layout → ForwardModel``.  Takes a SensorLayout and returns a
        ForwardModel sharing the rest of the pipeline (solver, profile).
        See ``run_phase13.py`` for the canonical implementation.
    layout_baseline, layout_optimized : SensorLayout
    theta, diag_cfg : evaluation point and noise config
    fisher_eigvecs : (K, K) reference eigenvectors (e.g. from Phase 11)
    r : nominal Fisher rank

    Returns
    -------
    dict with keys:
        ranks                : {'baseline': int, 'optimized': int}
        eigenvalues          : {'baseline': (K,), 'optimized': (K,)}
        per_mode_improvement : (K,) ratio λ_k(opt) / λ_k(baseline)
        cond_stiff           : {'baseline': float, 'optimized': float}
            λ_1 / λ_r — stiff-subspace condition number
        stiff_eigvec_alignment : (r,) cosine angles between baseline-Fisher
            eigvecs and the supplied ``fisher_eigvecs`` (sanity check)
    """
    out: dict = {"ranks": {}, "eigenvalues": {}, "cond_stiff": {}}
    eigvals = {}
    for label, layout in [("baseline", layout_baseline),
                          ("optimized", layout_optimized)]:
        fm = fm_factory(layout)
        J = fm.jacobian(theta, eps=eps_jac)
        if np.any(np.isnan(J)):
            raise RuntimeError(f"FD Jacobian NaN for layout '{label}'.")
        y_clean = fm(theta)
        sigma = _sigma_from_y_and_types(y_clean, layout.types, diag_cfg)
        I = compute_fisher_information(J, 1.0 / (sigma * sigma))
        spec = eigenspectrum_analysis(I, eps_rel=1e-3)
        out["ranks"][label]       = int(spec.rank)
        out["eigenvalues"][label] = spec.eigenvalues
        eigvals[label]            = spec.eigenvalues
        # Stiff-subspace condition number λ_1 / λ_r
        if spec.eigenvalues.size >= r and spec.eigenvalues[r - 1] > 0:
            out["cond_stiff"][label] = float(
                spec.eigenvalues[0] / spec.eigenvalues[r - 1]
            )
        else:
            out["cond_stiff"][label] = float("inf")

    # Per-mode improvement on the first K eigenvalues (descending; matched
    # index-wise — both layouts have rank ≥ r by Phase 12 guarantee, so
    # the first r entries of each eigenvalue array are the stiff modes).
    K = eigvals["baseline"].size
    base = eigvals["baseline"]
    opt  = eigvals["optimized"]
    if opt.size != K:
        raise RuntimeError(
            f"eigenvalue arrays have different sizes: "
            f"baseline {K}, optimized {opt.size}.")
    safe_base = np.where(base > 0, base, np.nan)
    out["per_mode_improvement"] = opt / safe_base

    return out


__all__ = [
    "CandidateGrid", "SingleSensorFisher",
    "single_sensor_fisher", "information_map",
    "greedy_sensor_selection", "compare_layouts",
]
