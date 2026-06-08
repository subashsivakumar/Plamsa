"""Phase 14 --- Calibration: SBC + OED Laplace cross-check.

Two concrete validations that close the loops on Phases 10, 12, and 13.

  PART A --- Simulation-based calibration (Talts et al. 2018).
            Validates that NUTS through the PCE log-posterior produces
            calibrated posteriors under the (PCE) forward model.  For
            each of N simulations: draw θ* ~ prior, generate y_obs =
            G_pce(θ*) + ε, sample the posterior via NUTS, compute the
            per-parameter rank of θ*_k among L thinned posterior
            samples.  Aggregate into rank histograms; chi-squared
            uniformity tests per parameter; histogram shape inspection
            (U-shape = posterior too narrow; ∩-shape = too wide;
            asymmetric = bias).  Does NOT test PCE vs true GS solver
            --- that surrogate-fidelity claim was made in Phase 9.

  PART B --- OED Laplace cross-check.
            Validates the Cramér-Rao prediction made in Phase 13:
            Fisher gain → proportional posterior narrowing in stiff
            directions.  Re-runs MAP + Gauss-Newton Laplace at K=10
            through the TRUE GS solver (no surrogate) on (i) the
            canonical 32-uniform baseline and (ii) the greedy log-det
            optimized layout from Phase 13.  Projects both posterior
            covariances onto the baseline Fisher eigenvectors and
            reports the empirical narrowing ratio
            σ_post,k(base) / σ_post,k(opt) versus the CR prediction
            √(λ_k(opt) / λ_k(base)).

Cost: ~30-40 minutes total (SBC dominates).  PART B is ~1 minute.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.optimize as sopt
import scipy.stats as sstats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Bayesian Inversion"))
sys.path.insert(0, str(ROOT / "Forward Surrogate"))
sys.path.insert(0, str(ROOT / "Grad-Shafranov Solver"))

# Configure JAX before any array is created (x64).
from bayesian_inversion import _config  # noqa: F401

import jax
import jax.numpy as jnp
import blackjax

from gs_solver.geometry      import DShapeBoundary
from gs_solver.grids         import RectangularGrid
from gs_solver.config        import DiagnosticConfig, SolverConfig
from gs_solver.profiles      import SplineProfile
from gs_solver.solver        import FixedBoundaryGSSolver
from gs_solver.diagnostics   import SensorLayout, DiagnosticOperator, NoiseModel
from gs_solver.dataset       import PriorSpec
from gs_solver.forward_model import ForwardModel
from gs_solver.identifiability import (
    compute_fisher_information, eigenspectrum_analysis,
)
from gs_solver.sensor_design import _sigma_from_y_and_types

from forward_surrogate.pce import PCESurrogate

from bayesian_inversion.log_posterior import make_log_posterior, pce_to_jax


# ── PART A helpers — SBC ─────────────────────────────────────────────────

def _run_single_nuts(
    log_posterior,
    theta_init: np.ndarray,
    cov_init:   np.ndarray,
    n_warmup:   int,
    n_samples:  int,
    key,
) -> np.ndarray:
    """Run one NUTS chain via BlackJAX window-adaptation; return (n_samples, K)
    post-warmup samples.  Single chain, no chain-mixing diagnostics.
    """
    theta_j = jnp.asarray(theta_init, dtype=jnp.float64)
    key_warmup, key_sample = jax.random.split(key)
    warmup = blackjax.window_adaptation(blackjax.nuts, log_posterior)
    (init_state, parameters), _ = warmup.run(
        key_warmup, theta_j, num_steps=int(n_warmup)
    )
    kernel = blackjax.nuts(log_posterior, **parameters).step

    @jax.jit
    def one_step(state, key):
        new_state, _ = kernel(key, state)
        return new_state, new_state.position

    sample_keys = jax.random.split(key_sample, int(n_samples))
    _, positions = jax.lax.scan(one_step, init_state, sample_keys)
    return np.asarray(positions)                                # (n_samples, K)


def compute_sbc_ranks(
    samples: np.ndarray, theta_star: np.ndarray, L_thin: int,
) -> np.ndarray:
    """Per-parameter rank of θ* among L_thin thinned posterior samples.

    Thinning: take every ``stride = n_samples // L_thin`` from the chain,
    truncated to exactly L_thin samples.  Then for each parameter k,
    rank_k = #{l : samples[l, k] < theta_star[k]}, an integer in [0, L_thin].
    Under correct sampling, rank_k is uniform on {0, 1, ..., L_thin}
    (i.e. L_thin+1 possible values).
    """
    samples = np.asarray(samples, dtype=float)
    theta_star = np.asarray(theta_star, dtype=float).ravel()
    n_samples, K = samples.shape
    if L_thin > n_samples:
        raise ValueError(f"L_thin={L_thin} > n_samples={n_samples}.")
    stride = n_samples // L_thin
    thinned = samples[::stride][:L_thin]                        # (L_thin, K)
    ranks = (thinned < theta_star[None, :]).sum(axis=0)         # (K,)
    return ranks


def sbc_chi2_uniformity(
    ranks_per_sim: np.ndarray, L_thin: int, n_bins: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chi-squared uniformity test per parameter.

    ranks_per_sim has shape (N, K).  For each parameter k, bin the N
    rank values into n_bins equally-sized bins on [0, L_thin+1] and
    test against the uniform expectation (N / n_bins per bin).

    Returns (chi2, p_value, dof) each of shape (K,).
    """
    ranks_per_sim = np.asarray(ranks_per_sim, dtype=int)
    N, K = ranks_per_sim.shape
    chi2 = np.zeros(K); pvals = np.zeros(K); dof = np.zeros(K, dtype=int)
    bin_edges = np.linspace(0, L_thin + 1, n_bins + 1)
    for k in range(K):
        counts, _ = np.histogram(ranks_per_sim[:, k], bins=bin_edges)
        expected = np.full(n_bins, N / n_bins, dtype=float)
        res = sstats.chisquare(counts, f_exp=expected)
        chi2[k]  = float(res.statistic)
        pvals[k] = float(res.pvalue)
        dof[k]   = n_bins - 1
    return chi2, pvals, dof


def run_sbc(
    pce:        PCESurrogate,
    prior:      PriorSpec,
    sigma:      np.ndarray,
    N_sims:     int,
    n_warmup:   int,
    n_samples:  int,
    L_thin:     int,
    seed:       int = 0,
    verbose:    bool = True,
) -> dict:
    """Run N_sims SBC iterations.  Returns aggregated diagnostics."""
    K = int(pce.n_params)
    rng_np = np.random.default_rng(int(seed))
    predict_pce = pce_to_jax(pce)                                # JAX-traceable

    # Pre-construct prior-mean Laplace cov for warm-start of every chain.
    # SBC convention: each simulation runs an INDEPENDENT chain initialised
    # somewhere reasonable — prior mean is fine.
    cov_init = np.asarray(prior.cov, dtype=float)                # (K, K)

    ranks_per_sim = np.full((N_sims, K), -1, dtype=int)
    theta_stars   = np.empty((N_sims, K))
    bad_runs      = []
    t0 = time.perf_counter()
    for sim in range(N_sims):
        theta_star = prior.sample(rng_np)
        # y_obs via PCE (the model SBC is validating)
        y_clean = np.asarray(predict_pce(jnp.asarray(theta_star)))
        if not np.all(np.isfinite(y_clean)):
            bad_runs.append(("y_clean_nan", sim, theta_star))
            continue
        y_obs   = y_clean + rng_np.standard_normal(sigma.size) * sigma

        log_post = make_log_posterior(pce, prior, y_obs, sigma)
        key = jax.random.PRNGKey(int(seed) + sim + 1)
        try:
            samples = _run_single_nuts(
                log_post, prior.mean.copy(), cov_init,
                n_warmup, n_samples, key,
            )
        except Exception as e:
            bad_runs.append((f"nuts_fail:{type(e).__name__}", sim, str(e)))
            continue
        if not np.all(np.isfinite(samples)):
            bad_runs.append(("samples_nan", sim, theta_star))
            continue

        ranks = compute_sbc_ranks(samples, theta_star, L_thin)
        ranks_per_sim[sim] = ranks
        theta_stars[sim]   = theta_star
        if verbose and ((sim + 1) % max(N_sims // 10, 1) == 0
                        or sim == N_sims - 1):
            dt = time.perf_counter() - t0
            rate = (sim + 1) / max(dt, 1e-6)
            eta = (N_sims - sim - 1) / max(rate, 1e-6)
            print(f"   sim {sim+1:>4d}/{N_sims}  "
                  f"({rate:.2f} sim/s,  ETA {eta:.0f}s)")

    valid = ranks_per_sim[:, 0] >= 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise RuntimeError(
            f"All {N_sims} SBC runs failed:\n" +
            "\n".join(f"  {r}" for r in bad_runs[:5])
        )
    if verbose and bad_runs:
        print(f"   {len(bad_runs)} / {N_sims} runs failed; first few: "
              f"{bad_runs[:3]}")

    ranks_valid = ranks_per_sim[valid]
    n_bins = min(20, L_thin + 1)
    chi2, pvals, dof = sbc_chi2_uniformity(ranks_valid, L_thin, n_bins=n_bins)
    return {
        "ranks":           ranks_valid,
        "theta_stars":     theta_stars[valid],
        "L_thin":          int(L_thin),
        "n_bins":          int(n_bins),
        "chi2":            chi2,
        "p_values":        pvals,
        "dof":             dof,
        "n_valid":         n_valid,
        "n_total":         int(N_sims),
        "wall_time_s":     float(time.perf_counter() - t0),
        "bad_runs":        bad_runs,
    }


# ── PART B helpers — OED Laplace cross-check ─────────────────────────────

def _build_neg_log_posterior_np(fm, prior, y_obs, sigma):
    """Pure-numpy neg log posterior through the true GS solver."""
    Sinv = 1.0 / (sigma * sigma)
    def nlp(theta_arr):
        theta_arr = np.asarray(theta_arr, dtype=float).ravel()
        y_pred = fm(theta_arr)
        if not np.all(np.isfinite(y_pred)):
            return 1e30
        resid = y_obs - y_pred
        log_lik = -0.5 * float(np.sum(resid * resid * Sinv))
        d = theta_arr - prior.mean
        log_prior = -0.5 * float(d @ prior.cov_inv @ d)
        return -(log_lik + log_prior)
    return nlp


def map_and_laplace_through_true_solver(
    fm:         ForwardModel,
    prior:      PriorSpec,
    y_obs:      np.ndarray,
    sigma:      np.ndarray,
    eps_jac:    float = 1e-5,
    verbose:    bool = False,
) -> dict:
    """MAP via scipy L-BFGS-B + Gauss-Newton Laplace via FD Jacobian.

    Returns dict with theta_map, sigma_post (K, K), J_map, I_fisher, H_gn,
    spec (eigenspectrum of I_fisher).
    """
    K = int(fm.n_params)
    nlp = _build_neg_log_posterior_np(fm, prior, y_obs, sigma)
    # Use prior.bounds if available; otherwise fall back to the standard
    # SplineProfile-friendly (0, 4·μ) box.  The fallback only triggers
    # for unusual priors (and breaks if μ_k = 0, which is why we prefer
    # prior.bounds when set).
    if hasattr(prior, "bounds") and prior.bounds is not None:
        low, high = prior.bounds
        bounds = [(float(low[k]), float(high[k])) for k in range(K)]
    else:
        bounds = [(0.0, 4.0 * float(prior.mean[k])) for k in range(K)]
    res = sopt.minimize(
        nlp, x0=prior.mean.copy(), method="L-BFGS-B", jac="3-point",
        bounds=bounds,
        options={"maxiter": 200, "ftol": 1e-10, "gtol": 1e-8},
    )
    theta_map = np.asarray(res.x, dtype=float)
    J_map = fm.jacobian(theta_map, eps=eps_jac)
    I_fisher = compute_fisher_information(J_map, 1.0 / (sigma * sigma))
    H_gn = I_fisher + prior.cov_inv
    H_gn = 0.5 * (H_gn + H_gn.T)
    Sigma_post = np.linalg.solve(H_gn, np.eye(K))
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    spec = eigenspectrum_analysis(I_fisher, eps_rel=1e-3)
    if verbose:
        print(f"    MAP converged = {res.success},  n_fev = {res.nfev}")
    return {
        "theta_map":   theta_map,
        "J":           J_map,
        "I_fisher":    I_fisher,
        "H_gn":        H_gn,
        "Sigma_post":  Sigma_post,
        "spec":        spec,
        "converged":   bool(res.success),
        "n_fev":       int(res.nfev),
    }


def oed_laplace_crosscheck(
    fm_factory,
    layout_baseline:  SensorLayout,
    layout_optimized: SensorLayout,
    prior:            PriorSpec,
    diag_cfg:         DiagnosticConfig,
    seed:             int = 1,
    r_effective:      int = 4,
    verbose:          bool = True,
) -> dict:
    """Run MAP + Laplace through the TRUE GS solver on both layouts,
    using the SAME drawn θ_true so the comparison is controlled.

    Comparison basis: the baseline Fisher eigenvectors at θ_MAP(baseline).
    Both posterior covariances are projected onto these eigvecs;
    the empirical narrowing ratio is then σ_base / σ_opt per direction.
    The Cramér-Rao prediction is √(λ_opt / λ_base) per direction.
    """
    rng = np.random.default_rng(int(seed))
    theta_true = prior.sample(rng)

    # ── Baseline pass ──
    fm_b = fm_factory(layout_baseline)
    y_clean_b = fm_b(theta_true)
    if not np.all(np.isfinite(y_clean_b)):
        raise RuntimeError("baseline forward NaN at theta_true.")
    sigma_b = _sigma_from_y_and_types(y_clean_b, layout_baseline.types, diag_cfg)
    y_obs_b = y_clean_b + rng.standard_normal(sigma_b.size) * sigma_b
    if verbose: print("  baseline MAP + Laplace …")
    res_b = map_and_laplace_through_true_solver(
        fm_b, prior, y_obs_b, sigma_b, verbose=verbose,
    )

    # ── Optimized pass ──
    fm_o = fm_factory(layout_optimized)
    y_clean_o = fm_o(theta_true)
    if not np.all(np.isfinite(y_clean_o)):
        raise RuntimeError("optimized forward NaN at theta_true.")
    sigma_o = _sigma_from_y_and_types(y_clean_o, layout_optimized.types,
                                       diag_cfg)
    y_obs_o = y_clean_o + rng.standard_normal(sigma_o.size) * sigma_o
    if verbose: print("  optimized MAP + Laplace …")
    res_o = map_and_laplace_through_true_solver(
        fm_o, prior, y_obs_o, sigma_o, verbose=verbose,
    )

    # ── Projection on the baseline Fisher eigenvectors ──
    V = res_b["spec"].eigenvectors                          # (K, K) columns = baseline Fisher eigvecs
    K = V.shape[0]
    sigma_post_b = np.empty(K); sigma_post_o = np.empty(K)
    for k in range(K):
        v = V[:, k]
        sigma_post_b[k] = float(np.sqrt(max(v @ res_b["Sigma_post"] @ v, 0.0)))
        sigma_post_o[k] = float(np.sqrt(max(v @ res_o["Sigma_post"] @ v, 0.0)))
    narrowing_empirical = sigma_post_b / np.maximum(sigma_post_o, 1e-300)

    # ── Cramér-Rao prediction ──
    lambda_b = res_b["spec"].eigenvalues                    # baseline Fisher eigenvalues
    # Compute optimized Fisher's projection along the BASELINE eigenvectors
    # for the apples-to-apples per-direction prediction:
    # λ_k^{opt|base-basis} = v_k^T I_opt v_k
    lambda_o_proj = np.empty(K)
    for k in range(K):
        v = V[:, k]
        lambda_o_proj[k] = float(v @ res_o["I_fisher"] @ v)
    narrowing_predicted = np.sqrt(
        np.maximum(lambda_o_proj, 0.0) / np.maximum(lambda_b, 1e-300)
    )

    return {
        "theta_true":      theta_true,
        "res_baseline":    res_b,
        "res_optimized":   res_o,
        "V_baseline":      V,
        "sigma_post_baseline":  sigma_post_b,
        "sigma_post_optimized": sigma_post_o,
        "narrowing_empirical":  narrowing_empirical,
        "lambda_baseline":      lambda_b,
        "lambda_optimized_proj": lambda_o_proj,
        "narrowing_predicted":   narrowing_predicted,
        "r":               int(r_effective),
    }


# ── Plotting helpers ────────────────────────────────────────────────────

def _ensure(p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); return p


def plot_sbc_histograms(sbc: dict, save_path):
    """One panel per parameter: rank histogram with the uniform reference
    band and ±2σ binomial CI shaded."""
    import matplotlib.pyplot as plt
    save_path = _ensure(save_path)
    ranks = sbc["ranks"]; L_thin = sbc["L_thin"]; n_bins = sbc["n_bins"]
    N, K = ranks.shape
    expected = N / n_bins
    sigma_bin = float(np.sqrt(N * (1.0 / n_bins) * (1 - 1.0 / n_bins)))
    nrows = (K + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(11, 3 * nrows),
                             sharey=True)
    axes = np.atleast_2d(axes).ravel()
    bin_edges = np.linspace(0, L_thin + 1, n_bins + 1)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    for k in range(K):
        ax = axes[k]
        counts, _ = np.histogram(ranks[:, k], bins=bin_edges)
        ax.bar(centers, counts, width=(bin_edges[1] - bin_edges[0]) * 0.95,
               color="tab:blue", edgecolor="black", lw=0.4)
        ax.axhline(expected, color="black", linestyle="--", lw=1.0,
                   label="uniform expectation")
        ax.fill_between([0, L_thin + 1],
                        expected - 2 * sigma_bin, expected + 2 * sigma_bin,
                        color="black", alpha=0.10, label=r"$\pm 2\sigma$")
        ax.set_xlim(0, L_thin + 1)
        ax.set_title(f"$\\theta_{{{k+1}}}$   "
                     f"$\\chi^2={sbc['chi2'][k]:.1f}$  "
                     f"$p={sbc['p_values'][k]:.2f}$",
                     fontsize=10)
        if k % 3 == 0:
            ax.set_ylabel("count")
        ax.set_xlabel("rank of $\\theta^*$ among posterior samples")
        ax.grid(True, axis="y", alpha=0.3)
        if k == 0:
            ax.legend(loc="best", fontsize=8)
    for k in range(K, nrows * 3):
        axes[k].axis("off")
    fig.suptitle(
        f"SBC rank histograms (N = {N} simulations, L_thin = {L_thin}, "
        f"K = {K})", fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_oed_crosscheck(oed: dict, save_path):
    """Bar chart: per-mode empirical narrowing ratio vs CR prediction."""
    import matplotlib.pyplot as plt
    save_path = _ensure(save_path)
    K = oed["narrowing_empirical"].size
    r = oed["r"]
    idx = np.arange(1, K + 1)
    w = 0.4
    fig, ax = plt.subplots(figsize=(7, 4.2))
    emp = oed["narrowing_empirical"]
    pre = oed["narrowing_predicted"]
    ax.bar(idx - w/2, pre, width=w, color="tab:orange", edgecolor="black",
           lw=0.5, label=r"CR prediction $\sqrt{\lambda_k^{\rm opt}/\lambda_k^{\rm base}}$")
    ax.bar(idx + w/2, emp, width=w, color="tab:blue", edgecolor="black",
           lw=0.5, label=r"empirical $\sigma_{\rm post,k}^{\rm base}/\sigma_{\rm post,k}^{\rm opt}$")
    ax.axhline(1.0, color="black", linestyle="--", lw=0.8,
               label="no change (ratio = 1)")
    ax.axvline(r + 0.5, color="crimson", linestyle="--", lw=1.0,
               label=f"Fisher rank ceiling r = {r}")
    ax.set_xticks(idx)
    ax.set_xlabel("Fisher eigenvector index $k$  (baseline Fisher basis)")
    ax.set_ylabel("posterior narrowing factor")
    ax.set_yscale("log")
    ax.set_title("OED Laplace cross-check: CR prediction vs measured narrowing")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ── Main ────────────────────────────────────────────────────────────────

def _package_versions() -> dict:
    import importlib.metadata as ilm
    out = {}
    for p in ["numpy", "scipy", "jax", "blackjax", "matplotlib"]:
        try: out[p] = ilm.version(p)
        except Exception: out[p] = "not_installed"
    return out


def main():
    print("=" * 72)
    print("Phase 14 --- Calibration: SBC + OED Laplace cross-check")
    print("=" * 72)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fig_dir = ROOT / "Plots, Graphs, Results" / f"phase14_{timestamp}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    art_dir = ROOT / "Bayesian Inversion" / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    # ── Shared geometry ─────────────────────────────────────────────
    bdy = DShapeBoundary(R0=6.2, a=2.0, kappa=1.7, delta=0.33)
    solver_cfg = SolverConfig(tol=1e-5, max_iter=80, relaxation=0.5)
    # SBC at K=5 uses the same 48x48 grid as Phase 9/10; OED cross-check
    # at K=10 uses the 96x96 grid that Phase 12/13 standardised on.
    grid_48 = RectangularGrid(48, 48, R_min=3.5, R_max=9.0,
                              Z_min=-4.0, Z_max=4.0)
    grid_48.attach_boundary(bdy)
    grid_96 = RectangularGrid(96, 96, R_min=3.5, R_max=9.0,
                              Z_min=-4.0, Z_max=4.0)
    grid_96.attach_boundary(bdy)

    diag_cfg = DiagnosticConfig(
        n_bprobes=12, n_flux_loops=8, probe_psinorm=0.85,
        noise_level=0.01, noise_floor_B=1e-4, noise_floor_psi=1e-3,
    )

    # ──────────────────────────────────────────────────────────────────
    # PART A: SBC at K=5 via PCE + NUTS
    # ──────────────────────────────────────────────────────────────────
    print("\n[PART A] SBC at K=5 through PCE + NUTS …")
    K_sbc = 5
    prior_sbc = PriorSpec.default_prior(K_sbc)

    # Build reference equilibrium + 32-sensor layout on 48x48 for sigma
    ref_profile_5 = SplineProfile(np.linspace(1.5e6, 0.3e6, K_sbc))
    ref_solver_5  = FixedBoundaryGSSolver(grid_48, ref_profile_5, solver_cfg)
    ref_result_5  = ref_solver_5.solve()
    layout_48 = SensorLayout.default_layout(diag_cfg, bdy, ref_result_5)
    diag_op_48 = DiagnosticOperator(layout_48, grid_48)
    fm_5 = ForwardModel(ref_solver_5, ref_profile_5, diag_op_48)
    y_at_mean_5 = fm_5(prior_sbc.mean.copy())
    sigma_sbc = NoiseModel.from_config(diag_cfg, y_at_mean_5).sigma
    sigma_median = float(np.median(sigma_sbc))
    print(f"   sigma_median = {sigma_median:.3e}, m = {diag_op_48.n_obs}")

    # Load Phase 9 PCE
    pce_path = ROOT / "Forward Surrogate" / "artifacts" / "pce"
    pce = PCESurrogate.load(str(pce_path))
    print(f"   loaded PCE from {pce_path} (K={pce.n_params}, m={pce.n_obs})")
    if pce.n_params != K_sbc:
        raise RuntimeError(
            f"PCE K={pce.n_params} != SBC K={K_sbc}.  SBC requires "
            "a K-matched surrogate."
        )

    N_sims  = 200
    n_warm  = 300
    n_samp  = 500
    L_thin  = 100
    print(f"   running N_sims = {N_sims} simulations  "
          f"(single chain, n_warmup={n_warm}, n_samples={n_samp}, "
          f"L_thin={L_thin}) …")
    sbc_result = run_sbc(
        pce=pce, prior=prior_sbc, sigma=sigma_sbc,
        N_sims=N_sims, n_warmup=n_warm, n_samples=n_samp, L_thin=L_thin,
        seed=0, verbose=True,
    )
    print(f"   SBC done in {sbc_result['wall_time_s']:.0f}s  "
          f"({sbc_result['n_valid']}/{sbc_result['n_total']} valid)")
    print(f"   per-parameter chi-sq p-values: "
          f"{np.array2string(sbc_result['p_values'], precision=3)}")
    n_failing = int(np.sum(sbc_result["p_values"] < 0.05))
    print(f"   parameters failing uniformity at p<0.05: {n_failing}/{K_sbc}")
    plot_sbc_histograms(sbc_result, fig_dir / "phase14_sbc_histograms.png")

    # ──────────────────────────────────────────────────────────────────
    # PART B: OED Laplace cross-check at K=10 via true GS solver
    # ──────────────────────────────────────────────────────────────────
    print("\n[PART B] OED Laplace cross-check at K=10 (true GS solver) …")
    K_oed = 10
    prior_oed = PriorSpec.default_prior(K_oed)

    # Reference equilibrium on 96x96 for sensor placement
    ref_profile_5_96 = SplineProfile(np.linspace(1.5e6, 0.3e6, 5))
    ref_solver_96    = FixedBoundaryGSSolver(grid_96, ref_profile_5_96,
                                              solver_cfg)
    ref_result_96    = ref_solver_96.solve()

    # Baseline layout: same canonical 32-sensor placement on 96x96 grid
    layout_baseline = SensorLayout.default_layout(diag_cfg, bdy, ref_result_96)

    # Optimized layout: load from Phase 13 artifact
    p13_meta_path = art_dir / "latest_phase13.json"
    with open(p13_meta_path) as f:
        meta13 = json.load(f)
    p13_npz_path = Path(meta13["npz_path"])
    p13 = np.load(p13_npz_path, allow_pickle=False)
    layout_optimized = SensorLayout(
        R=p13["layout_optimized_R"].copy(),
        Z=p13["layout_optimized_Z"].copy(),
        types=list(p13["layout_optimized_types"].astype(str)),
    )
    print(f"   baseline:  m = {layout_baseline.n_sensors}  "
          f"(uniform on psi_bar=0.85)")
    print(f"   optimized: m = {layout_optimized.n_sensors}  "
          f"(greedy log-det, from latest_phase13.json)")

    # Per-layout ForwardModel factory at K=10
    prof_10 = SplineProfile(prior_oed.mean.copy(), n_coeffs=K_oed)
    solver_10 = FixedBoundaryGSSolver(grid_96, prof_10, solver_cfg)
    def fm_factory(layout: SensorLayout) -> ForwardModel:
        diag_op = DiagnosticOperator(layout, grid_96)
        return ForwardModel(solver_10, prof_10, diag_op)

    t0 = time.perf_counter()
    oed = oed_laplace_crosscheck(
        fm_factory, layout_baseline, layout_optimized,
        prior_oed, diag_cfg, seed=1, r_effective=4, verbose=True,
    )
    t_oed = time.perf_counter() - t0
    print(f"   OED cross-check done in {t_oed:.1f}s")
    r = oed["r"]
    print("   per-mode comparison (baseline Fisher eigvec basis):")
    print(f"     {'k':>3} {'pred ratio':>14} {'emp ratio':>14} "
          f"{'emp/pred':>10}  {'note':>10}")
    for k in range(min(K_oed, 8)):
        emp = oed["narrowing_empirical"][k]
        pre = oed["narrowing_predicted"][k]
        rat = emp / max(pre, 1e-30)
        note = "stiff" if k < r else "sloppy"
        print(f"     {k+1:>3} {pre:>14.3f} {emp:>14.3f} {rat:>10.3f}  {note:>10}")

    plot_oed_crosscheck(oed, fig_dir / "phase14_oed_crosscheck.png")

    # ── Save artifact ───────────────────────────────────────────────
    print("\nSaving artifact …")
    artifact_path = art_dir / f"phase14_run_{timestamp}.json"
    npz_path      = art_dir / f"phase14_run_{timestamp}_data.npz"

    np.savez_compressed(
        npz_path,
        # SBC
        sbc_ranks=sbc_result["ranks"],
        sbc_theta_stars=sbc_result["theta_stars"],
        sbc_chi2=sbc_result["chi2"],
        sbc_pvalues=sbc_result["p_values"],
        # OED
        oed_theta_true=oed["theta_true"],
        oed_V_baseline=oed["V_baseline"],
        oed_sigma_post_baseline=oed["sigma_post_baseline"],
        oed_sigma_post_optimized=oed["sigma_post_optimized"],
        oed_narrowing_empirical=oed["narrowing_empirical"],
        oed_narrowing_predicted=oed["narrowing_predicted"],
        oed_lambda_baseline=oed["lambda_baseline"],
        oed_lambda_optimized_proj=oed["lambda_optimized_proj"],
        oed_theta_map_baseline=oed["res_baseline"]["theta_map"],
        oed_theta_map_optimized=oed["res_optimized"]["theta_map"],
    )

    artifact = {
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "geometry": "ITER-class D-shape (R0=6.2, a=2.0, κ=1.7, δ=0.33)",
        "part_A_sbc": {
            "K":             K_sbc,
            "m":             int(diag_op_48.n_obs),
            "sigma_median":  sigma_median,
            "grid":          "48x48",
            "surrogate":     "PCE (Phase 9 K=5)",
            "N_sims":        N_sims,
            "n_valid":       int(sbc_result["n_valid"]),
            "n_warmup":      n_warm,
            "n_samples":     n_samp,
            "L_thin":        L_thin,
            "n_bins":        int(sbc_result["n_bins"]),
            "chi2":          sbc_result["chi2"].tolist(),
            "p_values":      sbc_result["p_values"].tolist(),
            "params_failing_uniformity_p_0p05": int(np.sum(
                sbc_result["p_values"] < 0.05
            )),
            "wall_time_s":   float(sbc_result["wall_time_s"]),
            "notes": (
                "SBC tests whether NUTS samples correctly from the posterior "
                "UNDER THE PCE SURROGATE.  It does NOT test PCE-vs-true-GS "
                "fidelity — that was Phase 9."
            ),
        },
        "part_B_oed_crosscheck": {
            "K":             K_oed,
            "grid":          "96x96",
            "solver":        "true GS via scipy.optimize.L-BFGS-B (no surrogate)",
            "r_effective":   int(r),
            "baseline_rank":          int(oed["res_baseline"]["spec"].rank),
            "optimized_rank":         int(oed["res_optimized"]["spec"].rank),
            "narrowing_empirical":    oed["narrowing_empirical"].tolist(),
            "narrowing_predicted":    oed["narrowing_predicted"].tolist(),
            "empirical_over_predicted_stiff": [
                float(oed["narrowing_empirical"][k] /
                      max(oed["narrowing_predicted"][k], 1e-300))
                for k in range(r)
            ],
            "lambda_baseline":        oed["lambda_baseline"].tolist(),
            "lambda_optimized_proj":  oed["lambda_optimized_proj"].tolist(),
            "wall_time_s":            float(t_oed),
            "notes": (
                "Compares (i) the Cramér-Rao prediction "
                "sqrt(lambda_k_opt/lambda_k_base) against (ii) the "
                "actual posterior narrowing sigma_base/sigma_opt at "
                "K=10, sigma_med, on the same theta_true.  Both posteriors "
                "are projected onto the BASELINE Fisher eigenvectors "
                "(at theta_MAP_baseline) for a per-direction comparison."
            ),
        },
        "figures_dir":     str(fig_dir),
        "npz_path":        str(npz_path),
        "package_versions": _package_versions(),
    }
    with open(artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    shutil.copy(str(artifact_path), str(art_dir / "latest_phase14.json"))

    print(f"\nArtifact:  {artifact_path}")
    print(f"NPZ data:  {npz_path}")
    print(f"Figures:   {fig_dir}/")

    print("\n" + "=" * 72)
    print("Phase 14 summary")
    print("=" * 72)
    print(f"Part A — SBC ({K_sbc} params, {sbc_result['n_valid']} sims):")
    for k in range(K_sbc):
        flag = "  ✗" if sbc_result["p_values"][k] < 0.05 else "   "
        print(f"   θ_{k+1}: chi-sq p = {sbc_result['p_values'][k]:.3f}{flag}")
    n_fail = int(np.sum(sbc_result["p_values"] < 0.05))
    print(f"   parameters failing p<0.05: {n_fail}/{K_sbc}  "
          f"(expected ~{0.05*K_sbc:.1f} under perfect calibration)")

    print(f"\nPart B — OED Laplace cross-check at K = {K_oed}:")
    print(f"   per stiff mode (k < r = {r}):")
    for k in range(r):
        print(f"     k = {k+1}:  predicted = "
              f"{oed['narrowing_predicted'][k]:>6.3f}, "
              f"empirical = {oed['narrowing_empirical'][k]:>6.3f}  "
              f"(ratio empirical/predicted = "
              f"{oed['narrowing_empirical'][k]/max(oed['narrowing_predicted'][k],1e-30):.3f})")


if __name__ == "__main__":
    main()
