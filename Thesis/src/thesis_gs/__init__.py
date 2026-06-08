"""thesis-gs: derivative-informed Bayesian Grad-Shafranov equilibrium reconstruction.

See ``THESIS_SPEC.md`` for the master spec. Subpackages:

- ``geometry``  machine templates, sensors, profile bases, Solov'ev analytic solution
- ``forward``   parameterization, observation operators, noise model
- ``solver``    GS solvers (FreeGS wrapper, JAX fixed-boundary), residual, Jacobian
- ``models``    surrogates (MLP, DeepONet, DINO, ensemble)        [Phases 1-2]
- ``inference`` priors, likelihood, MAP/Laplace, HMC, delayed-acceptance [Phase 3]
- ``eval``      SBC, coverage, CRPS, physics metrics, plotting     [Phase 3]
- ``multiplicity`` fenced multimodality chapter                    [Phase 4]
- ``utils``     PRNG hygiene, IO, logging
"""

__version__ = "0.1.0"

# Physics forward map, GS residual, and gradient FD-tests need double precision to
# meet the Gate-G0 criteria (Solov'ev observables < 1e-6, Jacobian FD-test < 1e-4).
# Must be set before any JAX array is created, hence here at package import.
# NN surrogates that want float32 for speed should cast explicitly at their boundary.
import jax as _jax

_jax.config.update("jax_enable_x64", True)
