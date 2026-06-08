"""Surrogate / inverse-operator models (Phases 1-2). Populated at Gates G1/G2.

Planned modules (THESIS_SPEC.md §6): ``mlp``, ``deeponet``, ``dino``,
``ensemble``, ``compress``.

Implemented:
- ``difno`` — (Derivative-Informed) Fourier Neural Operator inverse map
  ``y -> psi(R, Z)``. See :class:`thesis_gs.models.difno.DIFNO`. Exercised today on a
  toy analytic flux family (experiments/exp_difno_demo.py); trains on the real GS
  dataset unchanged once the Gate-G0 forward path lands.
"""

from thesis_gs.models.difno import DIFNO  # noqa: F401
