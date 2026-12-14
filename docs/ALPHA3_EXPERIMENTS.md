# Alpha.3 experiment plan
Run python -m bhcodex.alpha3 --output alpha3_artifacts.
Artifacts: eight-observable adaptive atlas; exact response matrix/kernel on
a declared physical basis; singular-value spectrum; synthetic recovery
and conditional coverage; stationary rotating BVP with pole cutoff
comparison; provenance report and checksums.
Adaptive error is a midpoint estimate, not a proven uniform bound.
Near-extremal horizon bracketing uses analytic lapse minima for the
Hayward, Bardeen and Dymnikova families, and closed-form horizons for
RN and SV. Extremal endpoints are excluded. Failures remain explicit.

Pinned upstream comparison samples:
- BHRuler 223ac1426e6ce2b730e29aecff3b579871eb7279,
  data/bh_ruler_check_2025.csv (four rows).
- VIG f7d7e177f6908c18d45d08499b04e0b74733f1be,
  Results/master_hayward_atlas.csv and master_bardeen_atlas.csv (eight rows).
These regression fixtures test numerical conventions; they do not constitute
full upstream integration or independent observational verification.

The synthetic observatory includes a geometry-only exterior subset,
K/C, and all eight quantities. Equal prior model mass, discrete uniform
within model, additive Gaussian error of 0.01 in normalized units.
No claim that interior volume, surface gravity or local curvature can be
measured directly. Out-of-family recovery is future work.
