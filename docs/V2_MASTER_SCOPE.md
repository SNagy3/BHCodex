# BHCodex evolution program | 2.0 alpha
Original paper and v1 pipeline are preserved for historical reproducibility.
This branch adds a parallel, experimental implementation. No publication
claims or changes to main are authorized by a prototype alone.

| ID | Initial deliverable | Exit gate |
|---|---|---|
| BH-001 | Independent areal radius, corrected absolute volume, SV domain | Verify full line elements, limiting cases and regularity |
| BH-002 | Static atlas generator, explicit failure records | Reproduce all baselines, convergence grid, independent solver |
| BH-003 | Per-spin forecast, absolute shift, N-sigma threshold | Re-run both Kerr catalogs; document physical vs scanned limits |
| BH-004 | Functional linear response | Independent symbolic derivation, hypotheses and literature audit |
| BH-005 | Anchored higher-order fit | Compare analytic coefficients and sampling convergence |
| BH-006 | ISCO, volume, shadow, efficiency, area vector | Define invariant conventions, add epicyclic and curvature checks |
| BH-007 | Constant-r rotating volume ansatz | Derive induced determinant; solve variational problem and compare Kerr literature |
| BH-008 | Gaussian grid posterior prototype | Simulations, priors, validated instrument forward models |
| BH-009 | RN baseline alongside four corrected models | Add Kerr-Newman and literature-verified models with tests |
| BH-010 | Whitened Jacobian nullspace diagnostics | Demonstrate exact/approximate degeneracies and global identifiability |
| BH-011 | Installable shared-core package | Review BHRuler/VIG interfaces before migrating external repos |
| BH-012 | Streamlit explorer prototype | Accessibility, plots, export and input validation |
| BH-013 | Correction notes and regression tests | Full rerun, provenance ledger, independently reviewed revised manuscript |

## Release gates
1. Scientific corrections and reproducibility; do not overwrite v1 artifacts.
2. Generalized geometry and higher-order fingerprints, with proof review.
3. Rotating interior: constant-radius candidate is only a lower-bound family
   within the relevant variational problem, not proof of a global maximum.
4. Inference: no actual observational constraints without likelihood calibration.

## Run
    python -m pip install -e ".[dev]"
    python -m pytest
    python -m bhcodex.atlas static --n 100 --output atlas_v2.csv
    python -m bhcodex.atlas forecast --input Catalog/bhcodex_kerr_kerr_atlas.csv --output forecast_v2.csv
    python -m pip install -e ".[ui]"
    streamlit run research_ui.py

Current alpha is unvalidated as a complete package. Root finding uses finite
grids and may miss very near-extremal or multiple branches; scan failures
are recorded. Dymnikova still needs high-precision numerical verification.
No repository outside BHCodex is modified.
