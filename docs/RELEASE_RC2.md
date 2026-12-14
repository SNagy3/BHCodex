# BHCodex v2.0.0-rc.2 — Research prerelease

**Experimental scientific review candidate, not peer reviewed.** The existing v1.0.0 release, main branch and historical Zenodo DOI remain unchanged.

## What's new
- Corrected static geometry, including the standard Simpson–Visser areal radius, horizon and ISCO definitions.
- Eight-component geometric fingerprints, gauge-aware linear response, exact local expansion coefficients and symbolic kernel analysis.
- Constructive non-injectivity for compact interior profiles with identical selected fingerprints, including the restricted constant-radius interior volume rate.
- Effective energy conditions, scoped DEC vacuum-matching obstruction, and inner-horizon counterexamples.
- Stationary Kerr–Hayward interior solver, finite spectral checks, conditional second-variation inequality and local small-parameter stability argument.
- Synthetic model discrimination, independent solver comparisons and the eight-workspace Observatory.
- Archived RC1 manuscripts, RC2 mathematical addendum, review briefs and claim ledger.

## Validation
The RC2 full reconstruction at commit 40bed79ed372f353d55d33cf99a1fde00746d88b passed 108 tests (with UI dependencies), all five scientific replication jobs, 40,213 dense atlas rows with no reported failures, 36 independently coded static cases and 25 independently coded rotating cases. See [pinned validation run](https://github.com/SNagy3/BHCodex/actions/runs/49296076738). The attached evidence archives are from that exact validated commit. The prerelease packaging job separately reruns the regression suite.

## Important limitations
The restricted volume is not a general global maximal-volume theorem. No real astronomical detection, dynamical matter stability, high-spin uniform stability, or novelty/priority claim is established. The local stability argument awaits independent mathematical review. The pole-cutoff solver has a documented mesh limitation at a stringent 1e-9 tolerance; the benchmark uses 1e-7 with cutoff sensitivity checks. The v1 instrument assignments are historical, not calibrated forecasts. The original papers are review drafts and not accepted journal articles.

## Getting started
Extract the source archive, install Python 3.10 or later, then:
```bash
python -m pip install -e '.[dev,ui]'
python -m pytest -q
streamlit run research_ui.py
```
The wheel installs the computational package; use the full source archive for the Observatory and review materials.

## Assets
- Python wheel and source distribution
- Scientific evidence ZIP (five pinned workflow artifact sets and their manifests)
- Research review ZIP (manuscripts, source, figures, proofs and review documentation)
- SHA256SUMS and packaging test/environment records

This is a GitHub prerelease, not the final v2.0 release. No new DOI or journal submission has been made.
