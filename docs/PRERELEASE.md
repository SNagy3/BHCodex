# BHCodex v2.0.0 RC5
Research pre-release, not a stable release or peer-reviewed publication.

This checkpoint consolidates the eight scalar fingerprints, optional thirteen-field asymptotic extension, full classical turning functions, conditional inverse geometry, exact non-identifiability results and joint exterior/interior consistency. The previous RC2 and stable APIs and historical records are retained.

Exact companion source pins:
- BHRuler v3.0.0-alpha.1: 93f42b00c32e4e702676f195313e9349cd99fdfb
- VIG v2.0.0-alpha.4: c018be076a399b3a5e695a4c5faba198523d91c0

Prior scientific checkpoint fe4e6445de91ba8e43e856e24b4611969d40e871 passed 242 tests across the three repositories, 256 static comparisons, ten rotating comparisons, five unit-scale comparisons and 162 independent tensor audits. Paired synthetic inference and family-holdout experiments report both favorable and unfavorable outcomes. These are synthetic data, not independent astronomical observations. The release workflow re-runs the combined validation and regenerates current evidence using the release source pins.

Install from tagged checkouts:
```sh
git clone --branch v3.0.0-alpha.1 https://github.com/SNagy3/BHRuler.git BHRuler
git clone --branch v2.0.0-alpha.4 https://github.com/SNagy3/VIG-Framework.git VIG
git clone --branch v2.0.0-rc.5 https://github.com/SNagy3/BHCodex.git BHCodex
python -m pip install -e './BHRuler[dev,ui]' -e './VIG[dev,ui]' -e './BHCodex[dev,ui]'
cd BHCodex
python -m pytest -q
python -m bhcodex.rc5 --output rc5_artifacts --bhr-root ../BHRuler
streamlit run research_ui.py
```
See docs/RC5_UNIFIED.md and docs/CONSOLIDATION_REVIEW.md for assumptions, limitations and external-review gates. General multibranch/rotating/dynamic inverse, unrestricted physical uniqueness, quantum saturation, full measurement provenance and independent peer review remain open. No global maximality, observational interior measurement or priority claim. Existing stable release and original DOI unchanged.
