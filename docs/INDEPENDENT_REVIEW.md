# Independent scientific review package
Target reviewers: mathematical relativity (proof and causal structure),
numerical relativity (variational problem and solver errors), and
astrophysical inference (observable definitions and likelihood assumptions).
No reviewer has been retained or contacted.

Reproduce:
    git checkout research/v2-foundations
    python -m pip install -e '.[dev,ui]'
    python -m pytest -q
    python -m bhcodex.beta1 --output beta1_artifacts
    streamlit run research_ui.py

Review in order:
1. Paper/bhcodex_v2_beta1_review.md and docs/BETA1_THEOREMS.md.
2. Verify the exact mass normalization, matching and volume bound;
   try counterexamples outside the stated hypotheses.
3. Independently derive stress conservation, the DEC obstruction, and
   the cubic inner zero; distinguish static regularity from completeness.
4. Compare tensor_audit against an external symbolic relativity package;
   independently solve the rotating BVP and the second variation.
5. Inspect actual CSVs, plots, manifest checksums and failed/unresolved
   intervals. Do not infer continuum bounds from samples.
6. Compare full related-work texts, including compact vacuum cores and
   inner-extremal constructions; record novelty disagreements.
7. Record claim ID, verdict (accept/revise/reject/not reviewed), exact
   evidence, and reviewer identity/affiliation if they consent.
No real-world observation is inferred. Keep PR draft and do not publish
or merge until user-directed review and remaining gates are addressed.
