# Alpha.4 release gate
Run python -m bhcodex.alpha4 --output alpha4_artifacts after pytest.
The workflow builds exact-core and stress profiles, independent precision
replication, 441 attempted stationary rotating fingerprint rows, finite-mode
second variation, Fisher subset comparisons, held-out model experiments,
pinned upstream comparisons, figures and checksums. Counts are targets
until the workflow reports results.
A failed numerical gate must be investigated, not suppressed.
A successful gate does not establish global variational maximality,
dynamical stability of matter, novelty, or observational validation.
No merge to main or external publication before review.
