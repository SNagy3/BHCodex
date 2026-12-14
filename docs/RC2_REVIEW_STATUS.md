# RC2 review status
Pinned numerical workflow commit 2b63f594de6d142bf3cbab0c6e2642fe547469bb.
https://github.com/SNagy3/BHCodex/actions/runs/49293933522
All five jobs completed successfully.
- Independent: https://github.com/SNagy3/BHCodex/actions/runs/49293933522/artifacts/16754780277
- Fresh alpha2: https://github.com/SNagy3/BHCodex/actions/runs/49293933522/artifacts/16755850450
- Fresh alpha3: https://github.com/SNagy3/BHCodex/actions/runs/49293933522/artifacts/16751859997
- Fresh alpha4: https://github.com/SNagy3/BHCodex/actions/runs/49293933522/artifacts/16752234824
- Fresh beta1: https://github.com/SNagy3/BHCodex/actions/runs/49293933522/artifacts/16755020347

Independent replication: 36 static and 25 rotating cases, zero reported failures. Max absolute discrepancies K 1.1102230246251565e-14, static C 9.992007221626409e-16, rotating C 9.41453803804393e-10. Max ISCO radius criterion difference 4.529709940470639e-14; largest FE eigenvalue -21.232620770820958 and sampled Schur complement -3.368136912205393. These are finite estimates.
Fresh alpha2: 40,213 atlas rows; zero failed rows; max static cross-solver K discrepancy 6.221639803349888e-08, C 1.1856016168820815e-11. Fresh alpha3: 1,606 adaptive rows, 600 synthetic draws; rank 8/nullity 4. Fresh alpha4: 441 rotating cases, 67 upstream rows, 7,200 inference evaluations. Fresh beta1: 50 horizon cases, 168 tensor cases, 21 gauge cases, 35 spectral cases. All configured gates passed at the pinned commit.
All five downloaded archives were verified against internal SHA-256 manifests (54 files total, excluding manifests). Compared 31 CSV tables with historical counterparts (Research/RC2/fresh_comparison.csv); no schema, categorical or nonfinite mismatches. Alpha3 and alpha4 parsed numeric cells agree exactly. Largest scaled difference across all tables was 1.7354054619926995e-6 in alpha2 precision forecasts. This is not bitwise reproducibility. Beta1's largest scaled discrepancy was 4.263256414435979e-13 in spectral convergence. Beta1 fresh job did not rerun the optional historical-artifact audit; the separate local audit verified downloaded archives.
The generalized DEC obstruction is a restricted application of vacuum conservation (Minguzzi, Gen Rel Grav 47, 32 (2015), doi:10.1007/s10714-015-1878-4). The slow-Kerr formula agrees with Maurya et al., arXiv:2404.15140v2. Local implicit-function and coercivity argument needs independent mathematical review; high-spin uniform bound unproved. The latest analytic regression tests are separate from the pinned five-job numerical workflow.
The exact RC1 original review manuscript and both companion PDFs, LaTeX sources, vector figures and selected audit files are committed under Research/RC1, with each imported blob hash checked. The full original archive remains separate; the RC2 addendum is under Paper/RC2. No new publication, DOI, tag or main merge. No reviewer has been contacted. Review briefs remain in docs/RC1_REVIEW_BRIEFS.md.
