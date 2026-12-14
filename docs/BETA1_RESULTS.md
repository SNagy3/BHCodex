# Beta.1 automated verification results
Scientific workflow commit: 1576b1a094f41b71d3f3ea3780abc6f63050cea7.
GitHub Actions run 49285637786, completed successfully.
https://github.com/SNagy3/BHCodex/actions/runs/49285637786
Artifact: https://github.com/SNagy3/BHCodex/actions/runs/49285637786/artifacts/16750038203

| Quantity | Reported value |
|---|---:|
| Regression tests on Python 3.10 and 3.12 (each) | 96 passed |
| Core horizon cases | 50 |
| Maximum restricted volume objective discrepancy | 4.440892098500626e-16 |
| Tensor cases | 168 |
| Maximum scaled tensor error | 2.081769038931478e-15 |
| Nonlinear gauge cases | 21 |
| Maximum gauge discrepancy | 3.280328044039223e-13 |
| Spectral cases | 35 |
| Failed spectral cases | 0 |
| Positive 32-mode Ritz cases | 0 |
| Largest sampled Ritz eigenvalue | -21.14922845311298 |
| Maximum 16-to-32-mode largest eigenvalue change | 6.302514066192089e-11 |
| Historical artifact sets with verified SHA-256 manifests | 3 |
| Triple-core minimum sampled NEC | -1218.8390431160326 |
| Triple-core minimum sampled WEC | -1218.8390431160326 |

The negative NEC/WEC values invalidate any claim that the triple-root
modification is NEC/WEC admissible. They are not a proof that every
possible degenerate inner horizon requires NEC violation. Original
monotone-density cores and the modified triple-root cores are separate
families. Spectral results are finite Ritz approximations, not rigorous
bounds on the full stationary operator or dynamical spacetime stability.
The tensor error uses |difference|/(1+|reference|), not a uniform
relative-error guarantee. The gauge error combines the absolute Ricci
scalar and scaled curvature discrepancy. The volume error refers to
the restricted squared objective W, not a global maximal volume.

Automated historical audit checks file hashes, table schemas and image
decodability; it does not certify every figure's scientific interpretation.
Latest UI commit is distinct from the scientific verification commit.
No independent scientist has reviewed this branch. No main merge.
