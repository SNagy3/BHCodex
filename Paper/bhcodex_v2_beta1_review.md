# Finite exterior–interior black hole fingerprints: geometric response, non-injectivity and energy conditions
Stephen L. Nagy | Independent research | BHCodex 2.0 Beta.1 review draft

## Abstract
We examine identifiability of static spherical metrics using a finite
vector of normalized geometric quantities. With fixed asymptotic mass and
time normalization, we derive a gauge-aware linear response generalizing
the exterior ISCO–interior volume slope and construct an exact
non-injectivity example: an uncountable class of regular-center compact
mass profiles has the same eight selected fingerprints as Schwarzschild.
The interior component is a restricted constant-radius volume functional,
not a general global maximal-slice theorem. The compact monotone density
can obey the effective null and weak energy conditions, while the
dominant energy condition cannot hold throughout any nontrivial smooth
compact density in the specified p_r=-rho class. We also study a cubic
inner-horizon modification without asserting dynamical viability.
These results concern geometric information under stated prescriptions,
not telescope measurements or evidence of singularity resolution.

## 1. Definitions
Set G=c=M=1 and fix asymptotic time normalization. Write
ds²=-A dt²+B dr²+R²dΩ². In the static metric library B=1/A.
The eight-component vector consists of K=Omega_ISCO/(2π) divided by its
Schwarzschild value, restricted volume-rate C divided by 3√3π,
critical photon impact parameter divided by 3√3, orbital binding
efficiency divided by 1−sqrt(8/9), outer horizon area divided by 16π,
surface gravity divided by 1/4, radial epicyclic frequency at R=8 divided
by Schwarzschild, and Kretschmann scalar at R=8 divided by 48/8^6.
The outer stable circular branch and positive-radius exterior are used.
These are geometrical descriptors, not eight independently measurable data.

## 2. Linear geometric response
Let A0=1−2/r, A=A0+εh, R=r+εq, B=(1+2εp)/A.
Transform to areal coordinates; H=h−A0' q, P=p−q'. Pure radial
reparameterizations give H=P=0. With persistent nondegenerate extrema,
dK_norm/dε=(3/2)(72H''(6)+18H'(6)+H(6)),
dC_norm/dε=−(3/2)H(3/2).
The ISCO equation in areal coordinates is
3AA'+rAA''−2r(A')²=0; differentiate implicitly and evaluate
Omega²=A'/(2r). For the volume, use the envelope theorem on
W=−r⁴A, whose Schwarzschild maximum is 27/16.
For H=c/r^n (c nonzero, n positive integer), the response ratio is
−4^n/(2n²−n+1). If the exterior derivative vanishes the slope is undefined.
The remaining derivatives are in the response implementation and
derivation draft. On a finite 12-dimensional physical basis the eight
response rows have exact rank eight, nullity four; this is local
linear algebra and does not itself prove finite degeneracy.

## 3. Exact non-injectivity
Take any nonnegative finite-center mass density with total mass one
and support below b<3/2, with regular matching. Set A=1−2m/r.
Then m<=1 gives −r⁴A<=2r³−r⁴<=27/16, with equality at r=3/2
since m=1 there. The polynomial example is
m=315/16 [x³/3−3x⁵/5+3x⁷/7−x⁹/9] for x=r/b<1, and m=1 otherwise.
It has C³ matching, a regular center, and central Kretschmann
scalar 4134.375/b^6. All seven other observables are fixed by the
unchanged Schwarzschild exterior. Thus the selected map is noninjective
even between the singular Schwarzschild center and regular centers.
The proof does not establish geodesic completeness or global volume.

## 4. Effective energy conditions
Einstein's equation for B=1/A gives rho=m'/(4πr²),
pr=−rho, pt=−rho−r rho'/2. The polynomial density is
315(1−x²)^3/(64πb³). It is nonnegative and decreasing inside b;
therefore NEC and WEC hold, SEC fails near zero.
DEC implies pt<=rho, or (r⁴rho)'>=0. Positive density cannot
continuously vanish at finite b if that inequality holds everywhere.
Thus compact support is incompatible with everywhere DEC in this
particular stress class. For the explicit core DEC fails for x²>2/5
and x<1. No specified matter Lagrangian or dynamical stability is inferred.

## 5. Inner horizons and limitations
The compact polynomial core has one simple inner zero of A, with
nonzero surface gravity. A localized blend into A³/L² produces a
triple zero while preserving sign, exterior geometry and the restricted
volume bound. This alternative has zero inner surface gravity; its energy
conditions are distinct from the original monotone-density core.
Inner-extremal geometries and their possible semiclassical instabilities
are known in prior work. We make no mass-inflation avoidance claim.

## 6. Reproducibility
Alpha.2 report: 40,213 atlas rows, zero failed rows; maximum cross-solver
errors 6.22e−8 and 1.19e−11 for K and C.
Alpha.3: 1,606 adaptive rows and rank eight/nullity four.
Alpha.4: 80 regression tests on Python 3.10 and 3.12; 21 independent
precision replication cases, maximum discrepancy 8.88e−15; 441
restricted stationary rotating cases, 67 pinned upstream comparisons.
Beta.1 outputs proof certificate, tensor cross-checks, horizon profiles,
Galerkin spectra and artifact manifest checks. The automated Beta.1 report (commit 1576b1a) records 96 passing tests,
50 horizon cases, 168 direct tensor comparisons, 21 nonlinear coordinate
checks and 35 spectral cases. Maximum reported tensor discrepancy was
2.08e-15, and maximum gauge discrepancy 3.28e-13 (defined in beta1.py).
The 32-mode largest Ritz eigenvalues were negative in all sampled cases;
this is not a rigorous infinite-dimensional spectral bound. The triple
inner-zero construction exhibited negative sampled NEC/WEC margins,
so it is a geometric counterexample, not a physically admissible solution
under those conditions. Three historical artifact manifests passed
checksum verification. See docs/BETA1_RESULTS.md for the pinned report
and artifact. Independent review and manual figure inspection remain open.

## 7. Scope and related work
Compact Schwarzschild-like configurations with p_r=−rho and regular
centers already appear in Zaslavskii (arXiv:2509.00899), Ovalle
(PRD 109 104032, 2024), and Casadio et al. (PRD 111 064036, 2025);
no novelty is asserted for the compact core itself; shadow degeneracy was studied by
Lima Junior et al. (PRD 103 084040, 2021). Christodoulou and Rovelli
(PRD 91 064046, 2015) provide the volume anchor. Simpson and Visser
(JCAP 02 042, 2019) give the black-bounce geometry. Carballo-Rubio et al.
(JHEP 05 132, 2021; JHEP 09 118, 2022; arXiv:2607.03916) and
PRD 107 125023 (2023) address inner-horizon instabilities. Maurya et al.
(PRD 109 124061, 2024) investigate rotating maximal hypersurfaces.
See docs/BETA1_LITERATURE.md for links. The proposed contribution is
the joint map and its precisely scoped degeneracy argument; novelty
requires full-text comparison and independent review.

## Conclusion
Finite selected geometric observables need not uniquely identify a
spacetime, even with exact precision. Additional observables and physical
constraints may improve identifiability in restricted model classes,
but cannot justify unrestricted reconstruction. All observational,
dynamical and global variational claims remain outside this paper's scope.

Review draft only. No journal submission or DOI update is authorized.
