# Beta.1 theorem audit
## Exact finite-fingerprint non-injectivity
For fixed M=1, choose 0<b<3/2 and a nonnegative density supported in
[0,b] with total mass 1, a finite smooth center and sufficient matching
regularity. Let A=1-2m/r, B=1/A, R=r. Since 0<=m<=1, the restricted
volume objective -r^4 A<=2r^3-r^4, with equality at r=3/2. The bound
27/16 follows from factoring the difference:
27/16-(2r^3-r^4)=(r-3/2)^2(r^2+r+3/4).
The outer Schwarzschild region fixes the other seven quantities exactly.
The polynomial family in EXACT_NONUNIQUENESS.md has finite curvature,
distinct central curvature, and C^3 matching. It yields an uncountable
set of inequivalent regular-center metrics with the same eight values
as Schwarzschild. This is not a statement about global maximal volume,
geodesic completeness, matter dynamics, or every possible observable.

## DEC obstruction
For differentiable density rho>=0, radial pressure p_r=-rho and
stress conservation give p_t=-rho-r rho'/2. DEC requires p_t<=rho,
hence (r^4 rho)'=r^3(4rho+r rho')>=0. If rho(r0)>0 at r0>0,
then r^4 rho(r)>=r0^4 rho(r0)>0 for every r>=r0 where the inequality
holds. It cannot reach zero continuously at a finite boundary. Therefore
a nontrivial compactly supported differentiable nonnegative profile in
this class must violate DEC somewhere. The conclusion does not apply
to all anisotropic fluids, shells, discontinuous densities or general B.
For the polynomial core, rho-pt is proportional to
(1-x²)^2(2-5x²), so DEC fails for sqrt(2/5)<x<1.

## Horizon structure
m/r for the polynomial core increases and then decreases: the derivative
of r m'-m is r m'', and m'' changes sign once inside b. The ratio starts
at zero and ends at 1/b>2/3, so it crosses 1/2 exactly once on its
increasing branch. The inner zero is simple and has nonzero surface
gravity; outer horizon remains r=2. This is a kinematic diagnostic.
No dynamical evolution or global causal extension is established here.

An alternative compact construction replaces A by A³/L² near the inner
zero, with a C³ plateau cutoff transitioning back to A before b.
Choose L>|A| throughout the support, so sign is unchanged, and wherever
A<0 the modified lapse is no more negative. Where A>=0 the new lapse
is nonnegative. The same volume bound and exterior equality persist.
The inner zero is now cubic: A_new'=A_new''=0 and
A_new'''=6 A'^3/L² !=0. Thus surface gravity vanishes exactly, but this
does not demonstrate stability or preservation of NEC/WEC. The effective
energy conditions of this modified core are evaluated separately.
