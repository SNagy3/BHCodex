# Alpha.2: numerical reconstruction and research gates
The alpha.1 CI report recorded 6 failures and 11 passes: the photon sphere
called a routine that divided by the timelike circular-orbit denominator,
which vanishes at a null circular orbit. Alpha.2 replaces that operation
with the marginal-stability numerator N'D−ND' (L²=N/D); D>0 is enforced
before division.

## Candidate exact degeneracy
For Simpson–Visser, R=sqrt(r²+u²) and A=1−2/R. At R=6 the circular
frequency and binding energy are Schwarzschild's. The spherical null
critical impact parameter at R=3 is 3sqrt(3); horizon area is 16π.
Within the constant-r volume family, maximize R^4(2/R−1) for u≤R≤2.
It attains its unrestricted maximum at R=1.5; for u>1.5 the maximum is
at the throat. Hence C=1 for u≤1.5 and
C=4u² sqrt(2/u−1)/(3sqrt(3)) for 1.5<u<2.
This is an exact result for that functional, not a proof of the full
global maximal-slice geometry. Surface gravity normalized to Schwarzschild
is sqrt(1−u²/4). Radial epicyclic frequency at fixed R=8 normalized to
Schwarzschild is sqrt(1−u²/64). Both break the joint ISCO-volume degeneracy.
Neither is claimed to be an easily accessible real-world measurement.

## Dymnikova
Independent mpmath calculation at 250 decimal digits, solving the
marginal-stability condition and evaluating Ω, gives:
u=0.5: ΔK≈4.06903225942e−182
u=0.7: ΔK≈8.27300828265e−91
u=0.9: ΔK≈1.97952103553e−53
u=1.1: ΔK≈1.22916804144e−34
These are numerical values, not proof of novelty; confirm precision
convergence and analytic asymptotics. The adaptive backend has a digit cap.

## Second-order classification
For ε=u² and X=K−1, write K=1+k1 ε+k2 ε²/2 and C=1+c1 ε+c2 ε²/2.
Then α=c1/k1 and β=(c2 k1−c1 k2)/(2 k1³), where k1≠0.
Use implicit differentiation at the two stationary points, not an
ill-conditioned tiny-u polynomial fit.

## Rotating volume
For the stationary axisymmetric trial embedding r=r(θ), the induced
determinant in the Kerr-like Boyer–Lindquist metric gives
2π∫sinθ sqrt[Σ(−Δ−r'²)]dθ. Require r>0 and −Δ−r'²>0.
The restricted even-Legendre ansatz is a starting point for the
Euler–Lagrange problem. Sampled constraints, numerical optima and finite
trial families do not prove global maximality or match a specified
horizon-anchored boundary-value problem.

## Literature anchors and prior art
- Simpson & Visser, Black-bounce to traversable wormhole, JCAP 02 (2019) 042.
- Epicyclic Oscillations around Simpson–Visser Regular Black Holes and Wormholes,
  Universe 7 (2021) 279, https://doi.org/10.3390/universe7080279.
- Christodoulou & Rovelli, How big is a black hole?, PRD 91 (2015) 064046,
  https://arxiv.org/abs/1411.2854.
- Bambi & Modesto, Rotating regular black holes, Phys Lett B (2013),
  https://arxiv.org/abs/1302.6075.
- The interior volume calculation for an axially symmetric black hole,
  https://www.sciencedirect.com/science/article/pii/S0370269318309134.
These establish related prior work; the novelty of the combined fingerprint
classification requires a dedicated literature comparison, not a priority claim.

## Validation commands
    python -m pytest -q
    python -m bhcodex.validation --n 101 --output validation
    python -m bhcodex.atlas static --n 2000 --output static_v2.csv
    python -m bhcodex.atlas forecast --input Catalog/bhcodex_kerr_kerr_atlas.csv --output forecast_v2.csv
Compare 2000/4000 point atlases and near-extremal samples before release.
The independent solver assumes a single exterior minimum and uses the same
metric functions; an independent implementation in another coordinate
convention is still required. No instrument data or observational claim.
