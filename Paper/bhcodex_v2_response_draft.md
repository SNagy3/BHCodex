# Working mathematical draft: geometric responses and identifiability
Not for submission; independent proof review and workflow evidence pending.

Use A=A0+εh, R=r+εq, B=(1+2εp)/A, with A0=1−2/r and
fixed mass and time at infinity. Under the local areal coordinate change
R=r+εq, the physical lapse and radial perturbations are
H=h−A0' q and P=p−q'. Thus in areal gauge B=(1+2εP)/(A0+εH).
This parameterization avoids assuming a smooth additive B perturbation
at the Schwarzschild coordinate pole. Away from the horizon, an additive
j is equivalent to p=(A0 j+h/A0)/2.

The normalized first-order responses for K and the restricted volume C
are the alpha.2 formulas with H in place of h. The shadow response is
−3H(3)/2, normalized horizon area response −2H(2), and normalized surface
gravity response 2H'(2)+2H(2)−P(2). The efficiency response follows by
differentiating E=A/sqrt(A−RA'/2) at R=6, where dE/dR=0.
At fixed R=8, the squared radial epicyclic frequency is
[A''−2A'^2/A+3A'/R]/(2B). The Kretschmann scalar is formed from the four
spherical orthonormal curvature components. Its response is evaluated
at fixed areal radius 8M, not at an arbitrary coordinate radius.

Pure coordinate changes h=A0' q and p=q' give H=P=0 and all responses
vanish. On any finite-dimensional basis of physical H,P, the response
matrix has rank at most eight. If the basis dimension exceeds eight,
there exist nonzero first-order kernel directions. This is a statement
about linearized geometric observables, not about finite perturbations
or full physical solution spaces. Compactly supported smooth changes
away from the finite set of evaluation radii are also invisible at first
order under the stated local prescriptions, subject to branch persistence.

For Kerr-Hayward stationary r(x), x=cosθ, set S=r²+a²x²,
t=1−x², W=−Δ−t r_x². The functional is 2π∫sqrt(SW)dx
over [-1,1]. Euler–Lagrange:
d/dx[−t S r_x/sqrt(SW)] = (2rW−S Δ_r)/(2sqrt(SW)).
Equatorial symmetry gives r_x(0)=0; regularity at x=1 gives
r_x(1)=[2r(−Δ)−S Δ_r]/(4S). The implementation solves with a small
pole cutoff and reports residual and sampled spacelike margin. These
conditions characterize restricted stationary extrema, not global
maximal slices anchored to a given horizon cross section.

All observables are geometrical or synthetic. No real observational
inference is claimed. Related-work review is preliminary.
