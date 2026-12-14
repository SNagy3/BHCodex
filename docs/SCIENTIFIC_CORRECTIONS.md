# Scientific corrections and hypotheses (draft)
Source: v1 Paper/bhcodex_paper_final.tex and BHCodex/ modules.

- Use ds²=-A dt²+B dr²+R² dΩ². Initial implemented family B=1/A only.
  With H=R², Ω²=A'/H', L²=H² A'/(A H'-H A'), E²=A(1+L²/H).
  Locate an outer stable marginal orbit subject to physical denominators.
- Simpson–Visser (JCAP 02 (2019) 042): R=√(r²+u²), A=1-2/R.
  For 0≤u<2, R_ISCO=6, K_norm=1, shadow radius=3√3. The throat
  transition is at u=2, not u=1. In the constant-r volume ansatz,
  C_norm=1 for u≤3/2, then declines as u approaches 2. This replaces
  the lapse-only surrogate's polynomial classification.
- The conventional Schwarzschild late-time volume coefficient is
  4π max(r²√(-A)) = 3√3 π M², at r=3M/2. Normalized C is unchanged
  by a common factor; VIG's convention must be reconciled explicitly.
- K_Schw=1/(2π 6^(3/2))=0.010829122239356613, not 0.0108285.
- For Dymnikova, solve f=f'=0: exp(-r³/(2u²))=1-r/2 and
  u²=3r²(1-r/2). Nontrivial root r≈1.702001406975; u≈1.137922411780.
  exp(-108/u²)≈5.986e-37: not exactly zero. All-orders flatness at
  u=0 is distinct from exact degeneracy; high-precision solver pending.
- For A=1-2/r+εh, R=r, B=1/A, differentiate marginal stability
  3AA'+rAA''-2r(A')²=0 and Ω²=A'/(2r). Result:
  dK/dε=(3/2)[2r²h''+3rh'+h] at r=6.
  Envelope theorem gives dC/dε=-(3/2)h(3/2).
  Their ratio recovers -4^n/(2n²-n+1) for h=c/r^n, c≠0.
  Assumptions: smooth persistent nondegenerate extrema, nonzero
  exterior response for slope, fixed mass and time normalization.
- The v1 forecast uses the minimum scan maximum across all spin slices,
  so its nondetection statements are restricted to a common rectangle.
  Each slice must instead use its own valid sampled domain. No
  extrapolation to extremality. Detection is |K-K0|≥N σ K0.
  5%, 1%, and 0.1% are illustrative fractional K errors, not demonstrated
  EHT/ngEHT/LISA measurement capabilities.
- Rotating constant-r candidate in ingoing Kerr-like coordinates:
  dV/dv=2π√(-Δ)∫₀^π√(r²+a² cos²θ) sinθ dθ.
  The integral equals √(r²+a²)+(r²/a)asinh(a/r), with a→0 limit 2r.
  Maximization over r is a restricted ansatz. Full θ-dependent
  variational solution, boundary conditions, and Kerr checks remain open.
- Finite-dimensional fingerprints cannot establish a regular interior
  from exterior data alone. Separate geometry (Layer A), simulated
  inference (Layer B), and calibrated observational claims (Layer C).

References to check before submission: Simpson & Visser (2019);
Christodoulou & Rovelli, PRD 91, 064046 (2015);
Bardeen, Press & Teukolsky (1972); v1 bibliography.
