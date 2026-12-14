# Black Hole Research Interoperability Standard 1.0.0 (draft)
BHRuler, VIG and BHCodex retain separate repositories and DOIs.
A record identifies model, mass in solar masses, signed dimensionless spin,
whether spin is known, deformation u/M, normalized K and C, source commit,
volume prescription and status. Null spin is permitted only when not
claimed known. A numerical assumption must not be presented as a measured
spin. The record origin is computed_geometry, not observation.
K=K_norm/(2π6^(3/2)), f=K/t_g, t_g=GM/c³.
Ccrit=C_norm 3√3π r_g² in geometric m², and physical volume rate
is C_norm 3√3π r_g³/t_g in m³/s for normalized asymptotic time.
Do not conflate constant-radius volume, stationary axisymmetric volume
and globally maximal horizon-anchored volume. Do not conflate different
deformation conventions. See src/bhcodex/standard.py and
benchmarks/upstream for pinned regression data.
Versioning proposal: additive compatible schema revisions are minor;
changed field definitions or normalizations require a major revision.
No upstream adoption has occurred; this is a BHCodex-side contract.
