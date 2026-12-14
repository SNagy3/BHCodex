# BHRuler and VIG integration audit
Read-only inspection of SNagy3/BHRuler and SNagy3/VIG-Framework main README
and source trees (December 14, 2026).

BHRuler documents t_g=GM/c³, r_g=GM/c² and f_ISCO*t_g=1/(2π6^(3/2)).
Its survey interface accepts Mass_Msun, Spin_a and Spin_Known. The output
Invariant_fISCO_tg is **K**, not BHCodex K_norm. Adapter multiplies by K0.
Do not treat BHRuler-derived ISCO frequency as an independent observation,
and never replace unknown spin with a physical measurement.

VIG explicitly uses C_CR=3sqrt(3)πM², consistent with alpha.2.
The VIG current validated core is Hayward/Bardeen, with other metrics
exploratory. Match definitions of u, lambda and normalization before
joining rows. VIG's universal-clock extension is not treated as established.
Adapters export Ccrit_over_CR and explicit SI quantities; these are
conversion contracts, not a cross-repository numerical validation.

Upstream links:
https://github.com/SNagy3/BHRuler
https://github.com/SNagy3/VIG-Framework
DOIs: 10.5281/zenodo.18894798 and 10.5281/zenodo.18949165.
Next gate: pin actual source commits, compare matched catalog values and
validate mass-scale independence with provenance. No upstream edits.
