"""
bhcodex_models.py
=================
Shared foundation for BHCodex v1.0.

Contains:
  - Physical constants (M = 1, G = c = 1 throughout)
  - Metric functions f(r, u) and f'(r, u) for all models
  - Model registry with u-range limits, n_class, analytic slope
  - Plot styles

Nothing in this file does computation beyond evaluating f(r, u) at a point.
All numerical engines (atlas builder, comparator, projector) import from here.

Layer A  — all metric expressions are exact analytic forms from primary literature.
Layer B  — none. This file makes no claims.

References
----------
Hayward    : Hayward (2006) Phys. Rev. Lett. 96, 031103
Bardeen    : Bardeen (1968) Proc. GR5, Tbilisi, p. 174
Dymnikova  : Dymnikova (1992) Gen. Rel. Grav. 24, 235
Simp-Visser: Simpson & Visser (2019) JCAP 02, 042
"""

import numpy as np

# ── Physical constants ────────────────────────────────────────────────────
# M = 1, G = c = 1 throughout. All lengths in units of M.

K_SCHW = 1.0 / (6.0 ** 1.5 * 2.0 * np.pi)
# Schwarzschild ISCO invariant: f_ISCO · t_g = 1 / (6^(3/2) · 2π) ≈ 0.0108285
# This is the BHRuler exterior anchor. Used as normalization baseline.

C_NORM_FACTOR = 3.0 * np.sqrt(3.0) / 4.0
# VIG normalization denominator: 3√3/4 ≈ 1.2990
# C_norm = sqrt(max_x[x⁴·|f(x)|]) / C_NORM_FACTOR
# At Schwarzschild (u=0): C_norm = 1 exactly.

U_C_HAYWARD_BARDEEN = 4.0 / (3.0 * np.sqrt(3.0))
# Shared extremality threshold for Hayward and Bardeen: ≈ 0.7698
# Both models become extremal (outer and inner horizons merge) at this u.


# ── Metric functions ──────────────────────────────────────────────────────
# Convention: all metrics written in static form ds² = -f dt² + dr²/f + r²dΩ²
# This is equivalent to the ingoing EF form for computing circular orbits
# in the exterior and maximal-slice growth in the interior.

# ── Schwarzschild (reference, no u parameter) ─────────────────────────────
def f_schwarzschild(r):
    """f(r) = 1 - 2/r. Baseline; used in anchor checks."""
    return 1.0 - 2.0 / r

def fp_schwarzschild(r):
    """f'(r) = 2/r²."""
    return 2.0 / r**2


# ── Hayward ───────────────────────────────────────────────────────────────
def f_hayward(r, u):
    """
    f(r) = 1 - 2r² / (r³ + 2u²)

    Hayward (2006). u is the regularization length scale.
    Reduces to Schwarzschild at u = 0 (exact).
    Extremal at u = U_C_HAYWARD_BARDEEN (two horizons merge).
    Weak-deformation expansion: f ≈ f_Schw + u² · (4/r⁴) + O(u⁴), so n = 4.
    """
    return 1.0 - 2.0 * r**2 / (r**3 + 2.0 * u**2)

def fp_hayward(r, u):
    """f'(r) = 2r(r³ - 4u²) / (r³ + 2u²)²"""
    d = (r**3 + 2.0 * u**2) ** 2
    return 2.0 * r * (r**3 - 4.0 * u**2) / d


# ── Bardeen ───────────────────────────────────────────────────────────────
def f_bardeen(r, u):
    """
    f(r) = 1 - 2r² / (r² + u²)^(3/2)

    Bardeen (1968). u is the magnetic charge parameter.
    Reduces to Schwarzschild at u = 0 (exact).
    Extremal at u = U_C_HAYWARD_BARDEEN (same threshold as Hayward).
    Weak-deformation expansion: f ≈ f_Schw + u² · (3/r³) + O(u⁴), so n = 3.
    """
    return 1.0 - 2.0 * r**2 / (r**2 + u**2) ** 1.5

def fp_bardeen(r, u):
    """f'(r) = 2r(r² - 2u²) / (r² + u²)^(5/2)"""
    d = (r**2 + u**2) ** 2.5
    return 2.0 * r * (r**2 - 2.0 * u**2) / d


# ── Dymnikova ─────────────────────────────────────────────────────────────
def f_dymnikova(r, u):
    """
    f(r) = 1 - (2/r)(1 - exp(-r³ / 2u²))

    Dymnikova (1992). u is the de Sitter core length scale.
    Reduces to Schwarzschild as u → 0⁺ for any fixed r > 0 (limit, not u=0).
    Extremal near u ≈ 1.13 (M=1, numerical).

    Key property: exp(-r³/2u²) is transcendentally small at r = r_ISCO = 6
    for all physically relevant u. ISCO invariant K(u) = K_SCHW to all
    polynomial orders — Dymnikova's regularization is entirely interior.
    """
    if r <= 0 or u <= 0:
        return -1.0
    return 1.0 - (2.0 / r) * (1.0 - np.exp(-r**3 / (2.0 * u**2)))

def fp_dymnikova(r, u):
    """
    f'(r) = (2/r²)(1 - exp(-r³/2u²)) - (3r/u²)exp(-r³/2u²)
    """
    if r <= 0 or u <= 0:
        return 0.0
    e = np.exp(-r**3 / (2.0 * u**2))
    return (2.0 / r**2) * (1.0 - e) - (3.0 * r / u**2) * e


# ── Simpson-Visser ────────────────────────────────────────────────────────
def f_simpvis(r, u):
    """
    f(r) = 1 - 2 / sqrt(r² + u²)

    Simpson & Visser (2019). u is the bounce/core radius.
    Reduces to Schwarzschild at u = 0 (exact).
    Extremal at u = 1.0 (M=1, exact: sqrt(r²+1) = 2 → r = sqrt(3)).
    Weak-deformation expansion: f ≈ f_Schw + u² · (1/r³) + O(u⁴), so n = 3.
    Same n-class as Bardeen but different coefficient c (c=1 vs c=3).
    Fingerprint-equivalent to Bardeen at O(u²); diverges at O(u⁴).
    """
    return 1.0 - 2.0 / np.sqrt(r**2 + u**2)

def fp_simpvis(r, u):
    """f'(r) = 2r / (r² + u²)^(3/2)"""
    return 2.0 * r / (r**2 + u**2) ** 1.5


# ── Model registry ────────────────────────────────────────────────────────
# Each entry is a dict with everything downstream modules need.
# The anchor check uses u_anchor (not u=0 for Dymnikova — singularity at u=0).
# u_extremal is the estimated extremal value (where horizons merge).
# n_class is the power-law exponent of the weak-deformation correction.
# slope_analytic is the exact fingerprint slope at u=0: -4^n / (2n²-n+1).

def _slope(n):
    """Exact fingerprint slope for regularization class n."""
    return -(4.0 ** n) / (2 * n**2 - n + 1)

MODELS = {
    'hayward': {
        'f':            f_hayward,
        'fp':           fp_hayward,
        'label':        'Hayward',
        'u_anchor':     0.0,
        'u_extremal':   U_C_HAYWARD_BARDEEN,
        'u_scan_max':   0.90 * U_C_HAYWARD_BARDEEN,
        'n_class':      4,
        'c_coeff':      4,
        'slope_analytic': _slope(4),
        'tangent_type': 'polynomial',
        'polynomial_slope_applicable': True,
        'color':        'b',
        'linestyle':    '-',
    },
    'bardeen': {
        'f':            f_bardeen,
        'fp':           fp_bardeen,
        'label':        'Bardeen',
        'u_anchor':     0.0,
        'u_extremal':   U_C_HAYWARD_BARDEEN,
        'u_scan_max':   0.90 * U_C_HAYWARD_BARDEEN,
        'n_class':      3,
        'c_coeff':      3,
        'slope_analytic': _slope(3),
        'tangent_type': 'polynomial',
        'polynomial_slope_applicable': True,
        'color':        'r',
        'linestyle':    '--',
    },
    'dymnikova': {
        'f':            f_dymnikova,
        'fp':           fp_dymnikova,
        'label':        'Dymnikova',
        'u_anchor':     1e-7,                   # u=0 is singular; use epsilon
        'u_extremal':   1.13,                   # numerical estimate (M=1)
        'u_scan_max':   0.90 * 1.10,
        'n_class':      None,                   # exponential — no finite n
        'c_coeff':      None,
        'slope_analytic': np.nan,               # degenerate: not a standard tangent
        'tangent_type': 'degenerate_exponential',  # K_norm fixed at 1; vertical segment
        'polynomial_slope_applicable': False,   # slope theorem does NOT apply
        'color':        'g',
        'linestyle':    '-.',
    },
    'simpvis': {
        'f':            f_simpvis,
        'fp':           fp_simpvis,
        'label':        'Simpson-Visser',
        'u_anchor':     0.0,
        'u_extremal':   1.0,
        'u_scan_max':   0.90 * 1.0,
        'n_class':      3,
        'c_coeff':      1,
        'slope_analytic': _slope(3),
        'tangent_type': 'polynomial',
        'polynomial_slope_applicable': True,
        'color':        'm',
        'linestyle':    ':',
    },
}

MODEL_NAMES = list(MODELS.keys())


# ── Convenience accessors ─────────────────────────────────────────────────

def get_model(name):
    """Return the registry entry for a model name. Raises ValueError if unknown."""
    if name not in MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Available: {MODEL_NAMES}"
        )
    return MODELS[name]

def get_f(name):
    """Return (f, fp) tuple for a model."""
    m = get_model(name)
    return m['f'], m['fp']

def list_models():
    """Print a summary of all registered models."""
    print(f"\n{'Model':12s}  {'n_class':>8}  {'slope':>10}  {'u_extremal':>12}  label")
    print("─" * 56)
    for name, m in MODELS.items():
        n   = str(m['n_class']) if m['n_class'] else '∞'
        if m.get('polynomial_slope_applicable', True) and np.isfinite(m['slope_analytic']):
            s = f"{m['slope_analytic']:.4f}"
        else:
            s = 'n/a (degenerate exponential)'
        print(f"  {name:12s}  {n:>8}  {s:>10}  {m['u_extremal']:>12.4f}  {m['label']}")
    print()


# ── Self-test ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("bhcodex_models.py — self-test")
    print("=" * 44)

    # 1. Constants
    print(f"\nConstants:")
    print(f"  K_SCHW        = {K_SCHW:.10f}  (expect ≈ 0.0108285)")
    print(f"  C_NORM_FACTOR = {C_NORM_FACTOR:.10f}  (expect ≈ 1.2990476)")
    print(f"  U_C (H/B)     = {U_C_HAYWARD_BARDEEN:.10f}  (expect ≈ 0.7698004)")

    # 2. Schwarzschild limit: all models must return f_Schw(r) at u→0
    print(f"\nSchwarzschild limit check (f(r, u→0) == f_Schw(r)):")
    for r in [2.0, 6.0, 10.0]:
        f_s = f_schwarzschild(r)
        for name, m in MODELS.items():
            u = m['u_anchor'] if m['u_anchor'] > 0 else 1e-9
            fval = m['f'](r, u)
            err  = abs(fval - f_s)
            tag  = "OK" if err < 1e-4 else "FAIL"
            print(f"  {name:12s}  r={r:.0f}  f={fval:.8f}  f_Schw={f_s:.8f}  err={err:.2e}  [{tag}]")

    # 3. f' consistency: compare analytic f' to numerical finite-difference
    print(f"\nf'(r) analytic vs numerical (r=6, u=0.1):")
    for name, m in MODELS.items():
        if name == 'dymnikova':
            u = 0.3
        else:
            u = 0.1
        r = 6.0
        dr = 1e-6
        fp_ana = m['fp'](r, u)
        fp_num = (m['f'](r+dr, u) - m['f'](r-dr, u)) / (2*dr)
        err = abs(fp_ana - fp_num) / (abs(fp_num) + 1e-15)
        tag = "OK" if err < 1e-6 else "FAIL"
        print(f"  {name:12s}  fp_ana={fp_ana:.9f}  fp_num={fp_num:.9f}  rel_err={err:.2e}  [{tag}]")

    # 4. Slope theorem
    print(f"\nSlope theorem  -4^n / (2n²-n+1):")
    for name, m in MODELS.items():
        n = m['n_class']
        s = m['slope_analytic']
        if n is not None:
            verify = -(4**n) / (2*n**2 - n + 1)
            match = "OK" if abs(s - verify) < 1e-12 else "FAIL"
            print(f"  {name:12s}  n={n}  slope={s:.6f}  [{match}]")
        else:
            print(f"  {name:12s}  n=∞   slope=n/a (degenerate exponential class; theorem does not apply)")

    # 5. Registry summary
    list_models()
