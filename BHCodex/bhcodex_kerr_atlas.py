"""
bhcodex_kerr_atlas.py
=====================
Kerr-Hayward exterior atlas for BHCodex.

Computes the exterior ISCO invariant K(u, a) for the Kerr-Hayward metric
over a grid of regularization parameter u and spin a.

Layer A  — K(u, a) computed from full Kerr geodesic equations in the
           Kerr-Hayward background. Anchored at standard Kerr (u=0) and
           at Schwarzschild (u=0, a=0). Both anchor checks must pass.

Layer B  — Interior C_norm for Kerr-Hayward requires extending the VIG
           framework to rotating spacetimes. NOT implemented here.
           Any observational claim linking catalog objects to (u, a) values
           is model-conditional and interpretive.

Physics
-------
The Kerr-Hayward metric uses the Hayward mass function in a Kerr background:

    m(r, u) = r³ / (r³ + 2u²)

which recovers m=1 (Schwarzschild mass, M=1) at u=0, and suppresses the
central singularity for u>0.

Metric components at equatorial plane (θ=π/2, Σ=r², M=1):

    g_tt  = -(1 - 2m(r)/r)
    g_tφ  = -2a·m(r)/r
    g_φφ  = r² + a² + 2a²·m(r)/r
    Δ(r)  = r² - 2m(r)r + a²

The exterior ISCO invariant: K(u, a) = Ω_ISCO(u, a) / (2π)
where Ω is the angular velocity of the prograde ISCO orbit.

At u=0: recovers standard Kerr ISCO (verified against Bardeen 1972).
At u=0, a=0: K = K_SCHW exactly.

References
----------
Hayward (2006)  Phys. Rev. Lett. 96, 031103
Bambi & Modesto (2013)  Phys. Lett. B 721, 329
Bardeen (1972)  in Black Holes, ed. DeWitt & DeWitt

Usage
-----
    python bhcodex_kerr_atlas.py --output bhcodex_kerr --n 200
    python bhcodex_kerr_atlas.py --catalog bhcodex_master_catalog.csv --output bhcodex_kerr --n 200
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from datetime import datetime, timezone

from bhcodex_models import K_SCHW, U_C_HAYWARD_BARDEEN


# ── Spin grid ────────────────────────────────────────────────────────────
# Fixed spin values for the atlas slices.
# Each spin produces one K_norm(u) curve.

SPIN_GRID = [0.0, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99]
SPIN_COLORS = {
    0.0:  '#2c2c2c',
    0.30: '#185FA5',
    0.50: '#0F6E56',
    0.70: '#854F0B',
    0.90: '#993C1D',
    0.95: '#72243E',
    0.99: '#534AB7',
}


# ── Kerr-Hayward mass function ────────────────────────────────────────────

def m_kh(r, u):
    """
    Kerr-Hayward mass function: m(r, u) = r³ / (r³ + 2u²)

    At u=0: m = 1 (standard Kerr/Schwarzschild mass, M=1)
    At large r: m → 1
    Suppresses central singularity for u > 0.
    """
    if u == 0.0:
        return 1.0
    return r**3 / (r**3 + 2.0 * u**2)

def dm_kh(r, u):
    """
    dm/dr = 6u²r² / (r³ + 2u²)²
    At u=0: dm/dr = 0 (m = 1, constant)
    """
    if u == 0.0:
        return 0.0
    d = r**3 + 2.0 * u**2
    return 6.0 * u**2 * r**2 / d**2

def delta_kh(r, u, a):
    """Δ(r) = r² - 2m(r,u)r + a²"""
    return r**2 - 2.0 * m_kh(r, u) * r + a**2


# ── Metric components and derivatives at equatorial (θ=π/2) ──────────────

def g_equatorial(r, u, a):
    """
    Returns (g_tt, g_tφ, g_φφ) at θ=π/2.

    Derivation: at equatorial, Σ = r², so:
      g_tt = -(1 - 2m/r)
      g_tφ = -2am/r        [from cross term -4amr/Σ · sin²θ|_{θ=π/2}]
      g_φφ = r² + a² + 2a²m/r
    """
    m = m_kh(r, u)
    g_tt = -(1.0 - 2.0*m/r)
    g_tp = -2.0*a*m/r
    g_pp = r**2 + a**2 + 2.0*a**2*m/r
    return g_tt, g_tp, g_pp


def dg_equatorial(r, u, a):
    """
    Returns (∂_r g_tt, ∂_r g_tφ, ∂_r g_φφ) at θ=π/2.

    g_tt = -1 + 2m/r      → ∂_r = 2(m'r - m)/r²
    g_tφ = -2am/r         → ∂_r = -2a(m'r - m)/r²
    g_φφ = r²+a²+2a²m/r  → ∂_r = 2r + 2a²(m'r - m)/r²
    """
    m  = m_kh(r, u)
    dm = dm_kh(r, u)

    factor = (dm*r - m) / r**2   # (m'r - m)/r² appears in all three

    d_g_tt = 2.0 * factor
    d_g_tp = -2.0 * a * factor
    d_g_pp = 2.0*r + 2.0*a**2 * factor

    return d_g_tt, d_g_tp, d_g_pp


# ── Circular orbit angular velocity ──────────────────────────────────────

def omega_prograde(r, u, a):
    """
    Prograde circular orbit angular velocity Ω(r, u, a).

    From the circular orbit condition:
    ∂_r(g_tt + 2Ω g_tφ + Ω² g_φφ) = 0

    This is a quadratic in Ω:
    (∂g_φφ)Ω² + 2(∂g_tφ)Ω + (∂g_tt) = 0

    Prograde solution (+ branch):
    Ω = (-∂g_tφ + √((∂g_tφ)² - (∂g_tt)(∂g_φφ))) / ∂g_φφ

    Anchor check (u=0, a=0):
    Ω = 1/r^(3/2) → K = Ω/(2π) = K_SCHW at r=6 ✓

    Anchor check (u=0, a≠0):
    Ω = 1/(r^(3/2) + a) → standard Kerr ✓
    """
    d_tt, d_tp, d_pp = dg_equatorial(r, u, a)

    disc = d_tp**2 - d_tt * d_pp
    if disc < 0:
        return np.nan

    return (-d_tp + np.sqrt(disc)) / d_pp


# ── Circular orbit energy ─────────────────────────────────────────────────

def energy_circular(r, u, a):
    """
    Specific energy E for prograde circular equatorial orbit.

    E = -(g_tt + g_tφ Ω) / √(-g_tt - 2g_tφ Ω - g_φφ Ω²)

    ISCO is where dE/dr = 0 (last stable circular orbit).
    """
    g_tt, g_tp, g_pp = g_equatorial(r, u, a)
    Omega = omega_prograde(r, u, a)

    if np.isnan(Omega):
        return np.nan

    denom_sq = -g_tt - 2.0*g_tp*Omega - g_pp*Omega**2
    if denom_sq <= 1e-15:
        return np.nan

    numer = -(g_tt + g_tp*Omega)
    if numer <= 0:
        return np.nan

    return numer / np.sqrt(denom_sq)


# ── Horizon finder ────────────────────────────────────────────────────────

def find_outer_horizon(u, a, r_lo=0.05, r_hi=3.5, n_scan=3000):
    """
    Largest root of Δ(r, u, a) = 0.
    Returns NaN if no horizon found (naked singularity regime).
    """
    r_scan = np.linspace(r_lo, r_hi, n_scan)
    d_vals = np.array([delta_kh(r, u, a) for r in r_scan])
    changes = np.where(np.diff(np.sign(d_vals)))[0]

    if len(changes) == 0:
        return np.nan

    idx = changes[-1]  # outermost root
    try:
        return brentq(lambda r: delta_kh(r, u, a),
                      r_scan[idx], r_scan[idx+1], xtol=1e-13)
    except Exception:
        return np.nan


# ── ISCO finder ───────────────────────────────────────────────────────────

def find_r_isco_kerr(u, a, r_H, r_scan_max=14.0, n_scan=5000):
    """
    ISCO radius for Kerr-Hayward(u, a): minimum of E(r) for circular orbits.

    Method: scan E(r) for r > r_H, then refine with minimize_scalar.
    Returns NaN if no valid ISCO found.

    Anchor checks:
    - u=0, a=0: r_ISCO = 6.000 (Schwarzschild)
    - u=0, a=0.5: r_ISCO ≈ 4.233 (standard Kerr)
    - u=0, a=0.9: r_ISCO ≈ 2.321 (standard Kerr)
    """
    if np.isnan(r_H):
        return np.nan

    r_lo = r_H * 1.002
    r_scan = np.linspace(r_lo, r_scan_max, n_scan)
    E_vals = np.array([energy_circular(r, u, a) for r in r_scan])
    valid  = np.isfinite(E_vals) & (E_vals > 0)

    if not np.any(valid):
        return np.nan

    r_valid = r_scan[valid]
    E_valid = E_vals[valid]
    idx_min = np.argmin(E_valid)
    r_approx = r_valid[idx_min]

    lo = max(r_lo, r_approx - 1.0)
    hi = min(r_scan_max, r_approx + 1.0)

    try:
        res = minimize_scalar(lambda r: energy_circular(r, u, a) if r > r_lo else 1e9,
                              bounds=(lo, hi), method='bounded',
                              options={'xatol': 1e-12})
        if np.isfinite(energy_circular(res.x, u, a)):
            return res.x
    except Exception:
        pass

    return r_approx


# ── Anchor gate ───────────────────────────────────────────────────────────

def run_kerr_anchor_gate(spin_grid, tol_schw=1e-5, tol_kerr=1e-4):
    """
    Dual anchor gate:
    1. At u=0, a=0: K must equal K_SCHW to within tol_schw.
    2. At u=0, a≠0: K must match standard Kerr ISCO to within tol_kerr.

    Standard Kerr ISCO Ω = 1/(r^(3/2) + a), where r_ISCO is from Bardeen 1972.
    """
    print("Kerr-Hayward anchor gate")
    print("─" * 60)

    all_pass = True

    for a in spin_grid:
        r_H = find_outer_horizon(0.0, a)
        r_isco = find_r_isco_kerr(0.0, a, r_H)
        Omega  = omega_prograde(r_isco, 0.0, a)
        K      = Omega / (2.0 * np.pi)
        K_norm = K / K_SCHW

        # Standard Kerr reference
        if a == 0.0:
            K_ref   = K_SCHW
            r_ref   = 6.0
        else:
            r_ref = _kerr_isco_analytic(a)
            K_ref = 1.0/(r_ref**1.5 + a) / (2.0 * np.pi)

        k_err  = abs(K - K_ref) / K_ref
        r_err  = abs(r_isco - r_ref)
        tol    = tol_schw if a == 0.0 else tol_kerr
        ok     = k_err < tol
        all_pass = all_pass and ok
        tag    = "PASS" if ok else "FAIL"

        print(f"  a={a:.2f}  r_H={r_H:.4f}  r_ISCO={r_isco:.4f}  "
              f"(ref={r_ref:.4f})  K_norm={K_norm:.5f}  "
              f"err={k_err:.2e}  [{tag}]")

    print()
    if not all_pass:
        print("  ANCHOR GATE FAILED. Check metric functions.")
    return all_pass


def _kerr_isco_analytic(a):
    """
    Bardeen (1972) analytic ISCO formula for standard Kerr (prograde).
    Used for anchor verification only.
    """
    Z1 = 1 + (1 - a**2)**(1.0/3.0) * ((1+a)**(1.0/3.0) + (1-a)**(1.0/3.0))
    Z2 = np.sqrt(3.0*a**2 + Z1**2)
    return 3.0 + Z2 - np.sqrt((3.0 - Z1)*(3.0 + Z1 + 2.0*Z2))


# ── U_max finder ──────────────────────────────────────────────────────────

def find_u_extremal(a, u_lo=0.01, u_hi=2.0, n_scan=500):
    """
    Find u_extremal(a): largest u where outer and inner horizons still exist.
    Above this u, Δ(r) > 0 everywhere (naked singularity).

    Method: scan for the u where the minimum of Δ vanishes.
    """
    if a >= 1.0:
        return 0.0

    def delta_min(u):
        r_scan = np.linspace(0.1, 3.5, 2000)
        d = np.array([delta_kh(r, u, a) for r in r_scan])
        return d.min()

    u_scan = np.linspace(u_lo, u_hi, n_scan)
    dmin   = np.array([delta_min(u) for u in u_scan])
    crosses = np.where(np.diff(np.sign(dmin)))[0]

    if len(crosses) == 0:
        return u_lo  # already in naked-singularity regime

    idx = crosses[0]
    try:
        u_ext = brentq(delta_min, u_scan[idx], u_scan[idx+1], xtol=1e-6)
        return u_ext
    except Exception:
        return u_scan[idx]


# ── Per-row computation ───────────────────────────────────────────────────

def compute_row_kerr(u, a, u_max):
    """Compute one atlas row for (u, a)."""
    r_H   = find_outer_horizon(u, a)
    r_isco = find_r_isco_kerr(u, a, r_H) if not np.isnan(r_H) else np.nan
    Omega  = omega_prograde(r_isco, u, a) if not np.isnan(r_isco) else np.nan
    K      = Omega / (2.0 * np.pi) if not np.isnan(Omega) else np.nan
    K_norm = K / K_SCHW if not np.isnan(K) else np.nan

    return {
        'model':     'kerr_hayward',
        'u':         u,
        'a':         a,
        'u_frac':    u / u_max if u_max > 0 else np.nan,
        'u_max':     u_max,
        'r_horizon': r_H,
        'r_isco':    r_isco,
        'K':         K,
        'K_norm':    K_norm,
        'C_norm':    np.nan,   # Layer B: Kerr-VIG not implemented
        'domain_flag': 'ok' if np.isfinite(K_norm) else 'no_horizon',
    }


# ── Main atlas build ──────────────────────────────────────────────────────

def build_kerr_atlas(spin_grid, n, u_max_frac, output):
    """Build the Kerr-Hayward exterior atlas."""
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 62)
    print("BHCodex — Kerr-Hayward Exterior Atlas")
    print(f"Spins  : {spin_grid}")
    print(f"n      : {n} u-points per spin slice")
    print(f"Output : {output}_*")
    print(f"Time   : {timestamp}")
    print("=" * 62)
    print()
    print("Layer A: K(u,a) from Kerr geodesics. Anchored at standard Kerr.")
    print("Layer B: C_norm (interior) NOT computed — Kerr-VIG pending.")
    print()

    # Anchor gate — must pass before scan
    if not run_kerr_anchor_gate(spin_grid):
        return None

    all_rows = []
    u_maxes  = {}

    for a in spin_grid:
        u_ext = find_u_extremal(a) * u_max_frac
        u_maxes[a] = u_ext
        print(f"  a={a:.2f}  u_max={u_ext:.4f}  ({n} points)")

        # Always include explicit u=0 anchor row
        row0 = compute_row_kerr(0.0, a, u_ext)
        row0['domain_flag'] = 'anchor'
        all_rows.append(row0)

        u_grid = np.linspace(1e-5, u_ext, n)
        for u in u_grid:
            row = compute_row_kerr(u, a, u_ext)
            all_rows.append(row)

    df = pd.DataFrame(all_rows)

    # Sort by a then u
    df = df.sort_values(['a', 'u']).reset_index(drop=True)

    path = f'{output}_kerr_atlas.csv'
    df.to_csv(path, index=False)
    print(f"\n  Saved: {path}")
    print(f"  Rows : {len(df)}  ({df['domain_flag'].value_counts().to_dict()})")

    return df


# ── Figures ───────────────────────────────────────────────────────────────

def make_kerr_figures(df, output):
    """
    Figure 1: K_norm vs u for each spin slice.
    Figure 2: K_norm vs a at u=0 (pure Kerr limit) + catalog points.
    """
    df_ok = df[df['domain_flag'].isin(['ok', 'anchor'])].copy()

    # ── Figure 1: K_norm vs u ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    for a in sorted(df_ok['a'].unique()):
        sub = df_ok[df_ok['a'] == a].sort_values('u')
        col = SPIN_COLORS.get(a, 'gray')
        ax.plot(sub['u'], sub['K_norm'],
                color=col, lw=2.2, label=f'a = {a:.2f}')

    ax.axhline(1.0, color='gray', ls=':', lw=0.8, alpha=0.5)
    ax.text(0.01, 1.005, 'Schwarzschild limit', fontsize=8.5, color='gray')
    ax.set_xlabel('Regularization parameter  u  (M = 1 units)', fontsize=12)
    ax.set_ylabel('K(u, a) / K_Schw   [exterior ISCO invariant]', fontsize=12)
    ax.set_title('Kerr-Hayward exterior atlas\n'
                 'Layer A: K_norm(u, a) — each curve is a fixed spin slice',
                 fontsize=11)
    ax.legend(fontsize=10, title='Spin a*', loc='upper left')
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    p1 = f'{output}_kerr_K_vs_u.png'
    plt.savefig(p1, dpi=150); plt.close()
    print(f"  Saved: {p1}")

    # ── Figure 2: K_norm vs a at u=0 ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Standard Kerr curve (u=0)
    a_arr = np.linspace(0, 0.998, 300)
    K_kerr = np.array([1.0/(_kerr_isco_analytic(a)**1.5 + a) / (2*np.pi) / K_SCHW
                       for a in a_arr])
    ax.plot(a_arr, K_kerr, 'k-', lw=2.5, label='Standard Kerr (u = 0)')

    ax.set_xlabel('Spin parameter  a*', fontsize=12)
    ax.set_ylabel('K(0, a) / K_Schw', fontsize=12)
    ax.set_title('Kerr limit: K_norm vs spin\n'
                 '(u = 0 reduces to standard Kerr exactly)',
                 fontsize=11)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.2)
    ax.axhline(1.0, color='gray', ls=':', lw=0.8, alpha=0.5)

    # Mark catalog spine values from spin grid
    for a in SPIN_GRID[1:]:
        K_a = 1.0/(_kerr_isco_analytic(a)**1.5 + a) / (2*np.pi) / K_SCHW
        ax.plot(a, K_a, 'o', color=SPIN_COLORS[a], ms=9, zorder=5)
        ax.text(a+0.008, K_a+0.03, f'{K_a:.3f}', fontsize=8,
                color=SPIN_COLORS[a])

    plt.tight_layout()
    p2 = f'{output}_kerr_K_vs_spin.png'
    plt.savefig(p2, dpi=150); plt.close()
    print(f"  Saved: {p2}")


# ── Catalog projection onto Kerr atlas ───────────────────────────────────

def project_catalog_kerr(df_catalog, df_atlas, output):
    """
    For each catalog object with known spin, find (u, K_norm) on the
    corresponding spin slice of the Kerr-Hayward atlas.

    This is Layer B: we interpret the catalog K_obs as arising from
    Kerr-Hayward at the object's measured spin, and ask what u would
    produce that K_obs.

    Objects with Spin_Known = 'Yes' (or equivalent) get precise spin slices.
    Others use the nearest available spin in SPIN_GRID.
    """
    # Detect columns
    name_col  = next((c for c in ['Name','name','Object','object'] if c in df_catalog.columns), None)
    spin_col  = next((c for c in ['Spin_a','a_star','Spin','spin'] if c in df_catalog.columns), None)
    k_col     = next((c for c in ['f_ratio','K_obs','ISCO_Freq_Hz'] if c in df_catalog.columns), None)
    tg_col    = next((c for c in ['Grav_Time_tg_s','t_g_s'] if c in df_catalog.columns), None)

    rows = []
    for _, obj in df_catalog.iterrows():
        name  = str(obj[name_col]) if name_col else f'obj_{_}'
        a_obj = float(obj[spin_col]) if spin_col and pd.notna(obj[spin_col]) else 0.0

        # Get K_obs_norm
        if k_col == 'f_ratio':
            K_obs_norm = float(obj[k_col]) if pd.notna(obj[k_col]) else np.nan
        elif k_col == 'ISCO_Freq_Hz' and tg_col:
            K_obs_norm = float(obj[k_col]) * float(obj[tg_col]) / K_SCHW
        else:
            K_obs_norm = np.nan

        if np.isnan(K_obs_norm) or K_obs_norm <= 0:
            continue

        # Find nearest spin slice in atlas
        a_nearest = min(SPIN_GRID, key=lambda x: abs(x - a_obj))
        sub = df_atlas[(df_atlas['a'] == a_nearest) &
                       df_atlas['domain_flag'].isin(['ok', 'anchor'])].sort_values('u')

        if sub.empty:
            continue

        K_arr = sub['K_norm'].values
        u_arr = sub['u'].values

        K_max_slice = K_arr.max()
        K_min_slice = K_arr.min()

        if K_obs_norm > K_max_slice:
            flag = 'above_slice_range'
            u_proj = u_arr[-1]
            K_proj = K_max_slice
        elif K_obs_norm < K_min_slice:
            flag = 'below_slice_range'
            u_proj = 0.0
            K_proj = K_min_slice
        else:
            flag = 'ok'
            idx   = np.argmin(np.abs(K_arr - K_obs_norm))
            u_proj = float(u_arr[idx])
            K_proj = float(K_arr[idx])

        rows.append({
            'name':        name,
            'a_obj':       a_obj,
            'a_slice':     a_nearest,
            'K_obs_norm':  round(K_obs_norm, 6),
            'K_proj':      round(K_proj, 6),
            'u_proj':      round(u_proj, 6),
            'C_norm':      np.nan,  # Layer B: not implemented
            'proj_flag':   flag,
            'layer':       'B_kerr_spin_interpreted',
        })

    df_proj = pd.DataFrame(rows)
    path = f'{output}_kerr_projection.csv'
    df_proj.to_csv(path, index=False)
    print(f"  Saved: {path}  ({len(df_proj)} objects)")
    return df_proj


# ── Projection figure ─────────────────────────────────────────────────────

def make_projection_figure(df_atlas, df_proj, output):
    """
    K_norm vs u atlas with catalog objects projected onto their spin slices.
    Objects colored by spin. Out-of-range objects shown at slice boundary.
    """
    df_ok  = df_atlas[df_atlas['domain_flag'].isin(['ok', 'anchor'])].copy()
    fig, ax = plt.subplots(figsize=(12, 7))

    for a in sorted(df_ok['a'].unique()):
        sub = df_ok[df_ok['a'] == a].sort_values('u')
        col = SPIN_COLORS.get(a, 'gray')
        ax.plot(sub['u'], sub['K_norm'], color=col, lw=2.0,
                label=f'a = {a:.2f}', alpha=0.8)

    if df_proj is not None and not df_proj.empty:
        ok_proj   = df_proj[df_proj['proj_flag'] == 'ok']
        over_proj = df_proj[df_proj['proj_flag'] == 'above_slice_range']

        if not ok_proj.empty:
            spins = pd.to_numeric(ok_proj['a_obj'], errors='coerce').fillna(0.5)
            sc = ax.scatter(ok_proj['u_proj'], ok_proj['K_obs_norm'],
                            c=spins, cmap='plasma', vmin=0, vmax=1,
                            s=60, zorder=5, alpha=0.85, marker='D',
                            label='in-range objects')
            plt.colorbar(sc, ax=ax, label='spin a*', shrink=0.7)
            for _, row in ok_proj.iterrows():
                ax.annotate(str(row['name'])[:10],
                            xy=(row['u_proj'], row['K_obs_norm']),
                            xytext=(3, 3), textcoords='offset points',
                            fontsize=5.5, alpha=0.8)

        if not over_proj.empty:
            # Show above-range at the right edge of their spin slice
            for _, row in over_proj.iterrows():
                a_s  = row['a_slice']
                sub  = df_ok[df_ok['a'] == a_s].sort_values('u')
                u_max = sub['u'].max()
                col   = SPIN_COLORS.get(a_s, 'gray')
                ax.plot(u_max, row['K_obs_norm'], '>',
                        color=col, ms=6, alpha=0.5, zorder=4)

    ax.axhline(1.0, color='gray', ls=':', lw=0.8, alpha=0.5)
    ax.set_xlabel('Regularization parameter  u', fontsize=12)
    ax.set_ylabel('K_norm = K(u, a) / K_Schw', fontsize=12)
    ax.set_title('Kerr-Hayward exterior atlas — catalog projection\n'
                 'Layer B: spin-interpreted, model-conditional',
                 fontsize=11)
    ax.legend(fontsize=9, loc='upper left', title='Spin slices')
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = f'{output}_kerr_projection_figure.png'
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ── Summary ───────────────────────────────────────────────────────────────

def print_summary(df, df_proj=None):
    print("\n── Layer A results (Kerr-Hayward exterior) " + "─" * 18)
    for a in sorted(df['a'].unique()):
        sub = df[(df['a'] == a) & df['domain_flag'].isin(['ok', 'anchor'])]
        if sub.empty:
            continue
        print(f"\n  a = {a:.2f}")
        print(f"    K_norm range: {sub['K_norm'].min():.5f} – {sub['K_norm'].max():.5f}")
        print(f"    r_ISCO range: {sub['r_isco'].min():.4f} – {sub['r_isco'].max():.4f}")
        print(f"    u_max:        {sub['u'].max():.4f}")

    print("\n── Layer B note " + "─" * 44)
    print("  C_norm not computed — requires Kerr-VIG extension.")
    print("  Catalog projection is spin-interpreted and model-conditional.")
    if df_proj is not None and not df_proj.empty:
        n_ok  = (df_proj['proj_flag'] == 'ok').sum()
        n_oor = (df_proj['proj_flag'] != 'ok').sum()
        print(f"  Projected: {n_ok} in range, {n_oor} out of range.")
    print("─" * 60)


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='BHCodex — Kerr-Hayward Exterior Atlas',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bhcodex_kerr_atlas.py --output bhcodex_kerr --n 200
  python bhcodex_kerr_atlas.py --catalog bhcodex_master_catalog.csv --output bhcodex_kerr
        """
    )
    p.add_argument('--output',      default='bhcodex_kerr')
    p.add_argument('--n',           type=int,   default=200)
    p.add_argument('--u_max_frac',  type=float, default=0.90)
    p.add_argument('--catalog',     default=None)
    p.add_argument('--spins',       default='all',
                   help='Comma-separated spins or "all"')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.spins == 'all':
        spin_grid = SPIN_GRID
    else:
        spin_grid = [float(s) for s in args.spins.split(',')]

    df_atlas = build_kerr_atlas(spin_grid, args.n, args.u_max_frac, args.output)

    if df_atlas is not None:
        print()
        make_kerr_figures(df_atlas, args.output)

        df_proj = None
        if args.catalog:
            print()
            df_catalog = pd.read_csv(args.catalog)
            print(f"  Catalog: {len(df_catalog)} objects from {args.catalog}")
            df_proj = project_catalog_kerr(df_catalog, df_atlas, args.output)
            make_projection_figure(df_atlas, df_proj, args.output)

        print()
        print_summary(df_atlas, df_proj)
        print()
        print("── Done ──")
