"""
bhcodex_kerr_residual.py
========================
Regularization parameter upper limits from the Kerr-Hayward atlas.

Core question
-------------
The catalog's K_obs values equal K_Kerr(a*, u=0) by construction —
the ISCO frequencies were computed from the standard Kerr formula.
So the residual δK = K_obs - K_Kerr(a*) = 0 for all objects.

The scientifically meaningful question is therefore:
    Given realistic observational precision σ_K on K_obs for each object,
    what is the upper bound on the regularization parameter u consistent
    with the current data?

Method
------
For each object:
  1. Find their spin slice in the Kerr-Hayward atlas.
  2. Compute dK_norm/du at u=0 (the sensitivity of the exterior invariant
     to regularization, at the observed spin).
  3. Upper bound: u_upper(Nσ) = N * σ_K / (dK/du)
     i.e., the u that would produce a K_norm shift equal to N times the
     measurement uncertainty.

This gives a falsifiability statement per object:
    "If u > u_upper, the Kerr-Hayward model predicts a K_norm shift
     larger than what current observations can accommodate."

Observational precision model
------------------------------
We assign σ_K (fractional precision on K_norm) by object class, based
on published measurement methods:

  EHT targets (M87*, Sgr A*)   : 5%   (shadow + mass measurement)
  XRB continuum fitting         : 15%  (Remillard & McClintock 2006)
  XRB iron line fitting         : 20%  (Reynolds 2021 review)
  GW mergers                    : 10%  (final spin from ringdown)
  IMBH candidates               : 30%  (indirect methods)
  SMBH (dynamical mass)         : 10%  (stellar kinematics)
  Ultramassive BH               : 20%  (gas dynamics, imaging)
  Blazars/Quasars               : 25%  (jet/emission models)

These are conservative estimates. Tighter constraints follow from
better K_obs precision.

Layer A  — dK/du slopes from Kerr-Hayward atlas (computed).
           u_upper values derived from atlas slopes + assigned σ_K.
Layer B  — σ_K assignments are order-of-magnitude estimates from
           published method uncertainties, not object-specific
           posterior distributions.

Usage
-----
    python bhcodex_kerr_residual.py \\
        --atlas bhcodex_kerr_kerr_atlas.csv \\
        --catalog bhcodex_master_catalog.csv \\
        --output bhcodex_kerr
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from datetime import datetime, timezone

from bhcodex_models import K_SCHW


# ── Observational precision model ─────────────────────────────────────────
# Fractional uncertainty on K_norm by object class / regime.
# Conservative (generous) estimates — tighter limits follow from better data.

SIGMA_K_BY_REGIME = {
    # Key anchors — best measured
    'EHT Target':        0.05,
    'Milky Way Core':    0.05,
    'Maser Anchor':      0.05,
    # XRBs
    'XRB (High Spin)':   0.15,
    'XRB (Low Spin)':    0.15,
    'XRB (Jet Source)':  0.15,
    'XRB (Burst)':       0.15,
    'XRB (Variable)':    0.20,
    'High-Mass XRB':     0.20,
    'Microquasar':       0.15,
    'Limit Breaker':     0.15,
    'Standard Anchor':   0.10,
    # GW mergers
    'Vacuum Remnant':    0.10,
    'IMBH Seed':         0.10,
    # IMBH candidates
    'Best Candidate':    0.30,
    'ULX Source':        0.30,
    'Galactic Center?':  0.30,
    'Cluster Core':      0.25,
    # SMBHs
    'Seyfert 1':         0.10,
    'Seyfert 2':         0.10,
    'Radio Galaxy':      0.10,
    'Lenticular':        0.10,
    'Disk Galaxy':       0.10,
    'Virgo Cluster':     0.10,
    'Local Group':       0.10,
    'Satellite Core':    0.15,
    'Dense Core':        0.15,
    # Ultramassive
    'Standard Giant':    0.20,
    'Relic Galaxy':      0.20,
    'Coma Cluster':      0.20,
    'Leo Cluster':       0.20,
    'Core Scoured':      0.20,
    'Largest Galaxy':    0.20,
    'The Limit':         0.25,
    'Fast Grower':       0.25,
    'Cluster Quasar':    0.25,
    'Restarted Jet':     0.25,
    'High-z Blazar':     0.25,
    # Blazars / Quasars
    'Active Jet':        0.25,
    'HE Blazar':         0.25,
    'First Quasar':      0.25,
    'Lensed Quasar':     0.25,
    'Binary Primary':    0.30,
    'Dwarf Seyfert':     0.25,
    # Dwarfs
    'Dormant':           0.25,
    'Dormant Giant':     0.25,
}

DEFAULT_SIGMA_K = 0.20  # fallback if regime not in table


# ── Atlas slope computation ────────────────────────────────────────────────

def compute_dK_du_at_u0(df_atlas, a_target, n_fit=10):
    """
    Compute dK_norm/du near u=0 for a given spin slice.

    Uses the actual grid points (skipping the u=0 anchor and u=1e-5
    near-anchor), fits a line through the first n_fit real grid points,
    and extrapolates the slope back to u=0.

    Returns the slope (dK/du) at u≈0.
    """
    sub = df_atlas[
        (df_atlas['a'] == a_target) &
        (df_atlas['domain_flag'] == 'ok')   # skip anchor rows
    ].sort_values('u')

    # Further skip any near-zero points (u < 1e-4)
    sub = sub[sub['u'] > 1e-4]

    if len(sub) < 3:
        return np.nan

    u_fit = sub['u'].values[:n_fit]
    K_fit = sub['K_norm'].values[:n_fit]

    # Linear regression through first n_fit points — robust estimate of slope
    coeffs = np.polyfit(u_fit, K_fit, 1)
    return float(coeffs[0])  # slope (dK/du)


def compute_all_slopes(df_atlas):
    """Compute dK/du at u=0 for all spin slices in the atlas."""
    slopes = {}
    for a in sorted(df_atlas['a'].unique()):
        slopes[a] = compute_dK_du_at_u0(df_atlas, a)
    return slopes


# ── Upper limit computation ────────────────────────────────────────────────

def compute_u_upper(K_norm_obj, dK_du, sigma_K_frac, n_sigma=1.0):
    """
    Upper bound on u: u_upper = N * sigma_K_abs / dK_du

    where sigma_K_abs = sigma_K_frac * K_norm_obj (absolute uncertainty).

    Physical meaning: u values larger than u_upper would produce a
    K_norm shift greater than N * sigma_K, inconsistent with the
    current measurement at the Nσ level.
    """
    if np.isnan(dK_du) or dK_du <= 0:
        return np.nan
    sigma_K_abs = sigma_K_frac * K_norm_obj
    return n_sigma * sigma_K_abs / dK_du


# ── Main analysis ──────────────────────────────────────────────────────────

def run_constraint_analysis(df_catalog, df_atlas, output):
    """
    For each catalog object, compute:
    - K_norm (from spin-corrected ISCO)
    - dK/du at u=0 on their spin slice
    - σ_K (assigned from regime)
    - u_upper at 1σ and 2σ
    - Whether this rules out u > u_Hayward_extremal on this spin slice
    """
    # Precompute slopes for all atlas spin slices
    atlas_spins = sorted(df_atlas['a'].unique())
    slopes = compute_all_slopes(df_atlas)

    print(f"Atlas spin slices: {atlas_spins}")
    print(f"dK/du at u=0 by spin:")
    for a, s in slopes.items():
        print(f"  a={a:.2f}: dK/du = {s:.4f}")
    print()

    # Detect catalog columns
    name_col   = next((c for c in ['Name','name'] if c in df_catalog.columns), None)
    spin_col   = next((c for c in ['Spin_a','a_star','Spin'] if c in df_catalog.columns), None)
    k_col      = next((c for c in ['f_ratio','K_obs'] if c in df_catalog.columns), None)
    regime_col = next((c for c in ['Regime','regime','Class','class'] if c in df_catalog.columns), None)
    mass_col   = next((c for c in ['Mass_Msun','M_Msun'] if c in df_catalog.columns), None)

    rows = []
    for _, obj in df_catalog.iterrows():
        name   = str(obj[name_col]) if name_col else 'unknown'
        a_obj  = float(obj[spin_col]) if spin_col and pd.notna(obj[spin_col]) else 0.0
        K_norm = float(obj[k_col])    if k_col   and pd.notna(obj[k_col])    else np.nan
        regime = str(obj[regime_col]) if regime_col else ''
        mass   = float(obj[mass_col]) if mass_col and pd.notna(obj[mass_col]) else np.nan

        if np.isnan(K_norm):
            continue

        # Find nearest spin slice
        a_nearest = min(atlas_spins, key=lambda x: abs(x - a_obj))
        dK_du     = slopes.get(a_nearest, np.nan)

        # Assign σ_K
        sigma_K = SIGMA_K_BY_REGIME.get(regime, DEFAULT_SIGMA_K)

        # Compute upper limits
        u_upper_1s = compute_u_upper(K_norm, dK_du, sigma_K, n_sigma=1.0)
        u_upper_2s = compute_u_upper(K_norm, dK_du, sigma_K, n_sigma=2.0)

        # Get u_extremal for this spin slice from atlas
        sub = df_atlas[df_atlas['a'] == a_nearest]
        u_extremal = sub[sub['domain_flag'] == 'ok']['u'].max() if not sub.empty else np.nan

        # Is the entire model ruled out at 1σ? (u_upper_1s < u that shows any effect)
        # For the upper limit to be meaningful it must be smaller than u_extremal
        constraining = (not np.isnan(u_upper_1s)) and (u_upper_1s < u_extremal)

        rows.append({
            'name':          name,
            'class':         regime,
            'Mass_Msun':     mass,
            'a_obj':         a_obj,
            'a_slice':       a_nearest,
            'K_norm':        round(K_norm, 5),
            'sigma_K_frac':  sigma_K,
            'sigma_K_abs':   round(sigma_K * K_norm, 5),
            'dK_du':         round(dK_du, 4) if not np.isnan(dK_du) else np.nan,
            'u_upper_1sigma': round(u_upper_1s, 5) if not np.isnan(u_upper_1s) else np.nan,
            'u_upper_2sigma': round(u_upper_2s, 5) if not np.isnan(u_upper_2s) else np.nan,
            'u_extremal_slice': round(u_extremal, 5) if not np.isnan(u_extremal) else np.nan,
            'constraining':  constraining,
            'layer':         'A_slope_from_atlas__B_sigma_assigned',
        })

    df_out = pd.DataFrame(rows).sort_values('u_upper_1sigma')
    path = f'{output}_u_constraints.csv'
    df_out.to_csv(path, index=False)
    print(f"  Saved: {path}  ({len(df_out)} objects)")
    return df_out


# ── Summary ────────────────────────────────────────────────────────────────

def print_constraint_summary(df):
    print("\n── Regularization upper limits (Kerr-Hayward) " + "─" * 14)
    print(f"\n  {'Name':22s}  {'a':>5}  {'K_norm':>8}  {'σ_K':>5}  "
          f"{'u_upper(1σ)':>12}  {'u_upper(2σ)':>12}  {'constrain':>10}")
    print("  " + "─" * 82)

    for _, row in df.sort_values('u_upper_1sigma').iterrows():
        constrain_str = "YES" if row['constraining'] else "no"
        u1 = f"{row['u_upper_1sigma']:.4f}" if not np.isnan(row['u_upper_1sigma']) else "—"
        u2 = f"{row['u_upper_2sigma']:.4f}" if not np.isnan(row['u_upper_2sigma']) else "—"
        print(f"  {row['name']:22s}  {row['a_obj']:>5.2f}  {row['K_norm']:>8.4f}  "
              f"{row['sigma_K_frac']:>5.2f}  {u1:>12}  {u2:>12}  {constrain_str:>10}")

    n_constrain = df['constraining'].sum()
    print(f"\n  Objects with u_upper(1σ) < u_extremal: {n_constrain}/{len(df)}")
    print()
    print("── Layer B note " + "─" * 44)
    print("  σ_K values are regime-class estimates, not object-specific posteriors.")
    print("  Tighter constraints follow from precise ISCO frequency measurements.")
    print("  dK/du slopes are Layer A (from atlas). σ_K assignments are Layer B.")
    print("─" * 60)


# ── Figures ────────────────────────────────────────────────────────────────

def make_constraint_figure(df_constraints, df_atlas, output):
    """
    Two-panel figure:
    Left  — u_upper(1σ) and u_upper(2σ) per object, sorted by spin,
             with u_extremal shown as reference line per spin slice.
    Right — dK/du sensitivity vs spin, showing why high-spin objects
             give tighter u constraints per unit K precision.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    # ── Left: u upper limits per object ──────────────────────────────────
    df_v = df_constraints[df_constraints['u_upper_1sigma'].notna()].copy()
    df_v = df_v.sort_values(['a_obj', 'u_upper_1sigma'])
    df_v['idx'] = range(len(df_v))

    # Color by spin
    spins  = df_v['a_obj'].values
    colors = plt.cm.plasma(spins / 1.0)

    ax1.barh(df_v['idx'], df_v['u_upper_2sigma'], color=colors, alpha=0.35,
             label='2σ upper limit')
    ax1.barh(df_v['idx'], df_v['u_upper_1sigma'], color=colors, alpha=0.85,
             label='1σ upper limit')

    # u_extremal reference lines per spin slice
    for a_s in sorted(df_atlas['a'].unique()):
        sub = df_atlas[df_atlas['a'] == a_s]
        u_ext = sub[sub['domain_flag'] == 'ok']['u'].max()
        if np.isfinite(u_ext):
            ax1.axvline(u_ext, color='gray', ls=':', lw=0.7, alpha=0.5)

    # Label notable objects
    notable = ['M87*', 'Sgr A*', 'GRS 1915+105', 'Cygnus X-1', 'NGC 4258',
               'GW150914', 'Gaia BH3', 'Phoenix A']
    for _, row in df_v.iterrows():
        if row['name'] in notable:
            ax1.text(row['u_upper_1sigma'] + 0.002, row['idx'],
                     row['name'], fontsize=6.5, va='center', alpha=0.85)

    sm = plt.cm.ScalarMappable(cmap='plasma', norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax1, label='spin a*', shrink=0.7, pad=0.01)

    ax1.set_yticks([])
    ax1.set_xlabel('Upper limit on u  (Kerr-Hayward regularization)', fontsize=11)
    ax1.set_title('u upper limits per object\n'
                  'Layer A (slope) + Layer B (σ_K assignment)',
                  fontsize=10)
    ax1.legend(fontsize=9, loc='lower right')
    ax1.grid(True, alpha=0.2, axis='x')
    ax1.text(0.02, 0.98, 'Dashed lines = u_extremal per spin slice\n'
             'Objects left of a line: model constrained at that spin',
             transform=ax1.transAxes, fontsize=7.5, va='top', color='#555555',
             bbox=dict(boxstyle='round,pad=0.3', fc='#f5f5f5', ec='#cccccc', lw=0.6))

    # ── Right: dK/du vs spin ──────────────────────────────────────────────
    atlas_spins = sorted(df_atlas['a'].unique())
    from bhcodex_kerr_residual import compute_dK_du_at_u0
    dK_du_vals  = [compute_dK_du_at_u0(df_atlas, a) for a in atlas_spins]

    ax2.plot(atlas_spins, dK_du_vals, 'ko-', ms=8, lw=2, label='dK/du at u=0')

    # Annotate what precision is needed to detect u=0.05
    ax2_twin = ax2.twinx()
    u_detect = 0.05
    sigma_needed = [dK * u_detect / k_n if not np.isnan(dK) else np.nan
                    for dK, k_n in zip(dK_du_vals,
                        [df_constraints[df_constraints['a_slice'] == a]['K_norm'].mean()
                         if len(df_constraints[df_constraints['a_slice'] == a]) > 0
                         else 1.0 for a in atlas_spins])]
    ax2_twin.plot(atlas_spins, [s*100 for s in sigma_needed if not np.isnan(s)],
                  'r--', lw=1.5, alpha=0.7,
                  label=f'% K precision to detect u={u_detect}')
    ax2_twin.set_ylabel(f'σ_K (%) needed to detect u = {u_detect}',
                        color='red', fontsize=10)
    ax2_twin.tick_params(axis='y', labelcolor='red')
    ax2_twin.set_ylim(0, 25)

    ax2.set_xlabel('Spin parameter  a*', fontsize=11)
    ax2.set_ylabel('dK_norm / du  at u=0', fontsize=11)
    ax2.set_title('Sensitivity: how fast K_norm responds to regularization\n'
                  'Higher spin → tighter u constraint per unit K precision',
                  fontsize=10)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    path = f'{output}_u_constraints_figure.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def make_spin_K_figure(df_constraints, df_atlas, output):
    """
    The key overview figure: K_norm vs spin for all catalog objects,
    overlaid on the Kerr-Hayward atlas curves.
    Shows where each object sits in (a, K_norm) space relative to the
    u=0 pure Kerr line and the atlas envelope.
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    # Plot atlas slices as K_norm vs a at fixed u values
    u_levels = [0.0, 0.05, 0.10, 0.20, 0.30]
    colors_u  = ['#2c2c2c', '#185FA5', '#0F6E56', '#854F0B', '#993C1D']

    for u_lev, col in zip(u_levels, colors_u):
        K_at_u = []
        a_vals = []
        for a in sorted(df_atlas['a'].unique()):
            sub = df_atlas[
                (df_atlas['a'] == a) &
                df_atlas['domain_flag'].isin(['ok', 'anchor'])
            ].sort_values('u')
            if sub.empty:
                continue
            # Find K_norm at this u level (interpolate)
            u_arr = sub['u'].values
            K_arr = sub['K_norm'].values
            if u_lev <= u_arr.max():
                idx = np.argmin(np.abs(u_arr - u_lev))
                K_at_u.append(K_arr[idx])
                a_vals.append(a)

        if K_at_u:
            ls = '-' if u_lev == 0 else '--'
            lw = 2.5 if u_lev == 0 else 1.5
            label = f'u = {u_lev:.2f}' + (' (pure Kerr)' if u_lev == 0 else '')
            ax.plot(a_vals, K_at_u, color=col, ls=ls, lw=lw, label=label, zorder=3)

    # Shade region between u=0 and u=u_max for each spin
    a_shade = []
    K_lo    = []
    K_hi    = []
    for a in sorted(df_atlas['a'].unique()):
        sub = df_atlas[
            (df_atlas['a'] == a) &
            df_atlas['domain_flag'].isin(['ok', 'anchor'])
        ].sort_values('u')
        if not sub.empty:
            a_shade.append(a)
            K_lo.append(sub['K_norm'].min())
            K_hi.append(sub['K_norm'].max())
    ax.fill_between(a_shade, K_lo, K_hi, alpha=0.08, color='steelblue',
                    label='Atlas envelope (u = 0 to u_max)')

    # Plot catalog objects
    spins  = df_constraints['a_obj'].values
    K_vals = df_constraints['K_norm'].values
    sc = ax.scatter(spins, K_vals, c=spins, cmap='plasma', vmin=0, vmax=1,
                    s=60, zorder=5, alpha=0.85, edgecolors='k', linewidths=0.4)
    plt.colorbar(sc, ax=ax, label='spin a*', shrink=0.7)

    # Label notable objects
    notable = {
        'M87*': (0.02, 0.05),
        'Sgr A*': (0.02, -0.15),
        'GRS 1915+105': (-0.05, 0.1),
        'Cygnus X-1': (-0.08, -0.15),
        'NGC 4258': (0.02, 0.05),
        'Gaia BH3': (0.02, 0.05),
        'Phoenix A': (-0.08, 0.08),
    }
    for _, row in df_constraints.iterrows():
        if row['name'] in notable:
            dx, dy = notable[row['name']]
            ax.annotate(row['name'],
                        xy=(row['a_obj'], row['K_norm']),
                        xytext=(row['a_obj']+dx, row['K_norm']+dy),
                        fontsize=7.5, arrowprops=dict(arrowstyle='-', lw=0.6),
                        color='#222222')

    ax.set_xlabel('Spin parameter  a*', fontsize=12)
    ax.set_ylabel('K_norm = K(a*, u=0) / K_Schw', fontsize=12)
    ax.set_title('Kerr-Hayward atlas: catalog objects in (spin, K_norm) space\n'
                 'Shaded band = accessible regularization range at each spin  '
                 '[Layer A: atlas  /  Layer B: catalog interpretation]',
                 fontsize=10)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = f'{output}_spin_K_atlas.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── Entry point ────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Kerr-Hayward regularization upper limits from catalog',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--atlas',   required=True,
                   help='Kerr-Hayward atlas CSV from bhcodex_kerr_atlas.py')
    p.add_argument('--catalog', required=True,
                   help='Master catalog CSV')
    p.add_argument('--output',  default='bhcodex_kerr')
    return p.parse_args()


if __name__ == '__main__':
    args      = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 62)
    print("BHCodex — Kerr-Hayward Regularization Constraint Analysis")
    print(f"Atlas  : {args.atlas}")
    print(f"Catalog: {args.catalog}")
    print(f"Output : {args.output}_*")
    print(f"Time   : {timestamp}")
    print("=" * 62)
    print()
    print("Layer A: dK/du slopes from atlas (computed geometry).")
    print("Layer B: σ_K precision estimates (method-class assignments).")
    print()

    df_atlas   = pd.read_csv(args.atlas)
    df_catalog = pd.read_csv(args.catalog)

    print(f"  Atlas  : {len(df_atlas)} rows, "
          f"spins = {sorted(df_atlas['a'].unique())}")
    print(f"  Catalog: {len(df_catalog)} objects")
    print()

    df_constraints = run_constraint_analysis(df_catalog, df_atlas, args.output)

    print()
    print_constraint_summary(df_constraints)

    print()
    print("── Generating figures")
    make_constraint_figure(df_constraints, df_atlas, args.output)
    make_spin_K_figure(df_constraints, df_atlas, args.output)

    print()
    print("── Done ──")
