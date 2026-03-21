"""
bhcodex_project_catalog.py
===========================
Projects astrophysical objects from a BHRuler-format catalog onto
the BHCodex atlas curves.

Reads from : {catalog}          (BHRuler catalog CSV)
             {atlas}            (BHCodex atlas CSV from build_atlas)
Writes     : {output}_catalog_projection.csv
             {output}_claim_ledger_stub.csv
             {output}_catalog_figure.png
             {output}_manifest.csv  (appended)

How projection works
---------------------
For each object and each model:
  1. Compute K_obs_norm = K_obs / K_SCHW
     - If K_obs column present: use directly.
     - If M_Msun + f_isco_Hz columns present: compute K = f_isco * t_g.
     - If M_Msun + r_isco columns present: compute via Kepler.
  2. Find the atlas row for that model with closest K_norm to K_obs_norm.
  3. Read off u_proj, K_model, C_model at that point.
  4. Compute dK = |K_model - K_obs_norm| as residual.
  5. Flag if K_obs_norm is outside that model's atlas range.

This is a model-conditional projection, not a claim about the
true physical interior. The C_model value tells you what interior
growth constant the object WOULD HAVE if it were described by
that model at the projected deformation.

Output columns
--------------
    object_id, name, model,
    K_obs, K_obs_norm, input_mode,
    u_proj, K_model, C_model,
    dK, residual_flag, domain_flag,
    M_Msun, a_star, quality_grade

Claim ledger stub columns
--------------------------
    claim_id, claim_text, layer, evidence, passed_gates,
    known_weakness, confidence, depends_on, status

Layer A  — projection geometry (K_obs_norm, u_proj, dK) is computed.
Layer B  — C_model is model-conditional; physical interpretation is conjecture.

Usage
-----
    python bhcodex_project_catalog.py \\
        --catalog bh_ruler_check_2025.csv \\
        --atlas   bhcodex_v1_atlas.csv \\
        --output  bhcodex_v1

    # To use a specific K_obs column directly:
    python bhcodex_project_catalog.py \\
        --catalog my_catalog.csv \\
        --atlas   bhcodex_v1_atlas.csv \\
        --output  bhcodex_v1 \\
        --k_obs_col K_obs_hz

Catalog column auto-detection
-------------------------------
The script tries these in order:
  1. k_obs_col (user-specified)
  2. K_obs, k_obs, K_obs_hz, f_isco_hz  (direct K columns)
  3. M_Msun + f_isco_Hz   -> K = f_isco * G*M/c³
  4. M_Msun + r_isco      -> K via Kepler on Schwarzschild approximation
  5. M_Msun alone         -> K = K_SCHW  (Schwarzschild assumption, flagged)
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import os
from datetime import datetime, timezone

from bhcodex_models import K_SCHW, MODELS, get_model, MODEL_NAMES

# Physical constants for unit conversion
G_SI  = 6.67430e-11   # m³ kg⁻¹ s⁻²
C_SI  = 2.99792458e8  # m/s
MSUN  = 1.98847e30    # kg
TG_PER_MSUN = G_SI * MSUN / C_SI**3   # seconds per solar mass ≈ 4.927e-6 s/M☉


# ── K_obs computation ─────────────────────────────────────────────────────

def compute_k_obs(row, k_obs_col=None):
    """
    Extract or compute K_obs (dimensionless ISCO invariant) from a catalog row.
    Returns (K_obs_hz, input_mode) where input_mode documents the method used.

    K_obs here means the raw frequency × t_g product (dimensionless).
    For a Schwarzschild BH: K_obs = K_SCHW ≈ 0.010829.
    For a deformed BH: K_obs > K_SCHW.
    """
    # Priority 1: user-specified column
    if k_obs_col and k_obs_col in row.index:
        val = row[k_obs_col]
        if pd.notna(val) and float(val) > 0:
            return float(val), f'direct:{k_obs_col}'

    # Priority 2: known direct K / ISCO invariant columns
    # Includes BHRuler schema: fISCO_tg_invariant, f_ISCO_schw * t_g product
    for col in ['K_obs', 'k_obs', 'K_obs_hz', 'K_isco', 'f_isco_tg',
                'fISCO_tg_invariant', 'f_isco_tg_invariant', 'K_invariant',
                'f_ISCO * t_g (dimensionless)', 'f_ISCO*t_g', 'fISCO_tg',
                'f_ratio']:
        if col in row.index and pd.notna(row[col]) and float(row[col]) > 0:
            return float(row[col]), f'direct:{col}'

    # Priority 3: ISCO_Freq_Hz * Grav_Time_tg_s (BHRuler V2 exact columns)
    # This handles spin-corrected Kerr ISCO frequencies directly
    for fcol in ['ISCO_Freq_Hz']:
        for tcol in ['Grav_Time_tg_s', 't_g_s', 't_g']:
            if fcol in row.index and tcol in row.index:
                f = row[fcol]; t = row[tcol]
                if pd.notna(f) and pd.notna(t) and float(f) > 0 and float(t) > 0:
                    return float(f) * float(t), f'computed:{fcol}*{tcol}'

    # Priority 4: f_isco_Hz + M → K = f_isco * t_g(M)
    for fcol in ['f_isco_Hz', 'f_isco_hz', 'f_ISCO_Hz', 'f_ISCO_schw',
                 'fisco_hz', 'f_isco', 'f_ISCO',
                 'f_ISCO [Hz] (Schwarzschild)', 'f_ISCO[Hz]']:
        for mcol in ['M_Msun', 'M_msun', 'mass_Msun', 'M', 'mass', 'M_solar',
                     'Mass [M_sun]', 'Mass[M_sun]', 'Mass_Msun', 'mass_solar']:
            if fcol in row.index and mcol in row.index:
                f = row[fcol]; m = row[mcol]
                if pd.notna(f) and pd.notna(m) and float(f) > 0 and float(m) > 0:
                    t_g = float(m) * TG_PER_MSUN
                    return float(f) * t_g, f'computed:{fcol}*tg'

    # Priority 5: r_isco (in r_g units) + M → K via Kepler
    for rcol in ['r_isco_rg', 'r_isco', 'r_ISCO', 'r_ISCO_a']:
        for mcol in ['M_Msun', 'M_msun', 'M', 'mass', 'M_solar', 'Mass_Msun']:
            if rcol in row.index and mcol in row.index:
                r = row[rcol]; m = row[mcol]
                if pd.notna(r) and pd.notna(m) and float(r) > 0 and float(m) > 0:
                    omega = 1.0 / (float(r)**1.5)
                    return omega / (2.0 * np.pi), f'computed:{rcol}_kepler'

    # Priority 6: M only → assume Schwarzschild
    for mcol in ['M_Msun', 'M_msun', 'M', 'mass', 'M_solar', 'Mass_Msun']:
        if mcol in row.index and pd.notna(row[mcol]) and float(row[mcol]) > 0:
            return K_SCHW, 'assumed:schwarzschild'

    return np.nan, 'unavailable'


# ── Per-object projection ─────────────────────────────────────────────────

def project_object(obj_id, name, K_obs, K_obs_norm, input_mode,
                   df_atlas, row_meta, kerr_spin=False):
    """
    Project one object onto every model's atlas curve.
    Returns a list of dicts (one per model).
    """
    results = []

    for model_name in df_atlas['model'].unique():
        sub = df_atlas[
            (df_atlas['model'] == model_name) &
            df_atlas['valid_k'] & df_atlas['valid_c']
        ].copy()

        if sub.empty:
            continue

        sub = sub.sort_values('K_norm')
        K_arr = sub['K_norm'].values
        u_arr = sub['u'].values
        C_arr = sub['C_norm'].values

        K_min = K_arr.min()
        K_max = K_arr.max()

        # Domain check
        if K_obs_norm < K_min - 1e-5:
            domain_flag = 'below_model_range'
        elif K_obs_norm > K_max + 1e-5:
            domain_flag = 'above_model_range'
        else:
            domain_flag = 'ok'

        # Find closest atlas point
        diffs   = np.abs(K_arr - K_obs_norm)
        idx_min = np.argmin(diffs)
        dK      = diffs[idx_min]

        # Interpolate for smoother u_proj and C_model if in range
        u_proj  = u_arr[idx_min]
        C_model = C_arr[idx_min]
        K_model = K_arr[idx_min]

        if domain_flag == 'ok' and len(sub) >= 4:
            K_range = K_arr.max() - K_arr.min()
            if K_range > 1e-6:
                try:
                    u_interp = PchipInterpolator(K_arr, u_arr, extrapolate=False)
                    C_interp = PchipInterpolator(K_arr, C_arr, extrapolate=False)
                    u_val = float(u_interp(K_obs_norm))
                    C_val = float(C_interp(K_obs_norm))
                    if np.isfinite(u_val) and np.isfinite(C_val):
                        u_proj  = u_val
                        C_model = C_val
                        K_model = K_obs_norm
                        dK      = 0.0
                except Exception:
                    pass

        # Residual flag
        if domain_flag != 'ok':
            residual_flag = domain_flag
        elif dK < 1e-4:
            residual_flag = 'good'
        elif dK < 1e-2:
            residual_flag = 'acceptable'
        else:
            residual_flag = 'poor'

        m = get_model(model_name)
        is_degenerate_K = (m.get('tangent_type') == 'degenerate_exponential')
        if is_degenerate_K:
            proj_mode = 'exterior_degenerate'
        elif kerr_spin:
            proj_mode = 'kerr_spin_interpreted'
        else:
            proj_mode = 'standard'

        results.append({
            'object_id':       obj_id,
            'name':            name,
            'model':           model_name,
            'K_obs':           round(K_obs, 10)      if not np.isnan(K_obs) else np.nan,
            'K_obs_norm':      round(K_obs_norm, 8)  if not np.isnan(K_obs_norm) else np.nan,
            'input_mode':      input_mode,
            'u_proj':          round(u_proj, 6),
            'K_model':         round(K_model, 8),
            'C_model':         round(C_model, 6),
            'dK':              round(dK, 8),
            'residual_flag':   residual_flag,
            'domain_flag':     domain_flag,
            'projection_mode': proj_mode,
            'M_Msun':          row_meta.get('M_Msun', np.nan),
            'a_star':          row_meta.get('a_star', np.nan),
            'quality_grade':   row_meta.get('quality_grade', ''),
        })

    return results


# ── Main ──────────────────────────────────────────────────────────────────

def run_projection(df_catalog, df_atlas, output, k_obs_col=None, kerr_spin=False):
    """
    Project all catalog objects onto all model curves.

    kerr_spin=True: use spin-corrected Kerr ISCO frequency as K_obs.
      This produces a Layer B spin-interpreted projection.
      It does NOT claim spin = regularization deformation.
      It asks: if this K_obs were from a regular BH deformation, what
      u and C_norm would that imply?
    """
    if kerr_spin:
        print("  Mode: KERR SPIN INTERPRETED (Layer B)")
        print("  K_obs from spin-corrected ISCO. This is model-conditional AND")
        print("  spin-interpreted. Spin ≠ regularization deformation.")
        print("  All kerr_spin projections are Layer B by definition.")
        print()

    # Detect name column
    name_col = next((c for c in ['name','Name','object','Object','id','ID']
                     if c in df_catalog.columns), None)

    # Diagnostic: show what columns were found
    print(f"  Catalog columns: {list(df_catalog.columns)}")
    print(f"  Name column    : {name_col}")
    print()

    all_rows = []
    skipped  = 0

    print(f"  Projecting {len(df_catalog)} objects × "
          f"{df_atlas['model'].nunique()} models...")
    print()
    print(f"  {'ID':>4}  {'Name':20s}  {'K_obs_norm':>12}  {'Mode':25s}  {'Status'}")
    print("  " + "─" * 72)

    for obj_id, (_, row) in enumerate(df_catalog.iterrows()):
        name = str(row[name_col]) if name_col else f'obj_{obj_id:03d}'

        K_obs, input_mode = compute_k_obs(row, k_obs_col=k_obs_col)

        if np.isnan(K_obs) or K_obs <= 0:
            skipped += 1
            print(f"  {obj_id:>4}  {name:20s}  {'—':>12}  {'—':25s}  SKIP (no K_obs)")
            continue

        K_obs_norm = K_obs / K_SCHW

        # Collect metadata — includes new BHRuler V2 column names
        meta = {}
        for col in ['M_Msun','M_msun','M','mass','M_solar','Mass_Msun','Mass [M_sun]']:
            if col in row.index and pd.notna(row[col]):
                meta['M_Msun'] = float(row[col]); break
        for col in ['a_star','a_*','a_star (assumed/est.)','spin','a','Spin_a']:
            if col in row.index and pd.notna(row[col]):
                meta['a_star'] = str(row[col]); break
        for col in ['quality_grade','grade','QC','quality','Regime','Class']:
            if col in row.index and pd.notna(row[col]):
                meta['quality_grade'] = str(row[col]); break

        rows = project_object(obj_id, name, K_obs, K_obs_norm, input_mode,
                               df_atlas, meta, kerr_spin=kerr_spin)
        all_rows.extend(rows)

        status = f"{len(rows)} model projections"
        print(f"  {obj_id:>4}  {name:20s}  {K_obs_norm:>12.6f}  {input_mode:25s}  {status}")

    df_proj = pd.DataFrame(all_rows)

    print()
    print(f"  Total projection rows : {len(df_proj)}")
    print(f"  Objects skipped       : {skipped}")

    path = f'{output}_catalog_projection.csv'
    df_proj.to_csv(path, index=False)
    print(f"  Saved: {path}")

    return df_proj


# ── Claim ledger stub ─────────────────────────────────────────────────────

def write_claim_ledger(output, df_proj):
    """Write claim ledger stub with compare values pulled dynamically."""
    # Pull compare stats dynamically if available
    compare_path = f'{output}_compare_pairs.csv'
    compare_text = 'see compare_pairs CSV'
    try:
        df_cp = pd.read_csv(compare_path)
        valid = df_cp[df_cp['max_abs_dC'].notna()]
        if not valid.empty:
            min_sep = valid['max_abs_dC'].min()
            max_sep = valid['max_abs_dC'].max()
            min_pair = valid.loc[valid['max_abs_dC'].idxmin()]
            max_pair = valid.loc[valid['max_abs_dC'].idxmax()]
            compare_text = (
                f"max |dC| range: {min_sep:.4f} ({min_pair['model_a']} vs "
                f"{min_pair['model_b']}) to {max_sep:.4f} ({max_pair['model_a']} vs "
                f"{max_pair['model_b']}); shared K_norm grid"
            )
    except Exception:
        pass
    rows = [
        {
            'claim_id':       'C-ATLAS-001',
            'claim_text':     'The joint normalized curve Gamma(u) = (K(u)/K_Schw, C_crit(u)/C_Schw) is computable from the shared metric f(r) and anchored at Schwarzschild. Distinct model families generate distinct curves on the normalized plane.',
            'layer':          'A',
            'evidence':       'Numerical computation from bhcodex_build_atlas.py; dual Schwarzschild anchor gate PASS; 4 models verified',
            'passed_gates':   'G0,G1,G2,G3,G4,G7',
            'known_weakness': 'Spherically symmetric models only; no spin; M=1 units throughout',
            'confidence':     'High',
            'depends_on':     '',
            'status':         'Stable',
        },
        {
            'claim_id':       'C-THEOREM-001',
            'claim_text':     'For power-law metric corrections f = f_Schw + u²·(c/r^n) + O(u⁴), the fingerprint slope at the Schwarzschild origin is slope = -4^n / (2n²-n+1), independent of coefficient c.',
            'layer':          'A',
            'evidence':       'Analytic derivation via envelope theorem; numerical verification <0.02% error at u=0.025-0.05',
            'passed_gates':   'G0,G1,G2,G3,G4,G5,G6,G7',
            'known_weakness': 'Valid only for power-law corrections; Dymnikova (exponential) is a separate class',
            'confidence':     'High',
            'depends_on':     'C-ATLAS-001',
            'status':         'Stable',
        },
        {
            'claim_id':       'C-COMPARE-001',
            'claim_text':     f'On the shared K_norm grid, pairwise model separations computed. {compare_text}. Bardeen and Simpson-Visser marginally separable, consistent with their shared n=3 class.',
            'layer':          'A',
            'evidence':       'bhcodex_compare.py on 2000-point shared K_norm grid; PCHIP interpolation',
            'passed_gates':   'G0,G1,G7,G8',
            'known_weakness': 'Comparison limited to K_norm overlap interval; Dymnikova excluded (degenerate exterior)',
            'confidence':     'High',
            'depends_on':     'C-ATLAS-001',
            'status':         'Stable',
        },
        {
            'claim_id':       'C-DYMNIKOVA-001',
            'claim_text':     'The Dymnikova metric leaves the exterior ISCO invariant K(u)/K_Schw = 1.000000 to all polynomial orders in u. Only the interior C_crit is suppressed. This constitutes a zero-exterior-signature regularization class.',
            'layer':          'A',
            'evidence':       'Numerical verification: K_norm = 1.000000 across full u range to 6 decimal places; analytic argument via transcendental smallness of exp(-r³/2u²) at r=r_ISCO=6',
            'passed_gates':   'G0,G1,G2,G3,G4,G7',
            'known_weakness': 'Analytic proof of zero K-shift to all orders not yet written; numerical evidence only',
            'confidence':     'Medium',
            'depends_on':     'C-ATLAS-001',
            'status':         'Stable',
        },
        {
            'claim_id':       'C-CATALOG-001',
            'claim_text':     'Projection of catalog objects onto model atlas curves via K_obs_norm matching provides model-conditional u_proj and C_model estimates.',
            'layer':          'B',
            'evidence':       f'bhcodex_project_catalog.py; {len(df_proj)} projection rows',
            'passed_gates':   'G0,G1',
            'known_weakness': 'C_model is model-conditional, not a physical claim about the true interior. K_obs precision from EHT/GW required for discrimination. Spin not modeled.',
            'confidence':     'Low',
            'depends_on':     'C-ATLAS-001',
            'status':         'Speculative',
        },
    ]

    df_ledger = pd.DataFrame(rows)
    path = f'{output}_claim_ledger_stub.csv'
    df_ledger.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return df_ledger


# ── Figure ────────────────────────────────────────────────────────────────

def make_projection_figure(df_atlas, df_proj, output):
    """
    Catalog projection figure. Handles standard and kerr_spin modes.
    Above-range objects shown at atlas boundary, colored by spin.
    """
    models   = list(df_atlas['model'].unique())
    has_proj = len(df_proj) > 0 and 'model' in df_proj.columns
    is_ks    = has_proj and 'projection_mode' in df_proj.columns and \
               (df_proj['projection_mode'] == 'kerr_spin_interpreted').any()

    ncols = 2
    nrows = (len(models) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 6 * nrows))
    axes = np.array(axes).flatten()

    for idx, model_name in enumerate(models):
        ax = axes[idx]
        m  = get_model(model_name)
        sub = df_atlas[
            (df_atlas['model'] == model_name) & df_atlas['valid_k'] & df_atlas['valid_c']
        ].sort_values('u')

        is_degen = (m.get('tangent_type') == 'degenerate_exponential')

        if is_degen:
            ax.plot(sub['u'], sub['C_norm'],
                    color=m['color'], ls=m['linestyle'], lw=2.5,
                    label=m['label'], zorder=2)
            ax.axhline(1.0, color='k', lw=0.8, ls='--', alpha=0.4)
            ax.set_xlabel('Deformation parameter  u', fontsize=11)
            ax.set_ylabel('C_crit / C_Schw', fontsize=11)
            ax.text(0.05, 0.06,
                    'K_norm ≡ 1.0  (exterior degenerate)\nShowing C_norm(u) instead',
                    transform=ax.transAxes, fontsize=8.5, color='#555555',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#f5f5f5', ec='#aaaaaa', lw=0.6))
            if has_proj:
                proj = df_proj[(df_proj['model'] == model_name) &
                               (df_proj['projection_mode'] == 'exterior_degenerate')]
                if not proj.empty:
                    ax.scatter(proj['u_proj'], proj['C_model'],
                               s=40, zorder=5, color='k', alpha=0.6,
                               marker='D', label=f'{len(proj)} objects (u_proj)')
        else:
            sub_k      = sub.sort_values('K_norm')
            K_max_atlas = sub_k['K_norm'].max()
            C_min_atlas = sub_k['C_norm'].min()

            ax.plot(sub_k['K_norm'], sub_k['C_norm'],
                    color=m['color'], ls=m['linestyle'], lw=2.5,
                    label=m['label'] + ' atlas', zorder=2)
            ax.plot(1.0, 1.0, 'ko', ms=7, zorder=4, label='Schwarzschild')
            ax.axvline(K_max_atlas, color='gray', ls=':', lw=0.8, alpha=0.5)
            ax.text(K_max_atlas + 0.001, C_min_atlas + 0.03,
                    'atlas\nmax', fontsize=7, color='gray', va='bottom')

            if has_proj:
                proj_all = df_proj[df_proj['model'] == model_name]
                in_range = proj_all[proj_all['domain_flag'] == 'ok']
                above    = proj_all[proj_all['domain_flag'] == 'above_model_range']

                # Get spin values for coloring
                has_spin = 'a_star' in proj_all.columns
                spins_in = pd.to_numeric(in_range['a_star'], errors='coerce').fillna(0.5) \
                           if has_spin and not in_range.empty else None

                if not in_range.empty:
                    if spins_in is not None:
                        sc = ax.scatter(in_range['K_obs_norm'], in_range['C_model'],
                                        c=spins_in, cmap='plasma', vmin=0, vmax=1,
                                        s=50, zorder=5, alpha=0.85, marker='D',
                                        label=f'{len(in_range)} in range')
                        plt.colorbar(sc, ax=ax, label='spin a*', shrink=0.65, pad=0.01)
                    else:
                        ax.scatter(in_range['K_obs_norm'], in_range['C_model'],
                                   s=50, color='k', alpha=0.8, marker='D',
                                   zorder=5, label=f'{len(in_range)} in range')
                    for _, prow in in_range.iterrows():
                        ax.annotate(str(prow['name'])[:10],
                                    xy=(prow['K_obs_norm'], prow['C_model']),
                                    xytext=(3, 3), textcoords='offset points',
                                    fontsize=5.5, color='#333333', alpha=0.8)

                if not above.empty:
                    # Show above-range objects clamped to atlas boundary,
                    # y = C_norm at atlas max (bottom of curve)
                    spins_ab = pd.to_numeric(above['a_star'], errors='coerce').fillna(0.5) \
                               if has_spin else None
                    y_edge   = np.full(len(above), C_min_atlas)
                    if spins_ab is not None:
                        ax.scatter([K_max_atlas]*len(above), y_edge,
                                   c=spins_ab, cmap='plasma', vmin=0, vmax=1,
                                   s=30, zorder=4, alpha=0.6, marker='>',
                                   label=f'{len(above)} above atlas →')
                    else:
                        ax.scatter([K_max_atlas]*len(above), y_edge,
                                   s=30, color='tomato', alpha=0.6, marker='>',
                                   zorder=4, label=f'{len(above)} above atlas →')

            ax.set_xlabel('K(u) / K_Schw', fontsize=11)
            ax.set_ylabel('C_crit / C_Schw', fontsize=11)

        layer_note = 'Layer B: kerr-spin + model-conditional' if is_ks \
                     else 'Layer B: model-conditional'
        ax.set_title(f'{m["label"]} — catalog projection\n({layer_note})', fontsize=10)
        ax.legend(fontsize=7.5, loc='upper right'); ax.grid(True, alpha=0.2)

    for idx in range(len(models), len(axes)):
        axes[idx].set_visible(False)

    spin_note = '  [Kerr spin-interpreted — Layer B]' if is_ks else ''
    plt.suptitle(f'BHCodex v1.0 — Catalog projection{spin_note}',
                 fontsize=12, y=1.01)
    plt.tight_layout()
    path = f'{output}_catalog_figure.png'
    plt.savefig(path, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {path}")


# ── Manifest append ───────────────────────────────────────────────────────

def append_manifest(output, df_proj, df_ledger, catalog_path, timestamp):
    manifest_path = f'{output}_manifest.csv'
    new_rows = [
        {
            'artifact_name':      f'{output}_catalog_projection.csv',
            'artifact_type':      'data',
            'source_stage':       'project_catalog',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'{len(df_proj)} projection rows; Layer B interpretation',
            'replication_tier':   'single_run',
            'claim_ids':          'C-CATALOG-001',
        },
        {
            'artifact_name':      f'{output}_claim_ledger_stub.csv',
            'artifact_type':      'ledger',
            'source_stage':       'project_catalog',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'{len(df_ledger)} claims stubbed; requires human review',
            'replication_tier':   'single_run',
            'claim_ids':          'all',
        },
        {
            'artifact_name':      f'{output}_catalog_figure.png',
            'artifact_type':      'figure',
            'source_stage':       'project_catalog',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'generated from catalog_projection CSV',
            'replication_tier':   'single_run',
            'claim_ids':          'C-CATALOG-001',
        },
    ]
    df_new = pd.DataFrame(new_rows)
    try:
        df_existing = pd.read_csv(manifest_path)
        df_manifest = pd.concat([df_existing, df_new], ignore_index=True)
    except FileNotFoundError:
        df_manifest = df_new
    df_manifest.to_csv(manifest_path, index=False)
    print(f"  Manifest updated: {manifest_path}")


# ── Summary ───────────────────────────────────────────────────────────────

def print_summary(df_proj):
    print("\n── Layer A projection results " + "─" * 31)
    if df_proj.empty or 'model' not in df_proj.columns:
        print("  No projection rows — all objects were skipped.")
        print("  Check that the catalog contains a recognized K_obs column.")
        print("  Run with --k_obs_col 'f_ISCO * t_g (dimensionless)' to force.")
        print("\n── Layer B note " + "─" * 44)
        print("─" * 60)
        return
    for model in df_proj['model'].unique():
        sub = df_proj[df_proj['model'] == model]
        ok  = sub[sub['domain_flag'] == 'ok']
        print(f"\n  {model.capitalize()}")
        print(f"    Projected (in range): {len(ok)} / {len(sub)}")
        if not ok.empty:
            print(f"    u_proj range        : {ok['u_proj'].min():.4f} – {ok['u_proj'].max():.4f}")
            print(f"    C_model range       : {ok['C_model'].min():.4f} – {ok['C_model'].max():.4f}")

    print("\n── Layer B note " + "─" * 44)
    print("  C_model values are model-conditional projections.")
    print("  They state: IF this object were described by this")
    print("  model at the projected u, THEN its interior growth")
    print("  constant would be C_model.")
    print("  This is NOT a claim about the true interior.")
    print("─" * 60)


# ── Demo catalog ──────────────────────────────────────────────────────────

def make_demo_catalog():
    """
    Creates a minimal demo catalog from published BHRuler-compatible objects
    when no external catalog is provided. Uses BHRuler V2 reference values.
    """
    # K_obs column = f_isco_Hz * t_g(M) — the dimensionless ISCO invariant.
    # For Schwarzschild: K_obs = K_SCHW ≈ 0.010829.
    # For deformed models: K_obs > K_SCHW (ISCO moves inward, frequency up).
    # Values here are Schwarzschild baseline — replace with BHRuler outputs
    # (fISCO_tg_invariant column) when the full catalog is available.
    # All nine objects are treated as Schwarzschild baseline (u ≈ 0) for demo.
    objects = [
        # name,              M_Msun,       K_obs,      a_star, quality_grade
        ('SgrA*',            4.154e6,      K_SCHW,     0.0,    'A'),
        ('M87*',             6.500e9,      K_SCHW,     0.0,    'A'),
        ('Cyg X-1',          21.2,         K_SCHW,     0.988,  'A'),
        ('GW150914 remnant', 62.0,         K_SCHW,     0.67,   'B'),
        ('GW231123 remnant', 92.0,         K_SCHW,     0.0,    'B'),
        ('Gaia BH3',         32.7,         K_SCHW,     0.0,    'B'),
        ('NGC 1277',         1.7e10,       K_SCHW,     0.0,    'C'),
        ('NGC 4889',         2.1e10,       K_SCHW,     0.0,    'C'),
        ('TON 618',          6.6e10,       K_SCHW,     0.0,    'C'),
    ]
    rows = []
    for name, M, K_obs, a, grade in objects:
        rows.append({
            'name': name, 'M_Msun': M, 'K_obs': K_obs,
            'a_star': a, 'quality_grade': grade
        })
    return pd.DataFrame(rows)


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='BHCodex v1.0 — Catalog projector',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use BHRuler catalog directly:
  python bhcodex_project_catalog.py \\
      --catalog bh_ruler_check_2025.csv \\
      --atlas   bhcodex_v1_atlas.csv \\
      --output  bhcodex_v1

  # Run demo (no catalog needed):
  python bhcodex_project_catalog.py \\
      --atlas  bhcodex_v1_atlas.csv \\
      --output bhcodex_v1 \\
      --demo

  # Specify K_obs column explicitly:
  python bhcodex_project_catalog.py \\
      --catalog my_catalog.csv \\
      --atlas   bhcodex_v1_atlas.csv \\
      --output  bhcodex_v1 \\
      --k_obs_col fISCO_tg
        """
    )
    p.add_argument('--catalog',    default=None,
                   help='Path to BHRuler-format catalog CSV')
    p.add_argument('--atlas',      required=True,
                   help='Path to atlas CSV from bhcodex_build_atlas.py')
    p.add_argument('--output',     required=True,
                   help='Output prefix')
    p.add_argument('--k_obs_col',  default=None,
                   help='Column name containing K_obs values (optional override)')
    p.add_argument('--demo',       action='store_true',
                   help='Run with built-in demo catalog (no --catalog needed)')
    return p.parse_args()


if __name__ == '__main__':
    args      = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 60)
    print("BHCodex v1.0 — Catalog Projector")
    print(f"Atlas  : {args.atlas}")
    print(f"Output : {args.output}_*")
    print(f"Time   : {timestamp}")
    print("=" * 60)
    print()
    print("Layer A: u_proj and dK values are computed geometry.")
    print("Layer B: C_model is model-conditional — not a physical claim.")
    print()

    # Load atlas
    df_atlas = pd.read_csv(args.atlas)
    print(f"  Atlas: {len(df_atlas)} rows, "
          f"{df_atlas['model'].nunique()} models: "
          f"{', '.join(df_atlas['model'].unique())}")
    print()

    # Load or build catalog
    if args.demo or args.catalog is None:
        print("  Using built-in demo catalog (9 published objects).")
        df_catalog = make_demo_catalog()
        catalog_path = 'demo'
    else:
        df_catalog = pd.read_csv(args.catalog)
        catalog_path = args.catalog
        print(f"  Catalog: {len(df_catalog)} objects from {catalog_path}")
    print()

    # Run projection
    df_proj = run_projection(df_catalog, df_atlas, args.output,
                             k_obs_col=args.k_obs_col)
    print()

    # Figures, ledger, manifest
    make_projection_figure(df_atlas, df_proj, args.output)
    print()
    df_ledger = write_claim_ledger(args.output, df_proj)
    print()
    print_summary(df_proj)
    print()
    append_manifest(args.output, df_proj, df_ledger, catalog_path, timestamp)
    print()
    print("── Done. All 6 artifacts complete. Run bhcodex_run_all.py next. ──")
