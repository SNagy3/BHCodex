"""
bhcodex_build_atlas.py
======================
Theory engine for BHCodex v1.0.

Reads from : bhcodex_models.py (all metric definitions)
Writes     : {output}_atlas.csv
             {output}_anomaly_log.csv
             {output}_manifest.csv
             {output}_both_invariants.png
             {output}_fingerprint.png

Usage
-----
    python bhcodex_build_atlas.py --models all --n 400 --output bhcodex_v1

    python bhcodex_build_atlas.py --models hayward,bardeen --n 200 --output test_run

Atlas CSV columns
-----------------
    model, u, u_frac, u_max, r_horizon, r_isco,
    K, K_norm, C_norm,
    n_class, slope_analytic,
    anchor_err_K, anchor_err_C,
    valid_k, valid_c, domain_flag

Anomaly log columns
-------------------
    artifact, row_id, model, issue_type, details, severity

Manifest columns
----------------
    artifact_name, artifact_type, source_stage, ai_generated,
    human_verified, verification_notes, replication_tier, claim_ids

Layer A  — all computed values (K, C_norm, r_horizon, r_isco).
Layer B  — fingerprint interpretation as observational discriminator.
"""

import numpy as np
from scipy.optimize import minimize_scalar, brentq
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
import os
from datetime import datetime, timezone

from bhcodex_models import (
    K_SCHW, C_NORM_FACTOR, MODELS, MODEL_NAMES, get_model
)


# ── Numerical engines ─────────────────────────────────────────────────────

def find_outer_horizon(f, u, r_lo=0.05, r_hi=12.0, n_scan=5000):
    """
    Largest root of f(r, u) = 0 via sign-change bisection then Brent.
    Returns NaN if no horizon found (naked singularity / wormhole regime).
    """
    r_scan = np.linspace(r_lo, r_hi, n_scan)
    fvals  = np.array([f(r, u) for r in r_scan])
    changes = np.where(np.diff(np.sign(fvals)))[0]
    if len(changes) == 0:
        return np.nan
    idx = changes[-1]   # outermost sign change
    try:
        return brentq(lambda r: f(r, u), r_scan[idx], r_scan[idx+1], xtol=1e-13)
    except Exception:
        return np.nan


def find_r_isco(f, fp, u, r_H):
    """
    ISCO via minimum of L²(r) for r > r_H.

    For ds² = -f dt² + dr²/f + r²dΩ²:
        L²(r) = f'(r)·r³ / (2f(r) - r·f'(r))

    dL²/dr = 0 defines the ISCO. Verified: at u=0, returns r=6.000 exactly.

    Returns NaN if the ISCO cannot be located reliably.
    """
    if np.isnan(r_H):
        return np.nan

    def L2(r):
        fv  = f(r, u)
        fpv = fp(r, u)
        denom = 2.0 * fv - r * fpv
        if denom < 1e-12 or fpv < 0:
            return np.inf
        return fpv * r**3 / denom

    r_lo = r_H * 1.002
    r_hi = 14.0
    r_grid = np.linspace(r_lo, r_hi, 4000)
    L2v   = np.array([L2(r) for r in r_grid])
    valid = np.isfinite(L2v) & (L2v > 0)

    if not np.any(valid):
        return np.nan

    r_approx = r_grid[valid][np.argmin(L2v[valid])]
    lo = max(r_lo, r_approx - 0.8)
    hi = min(r_hi, r_approx + 0.8)

    try:
        res = minimize_scalar(L2, bounds=(lo, hi), method='bounded',
                              options={'xatol': 1e-13})
        return res.x
    except Exception:
        return r_approx


def compute_K(fp, u, r_isco):
    """
    K(u) = Ω_ISCO / (2π) at M=1.
    Ω² = f'(r_ISCO) / (2·r_ISCO)  [exact for spherically symmetric metric]
    """
    if np.isnan(r_isco):
        return np.nan
    fpv = fp(r_isco, u)
    if fpv <= 0:
        return np.nan
    return np.sqrt(fpv / (2.0 * r_isco)) / (2.0 * np.pi)


def compute_C_norm(f, u, r_lo=0.01, r_hi=3.5):
    """
    Normalized C_crit(u): minimize x⁴·f(x, u) over the interior (f < 0 there).
    C_norm = sqrt(-min[x⁴·f]) / C_NORM_FACTOR.
    At u=0 (Schwarzschild): C_norm = 1 exactly.
    """
    def to_min(x):
        return x**4 * f(x, u)

    res = minimize_scalar(to_min, bounds=(r_lo, r_hi), method='bounded',
                          options={'xatol': 1e-14})
    max_phi = -res.fun   # max of |x⁴·f| in interior
    if max_phi <= 0:
        return np.nan
    return np.sqrt(max_phi) / C_NORM_FACTOR


# ── Dual Schwarzschild anchor gate ────────────────────────────────────────

def run_anchor_gate(models_to_run, tol=5e-5):
    """
    Both K and C must recover Schwarzschild at u→0 for every model.
    This is Stage 4 of the pipeline. Nothing runs downstream if it fails.

    Returns (all_pass: bool, results: dict)
    """
    print("Dual Schwarzschild anchor gate  (Stage 4)")
    print("─" * 56)

    results   = {}
    all_pass  = True

    for name in models_to_run:
        m   = get_model(name)
        f   = m['f']
        fp  = m['fp']
        u0  = m['u_anchor']

        r_H   = find_outer_horizon(f, u0)
        r_isc = find_r_isco(f, fp, u0, r_H)
        K0    = compute_K(fp, u0, r_isc)
        C0    = compute_C_norm(f, u0)

        k_err = abs(K0 - K_SCHW) / K_SCHW if not np.isnan(K0) else np.inf
        c_err = abs(C0 - 1.0)              if not np.isnan(C0) else np.inf

        k_ok  = k_err < tol
        c_ok  = c_err < tol
        ok    = k_ok and c_ok
        all_pass = all_pass and ok

        results[name] = {
            'K0': K0, 'C0': C0,
            'k_err': k_err, 'c_err': c_err,
            'k_ok': k_ok,   'c_ok': c_ok,
            'pass': ok
        }

        tag = "PASS" if ok else "FAIL"
        print(f"  {name:12s}  "
              f"K(u0)={K0:.8f}  err={k_err:.2e}  {'OK' if k_ok else 'FAIL'}  |  "
              f"C(u0)={C0:.8f}  err={c_err:.2e}  {'OK' if c_ok else 'FAIL'}  "
              f"[{tag}]")

    print()
    if not all_pass:
        print("  ANCHOR GATE FAILED — atlas build aborted.")
        print("  Check metric functions in bhcodex_models.py.")
        print()

    return all_pass, results


# ── Per-row computation ───────────────────────────────────────────────────

def compute_row(name, u, u_max, anchor_res):
    """
    Compute one atlas row for (model, u).
    Returns a dict with all atlas columns plus anomaly flags.
    """
    m  = get_model(name)
    f  = m['f']
    fp = m['fp']

    row = {
        'model':          name,
        'u':              u,
        'u_frac':         u / u_max if u_max > 0 else np.nan,
        'u_max':          u_max,
        'r_horizon':      np.nan,
        'r_isco':         np.nan,
        'K':              np.nan,
        'K_norm':         np.nan,
        'C_norm':         np.nan,
        'n_class':        m['n_class'] if m['n_class'] is not None else -1,
        'slope_analytic': m['slope_analytic'],
        'anchor_err_K':   anchor_res.get('k_err', np.nan),
        'anchor_err_C':   anchor_res.get('c_err', np.nan),
        'valid_k':        False,
        'valid_c':        False,
        'domain_flag':    'ok',
    }

    anomalies = []

    # Horizon
    r_H = find_outer_horizon(f, u)
    if np.isnan(r_H):
        row['domain_flag'] = 'no_horizon'
        anomalies.append(('no_horizon', f'u={u:.5f} produced no outer horizon', 'high'))
        return row, anomalies
    row['r_horizon'] = r_H

    # ISCO
    r_isc = find_r_isco(f, fp, u, r_H)
    if np.isnan(r_isc):
        row['domain_flag'] = 'isco_fail'
        anomalies.append(('isco_fail', f'u={u:.5f} r_H={r_H:.4f}: ISCO not found', 'high'))
        return row, anomalies
    row['r_isco'] = r_isc

    # K
    K = compute_K(fp, u, r_isc)
    if np.isnan(K):
        anomalies.append(('invalid_fp', f'u={u:.5f}: fp(r_ISCO) <= 0', 'medium'))
    else:
        row['K']      = K
        row['K_norm'] = K / K_SCHW
        row['valid_k'] = True

    # C_norm
    C = compute_C_norm(f, u)
    if np.isnan(C):
        anomalies.append(('c_norm_nan', f'u={u:.5f}: interior max-phi <= 0', 'medium'))
    else:
        row['C_norm']  = C
        row['valid_c'] = True

    return row, anomalies


# ── Main scan ─────────────────────────────────────────────────────────────

def build_atlas(models_to_run, n, u_max_frac, output):
    """
    Full atlas build for the specified models.
    Returns (df_atlas, df_anomaly) or (None, None) if anchor gate fails.
    """
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 60)
    print("BHCodex v1.0 — Atlas Builder")
    print(f"Models : {', '.join(m.capitalize() for m in models_to_run)}")
    print(f"n      : {n} points per model")
    print(f"Output : {output}_*")
    print(f"Time   : {timestamp}")
    print("=" * 60)
    print()
    print("Layer A: K and C_norm computed independently from f(r).")
    print("Layer B: fingerprint interpretation — not established here.")
    print()

    # Stage 4 — anchor gate
    all_pass, anchor_results = run_anchor_gate(models_to_run)
    if not all_pass:
        return None, None

    all_rows     = []
    all_anomalies = []
    row_id       = 0

    for name in models_to_run:
        m     = get_model(name)
        u_max = u_max_frac * m['u_extremal']

        print(f"  {m['label']:16s}  u ∈ [0, {u_max:.4f}]  ({n} points)")

        u_grid = np.linspace(m['u_anchor'] if m['u_anchor'] > 0 else 2e-4,
                             u_max, n)

        for u in u_grid:
            row, anomalies = compute_row(name, u, u_max, anchor_results[name])
            row['row_id'] = row_id
            all_rows.append(row)

            for issue_type, details, severity in anomalies:
                all_anomalies.append({
                    'artifact':   f'{output}_atlas.csv',
                    'row_id':     row_id,
                    'model':      name,
                    'issue_type': issue_type,
                    'details':    details,
                    'severity':   severity,
                })

            row_id += 1

    df_atlas   = pd.DataFrame(all_rows)
    df_anomaly = pd.DataFrame(all_anomalies) if all_anomalies else pd.DataFrame(
        columns=['artifact','row_id','model','issue_type','details','severity']
    )

    # Insert synthetic u=0 anchor row per model (explicit Schwarzschild baseline)
    anchor_rows = []
    for name in models_to_run:
        m = get_model(name)
        anchor_rows.append({
            'model': name, 'u': 0.0, 'u_frac': 0.0,
            'u_max': m['u_scan_max'],
            'r_horizon': 2.0, 'r_isco': 6.0,
            'K': K_SCHW, 'K_norm': 1.0, 'C_norm': 1.0,
            'n_class': m['n_class'] if m['n_class'] is not None else -1,
            'slope_analytic': m['slope_analytic'] if not (m['slope_analytic'] != m['slope_analytic']) else float('nan'),
            'anchor_err_K': 0.0, 'anchor_err_C': 0.0,
            'valid_k': True, 'valid_c': True,
            'domain_flag': 'anchor', 'row_id': -1,
        })
    df_anchors = pd.DataFrame(anchor_rows)
    df_atlas   = pd.concat([df_anchors, df_atlas], ignore_index=True)

    # Reorder columns cleanly
    col_order = [
        'model','u','u_frac','u_max','r_horizon','r_isco',
        'K','K_norm','C_norm',
        'n_class','slope_analytic',
        'anchor_err_K','anchor_err_C',
        'valid_k','valid_c','domain_flag','row_id'
    ]
    df_atlas = df_atlas[[c for c in col_order if c in df_atlas.columns]]

    # Write artifacts
    atlas_path   = f'{output}_atlas.csv'
    anomaly_path = f'{output}_anomaly_log.csv'

    df_atlas.to_csv(atlas_path,   index=False)
    df_anomaly.to_csv(anomaly_path, index=False)

    n_valid = df_atlas['valid_k'].sum()
    n_anom  = len(df_anomaly)

    print(f"\n  Atlas rows   : {len(df_atlas)}")
    print(f"  Valid K rows : {n_valid}")
    print(f"  Anomalies    : {n_anom}")
    print(f"  Saved        : {atlas_path}")
    print(f"  Saved        : {anomaly_path}")

    return df_atlas, df_anomaly


# ── Summary stats ─────────────────────────────────────────────────────────

def print_atlas_summary(df):
    print("\n── Layer A results (computed) " + "─" * 30)
    for name in df['model'].unique():
        sub = df[(df['model'] == name) & df['valid_k'] & df['valid_c']]
        if sub.empty:
            print(f"\n  {name}: no valid rows")
            continue
        print(f"\n  {name.capitalize()}")
        print(f"    K_norm  : {sub['K_norm'].min():.6f} – {sub['K_norm'].max():.6f}")
        print(f"    C_norm  : {sub['C_norm'].min():.6f} – {sub['C_norm'].max():.6f}")
        print(f"    r_ISCO  : {sub['r_isco'].min():.4f} – {sub['r_isco'].max():.4f}")
        print(f"    n_class : {int(sub['n_class'].iloc[0]) if sub['n_class'].iloc[0] >= 0 else '∞'}")
        print(f"    slope   : {sub['slope_analytic'].iloc[0]:.4f}")


# ── Figures ───────────────────────────────────────────────────────────────

def make_figures(df, output):
    df_v = df[df['valid_k'] & df['valid_c']].copy()

    # ── Figure 1: Both invariants vs u ────────────────────────────────────
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()

    for name in df_v['model'].unique():
        m   = get_model(name)
        sub = df_v[df_v['model'] == name].sort_values('u')
        ax1.plot(sub['u'], sub['K_norm'],
                 color=m['color'], ls=m['linestyle'], lw=1.8,
                 label=f"K  {m['label']}")
        ax2.plot(sub['u'], sub['C_norm'],
                 color=m['color'], ls='--', lw=1.8, alpha=0.75,
                 label=f"C  {m['label']}")

    from bhcodex_models import U_C_HAYWARD_BARDEEN
    ax1.axvline(U_C_HAYWARD_BARDEEN, color='gray', ls=':', lw=0.9, alpha=0.5)
    ax1.text(U_C_HAYWARD_BARDEEN + 0.005, 0.97, 'u_c (H/B)', fontsize=8,
             color='gray', transform=ax1.get_xaxis_transform())

    ax1.set_xlabel('Deformation parameter  u  (M = 1 units)', fontsize=12)
    ax1.set_ylabel('K(u) / K_Schw   [exterior, BHRuler]', color='steelblue', fontsize=11)
    ax2.set_ylabel('C_crit(u) / C_Schw   [interior, VIG]', color='firebrick', fontsize=11)
    ax1.tick_params(axis='y', labelcolor='steelblue')
    ax2.tick_params(axis='y', labelcolor='firebrick')
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    ax1.legend(l1+l2, la1+la2, loc='lower left', fontsize=9, ncol=2)
    ax1.set_title('BHCodex v1.0 — Both invariants from f(r)\n'
                  '(Layer A: computed  /  Layer B: interpretation)', fontsize=11)
    plt.tight_layout()
    p1 = f'{output}_both_invariants.png'
    plt.savefig(p1, dpi=150); plt.close()
    print(f"  Saved: {p1}")

    # ── Figure 2: Fingerprint diagram ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for name in df_v['model'].unique():
        m   = get_model(name)
        sub = df_v[df_v['model'] == name].sort_values('u')
        ax.plot(sub['K_norm'], sub['C_norm'],
                color=m['color'], ls=m['linestyle'], lw=2.5, label=m['label'])

    ax.plot(1.0, 1.0, 'ko', ms=9, zorder=5, label='Schwarzschild  (u = 0)')

    # Tangent lines from theorem — only for polynomial classes
    dK = 0.012
    for name in df_v['model'].unique():
        m = get_model(name)
        s = m['slope_analytic']
        if m.get('polynomial_slope_applicable', False) and np.isfinite(s):
            ax.plot([1.0, 1.0+dK], [1.0, 1.0+s*dK],
                    color=m['color'], ls='-', lw=0.8, alpha=0.45)

    ax.set_xlabel('K(u) / K_Schw   [exterior ISCO invariant]', fontsize=12)
    ax.set_ylabel('C_crit(u) / C_Schw   [interior growth invariant]', fontsize=12)
    ax.set_title('BHCodex v1.0 — Fingerprint Diagram\n'
                 'Layer A (curves + tangents)  /  Layer B (interpretation)', fontsize=11)
    ax.legend(fontsize=11); ax.grid(True, alpha=0.22)
    ax.text(0.02, 0.04,
            'Faint lines = analytic tangent slopes\n'
            'slope = -4ⁿ/(2n²-n+1)',
            transform=ax.transAxes, fontsize=8.5, color='#555555',
            bbox=dict(boxstyle='round,pad=0.3', fc='#f9f9f9', ec='#cccccc', lw=0.7))
    plt.tight_layout()
    p2 = f'{output}_fingerprint.png'
    plt.savefig(p2, dpi=150); plt.close()
    print(f"  Saved: {p2}")


# ── Manifest ──────────────────────────────────────────────────────────────

def write_manifest(output, models_to_run, n, df_atlas, df_anomaly, timestamp):
    """
    Writes the manifest CSV linking every artifact to its source stage,
    verification status, and replication tier.
    """
    n_valid = int(df_atlas['valid_k'].sum()) if df_atlas is not None else 0
    n_anom  = len(df_anomaly) if df_anomaly is not None else 0

    rows = [
        {
            'artifact_name':      f'{output}_atlas.csv',
            'artifact_type':      'data',
            'source_stage':       'build_atlas',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'{n_valid} valid rows; anchor gate PASS; {n_anom} anomalies logged',
            'replication_tier':   'single_run',
            'claim_ids':          'C-ATLAS-001',
        },
        {
            'artifact_name':      f'{output}_anomaly_log.csv',
            'artifact_type':      'diagnostic',
            'source_stage':       'build_atlas',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'{n_anom} anomalies recorded',
            'replication_tier':   'single_run',
            'claim_ids':          '',
        },
        {
            'artifact_name':      f'{output}_both_invariants.png',
            'artifact_type':      'figure',
            'source_stage':       'build_atlas',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': 'generated from atlas CSV',
            'replication_tier':   'single_run',
            'claim_ids':          'C-ATLAS-001',
        },
        {
            'artifact_name':      f'{output}_fingerprint.png',
            'artifact_type':      'figure',
            'source_stage':       'build_atlas',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': 'generated from atlas CSV; tangents from slope theorem',
            'replication_tier':   'single_run',
            'claim_ids':          'C-ATLAS-001,C-THEOREM-001',
        },
        {
            'artifact_name':      f'{output}_manifest.csv',
            'artifact_type':      'manifest',
            'source_stage':       'build_atlas',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'generated {timestamp}; models={",".join(models_to_run)}; n={n}',
            'replication_tier':   'single_run',
            'claim_ids':          '',
        },
    ]

    df_manifest = pd.DataFrame(rows)
    path = f'{output}_manifest.csv'
    df_manifest.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return df_manifest


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='BHCodex v1.0 — Atlas Builder',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bhcodex_build_atlas.py --models all --n 400 --output bhcodex_v1
  python bhcodex_build_atlas.py --models hayward,bardeen --n 200 --output test
        """
    )
    p.add_argument('--models',      default='all',
                   help='Comma-separated model names or "all"')
    p.add_argument('--n',           type=int,   default=400,
                   help='Grid points per model (default 400)')
    p.add_argument('--u_max_frac',  type=float, default=0.90,
                   help='u_max as fraction of each model extremal limit (default 0.90)')
    p.add_argument('--output',      default='bhcodex_v1',
                   help='Output prefix for all artifacts (default bhcodex_v1)')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    if args.models == 'all':
        models_to_run = MODEL_NAMES
    else:
        models_to_run = [m.strip() for m in args.models.split(',')]
        for m in models_to_run:
            if m not in MODELS:
                raise ValueError(f"Unknown model '{m}'. Available: {MODEL_NAMES}")

    df_atlas, df_anomaly = build_atlas(
        models_to_run, args.n, args.u_max_frac, args.output
    )

    if df_atlas is not None:
        print()
        make_figures(df_atlas, args.output)
        print()
        print_atlas_summary(df_atlas)
        print()
        write_manifest(args.output, models_to_run, args.n,
                       df_atlas, df_anomaly, timestamp)
        print()
        print("── Done. Artifacts ready for bhcodex_compare.py ──")
