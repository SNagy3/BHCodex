"""
bhcodex_compare.py
==================
Cross-model comparator for BHCodex v1.0.

Reads from : {output}_atlas.csv  (produced by bhcodex_build_atlas.py)
Writes     : {output}_compare_pairs.csv
             {output}_compare_figure.png
             {output}_manifest.csv  (appended)

The core fix over the old bridge script
----------------------------------------
The previous L2 comparison matched models index-by-index in u.
That is meaningless: Hayward at u=0.5 and Bardeen at u=0.5 are not
the same physical deformation state.

This module compares on a SHARED K_norm grid instead:
  - For each model, interpolate C_norm as a function of K_norm.
  - For each pair, find the overlap interval in K_norm.
  - On that interval, compute delta_C(K) = C_i(K) - C_j(K).
  - Report max |delta_C|, RMS delta_C, overlap bounds, K at max.

This is the correct physical comparison because K_norm is the
observable-adjacent quantity (linked to ISCO frequency), so
"same K_norm" means "same exterior deformation state."

Compare pairs CSV columns
--------------------------
    model_a, model_b,
    K_min_overlap, K_max_overlap, n_overlap_points,
    max_abs_dC, rms_dC, K_at_max_dC, C_a_at_max, C_b_at_max,
    interpretation_flag

Layer A  — all delta_C values are computed geometric facts.
Layer B  — observational discrimination pending K_obs precision.

Usage
-----
    python bhcodex_compare.py --atlas bhcodex_v1_atlas.csv --output bhcodex_v1
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from datetime import datetime, timezone

from bhcodex_models import MODELS, get_model, K_SCHW


# ── Interpolators ─────────────────────────────────────────────────────────

def build_interpolator(df_model):
    """
    Build a monotone cubic interpolator C_norm(K_norm) for one model.

    K_norm must be monotonically increasing along the model's deformation
    path. If it is not (e.g. Dymnikova, which is flat at 1.0), we flag it
    and return None.

    Returns (interp_fn, K_min, K_max) or (None, None, None) if degenerate.
    """
    sub = df_model[df_model['valid_k'] & df_model['valid_c']].copy()
    sub = sub.sort_values('K_norm').drop_duplicates('K_norm')

    if len(sub) < 4:
        return None, None, None

    K = sub['K_norm'].values
    C = sub['C_norm'].values

    K_range = K.max() - K.min()
    if K_range < 1e-6:
        # Degenerate: K_norm is flat (Dymnikova case)
        return None, K.min(), K.max()

    interp = PchipInterpolator(K, C, extrapolate=False)
    return interp, K.min(), K.max()


# ── Pairwise comparison ───────────────────────────────────────────────────

def compare_pair(name_a, name_b, df, n_grid=2000):
    """
    Compare two models on their shared K_norm overlap interval.

    Returns a dict with all compare_pairs columns, or None if no overlap
    or one model is degenerate (flat K_norm).
    """
    df_a = df[df['model'] == name_a]
    df_b = df[df['model'] == name_b]

    interp_a, Ka_min, Ka_max = build_interpolator(df_a)
    interp_b, Kb_min, Kb_max = build_interpolator(df_b)

    label_a = get_model(name_a)['label']
    label_b = get_model(name_b)['label']

    # Degenerate case: one or both models have flat K_norm (Dymnikova)
    if interp_a is None or interp_b is None:
        flat = name_a if interp_a is None else name_b
        return {
            'model_a':          name_a,
            'model_b':          name_b,
            'K_min_overlap':    np.nan,
            'K_max_overlap':    np.nan,
            'n_overlap_points': 0,
            'max_abs_dC':       np.nan,
            'rms_dC':           np.nan,
            'K_at_max_dC':      np.nan,
            'C_a_at_max':       np.nan,
            'C_b_at_max':       np.nan,
            'interpretation_flag': f'{flat}_degenerate_K_norm',
        }

    # Overlap interval
    K_lo = max(Ka_min, Kb_min)
    K_hi = min(Ka_max, Kb_max)

    if K_lo >= K_hi:
        return {
            'model_a':          name_a,
            'model_b':          name_b,
            'K_min_overlap':    np.nan,
            'K_max_overlap':    np.nan,
            'n_overlap_points': 0,
            'max_abs_dC':       np.nan,
            'rms_dC':           np.nan,
            'K_at_max_dC':      np.nan,
            'C_a_at_max':       np.nan,
            'C_b_at_max':       np.nan,
            'interpretation_flag': 'no_K_overlap',
        }

    K_grid = np.linspace(K_lo, K_hi, n_grid)
    Ca     = interp_a(K_grid)
    Cb     = interp_b(K_grid)
    dC     = Ca - Cb
    abs_dC = np.abs(dC)

    idx_max       = np.argmax(abs_dC)
    max_abs_dC    = abs_dC[idx_max]
    rms_dC        = np.sqrt(np.mean(dC**2))
    K_at_max      = K_grid[idx_max]
    C_a_at_max    = Ca[idx_max]
    C_b_at_max    = Cb[idx_max]

    # Interpretation flag
    if max_abs_dC < 0.01:
        flag = 'indistinguishable_on_K_grid'
    elif max_abs_dC < 0.05:
        flag = 'marginally_separable'
    else:
        flag = 'clearly_separable'

    return {
        'model_a':          name_a,
        'model_b':          name_b,
        'K_min_overlap':    round(K_lo, 8),
        'K_max_overlap':    round(K_hi, 8),
        'n_overlap_points': n_grid,
        'max_abs_dC':       round(max_abs_dC, 8),
        'rms_dC':           round(rms_dC, 8),
        'K_at_max_dC':      round(K_at_max, 8),
        'C_a_at_max':       round(C_a_at_max, 8),
        'C_b_at_max':       round(C_b_at_max, 8),
        'interpretation_flag': flag,
    }


# ── Run all pairs ─────────────────────────────────────────────────────────

def run_comparisons(df, output, n_grid=2000):
    """
    Run all pairwise comparisons on the shared K_norm grid.
    Prints a summary table and writes the compare_pairs CSV.
    """
    models_present = list(df['model'].unique())
    pairs          = []

    print("Cross-model comparison  (shared K_norm grid)")
    print("─" * 66)
    print(f"  {'Pair':32s}  {'Overlap K':>14}  {'max|dC|':>9}  {'RMS dC':>9}  {'Flag'}")
    print("  " + "─" * 62)

    for i in range(len(models_present)):
        for j in range(i+1, len(models_present)):
            a = models_present[i]
            b = models_present[j]
            result = compare_pair(a, b, df, n_grid=n_grid)
            pairs.append(result)

            la = get_model(a)['label']
            lb = get_model(b)['label']
            pair_str = f"{la} vs {lb}"

            if np.isnan(result['max_abs_dC']):
                print(f"  {pair_str:32s}  {'—':>14}  {'—':>9}  {'—':>9}  {result['interpretation_flag']}")
            else:
                overlap_str = f"[{result['K_min_overlap']:.4f}, {result['K_max_overlap']:.4f}]"
                print(f"  {pair_str:32s}  {overlap_str:>14}  "
                      f"{result['max_abs_dC']:>9.5f}  {result['rms_dC']:>9.5f}  "
                      f"{result['interpretation_flag']}")

    df_pairs = pd.DataFrame(pairs)
    path = f'{output}_compare_pairs.csv'
    df_pairs.to_csv(path, index=False)
    print(f"\n  Saved: {path}")
    return df_pairs


# ── Figure ─────────────────────────────────────────────────────────────────

def make_compare_figure(df, df_pairs, output, n_grid=2000):
    """
    Two-panel figure:
      Left  — fingerprint diagram with shared-K_norm comparison grid lines
      Right — delta_C(K) for each pair on their overlap interval
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))

    # ── Left: fingerprint with interpolated comparison ────────────────────
    models_present = list(df['model'].unique())
    interps = {}

    for name in models_present:
        m   = get_model(name)
        sub = df[(df['model'] == name) & df['valid_k'] & df['valid_c']].sort_values('K_norm')
        ax1.plot(sub['K_norm'], sub['C_norm'],
                 color=m['color'], ls=m['linestyle'], lw=2.5, label=m['label'])
        interp, K_lo, K_hi = build_interpolator(sub)
        interps[name] = (interp, K_lo, K_hi)

    ax1.plot(1.0, 1.0, 'ko', ms=9, zorder=5, label='Schwarzschild')
    ax1.set_xlabel('K(u) / K_Schw', fontsize=12)
    ax1.set_ylabel('C_crit(u) / C_Schw', fontsize=12)
    ax1.set_title('Fingerprint diagram\n(shared K_norm axis)', fontsize=11)
    ax1.legend(fontsize=10); ax1.grid(True, alpha=0.2)

    # ── Right: delta_C(K) for each valid pair ─────────────────────────────
    pair_colors = ['#185FA5', '#993C1D', '#0F6E56', '#534AB7', '#854F0B', '#72243E']
    pair_idx    = 0

    for _, row in df_pairs.iterrows():
        a, b = row['model_a'], row['model_b']
        if np.isnan(row['max_abs_dC']):
            continue

        interp_a, Ka_min, Ka_max = interps.get(a, (None, None, None))
        interp_b, Kb_min, Kb_max = interps.get(b, (None, None, None))
        if interp_a is None or interp_b is None:
            continue

        K_lo   = max(Ka_min, Kb_min)
        K_hi   = min(Ka_max, Kb_max)
        K_grid = np.linspace(K_lo, K_hi, n_grid)
        dC     = interp_a(K_grid) - interp_b(K_grid)

        la = get_model(a)['label']
        lb = get_model(b)['label']
        col = pair_colors[pair_idx % len(pair_colors)]
        pair_idx += 1

        ax2.plot(K_grid, dC, color=col, lw=1.8,
                 label=f'{la} − {lb}')

    ax2.axhline(0, color='gray', lw=0.8, ls='--', alpha=0.6)
    ax2.set_xlabel('K(u) / K_Schw  [shared grid]', fontsize=12)
    ax2.set_ylabel('ΔC_norm = C_a(K) − C_b(K)', fontsize=12)
    ax2.set_title('C_norm difference on shared K_norm grid\n(Layer A: computed)', fontsize=11)
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.2)

    ax2.text(0.02, 0.04,
             'Positive = model A has higher C_norm\nat same exterior deformation state',
             transform=ax2.transAxes, fontsize=8.5, color='#555555',
             bbox=dict(boxstyle='round,pad=0.3', fc='#f9f9f9', ec='#cccccc', lw=0.7))

    plt.tight_layout()
    path = f'{output}_compare_figure.png'
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Saved: {path}")


# ── Manifest append ───────────────────────────────────────────────────────

def append_manifest(output, df_pairs, timestamp):
    """Append compare artifacts to the existing manifest CSV."""
    manifest_path = f'{output}_manifest.csv'
    new_rows = [
        {
            'artifact_name':      f'{output}_compare_pairs.csv',
            'artifact_type':      'data',
            'source_stage':       'compare',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': f'{len(df_pairs)} pairs on shared K_norm grid',
            'replication_tier':   'single_run',
            'claim_ids':          'C-COMPARE-001',
        },
        {
            'artifact_name':      f'{output}_compare_figure.png',
            'artifact_type':      'figure',
            'source_stage':       'compare',
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': 'generated from compare_pairs CSV',
            'replication_tier':   'single_run',
            'claim_ids':          'C-COMPARE-001',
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

def print_summary(df_pairs):
    print("\n── Layer A comparison results " + "─" * 30)
    valid = df_pairs[df_pairs['max_abs_dC'].notna()]
    if valid.empty:
        print("  No valid pairwise comparisons (check K_norm coverage).")
        return

    # Most separable pair
    idx_max = valid['max_abs_dC'].idxmax()
    row_max = valid.loc[idx_max]
    la = get_model(row_max['model_a'])['label']
    lb = get_model(row_max['model_b'])['label']
    print(f"\n  Most separable pair: {la} vs {lb}")
    print(f"    max |ΔC_norm| = {row_max['max_abs_dC']:.6f}  at K_norm = {row_max['K_at_max_dC']:.6f}")
    print(f"    RMS ΔC_norm   = {row_max['rms_dC']:.6f}")
    print(f"    Overlap       = [{row_max['K_min_overlap']:.5f}, {row_max['K_max_overlap']:.5f}]")

    # Least separable
    idx_min = valid['max_abs_dC'].idxmin()
    row_min = valid.loc[idx_min]
    la2 = get_model(row_min['model_a'])['label']
    lb2 = get_model(row_min['model_b'])['label']
    print(f"\n  Least separable pair: {la2} vs {lb2}")
    print(f"    max |ΔC_norm| = {row_min['max_abs_dC']:.6f}  ({row_min['interpretation_flag']})")

    print("\n── Layer B note " + "─" * 44)
    print("  Separation values are computed geometric facts.")
    print("  Observational discrimination requires simultaneous")
    print("  K_obs (EHT/GW) and C_norm (interior proxy) at")
    print("  comparable precision — not established here.")
    print("─" * 60)


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='BHCodex v1.0 — Cross-model comparator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bhcodex_compare.py --atlas bhcodex_v1_atlas.csv --output bhcodex_v1
  python bhcodex_compare.py --atlas bhcodex_v1_atlas.csv --output bhcodex_v1 --n_grid 4000
        """
    )
    p.add_argument('--atlas',   required=True,
                   help='Path to atlas CSV from bhcodex_build_atlas.py')
    p.add_argument('--output',  required=True,
                   help='Output prefix (must match atlas prefix)')
    p.add_argument('--n_grid',  type=int, default=2000,
                   help='Points on shared K_norm comparison grid (default 2000)')
    return p.parse_args()


if __name__ == '__main__':
    args      = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 60)
    print("BHCodex v1.0 — Cross-model Comparator")
    print(f"Atlas  : {args.atlas}")
    print(f"Output : {args.output}_*")
    print(f"Grid   : {args.n_grid} K_norm points per pair")
    print(f"Time   : {timestamp}")
    print("=" * 60)
    print()
    print("Layer A: delta_C(K) values are computed geometric facts.")
    print("Layer B: observational discrimination — not established here.")
    print()

    df = pd.read_csv(args.atlas)
    print(f"  Loaded {len(df)} atlas rows  "
          f"({df['model'].nunique()} models: "
          f"{', '.join(df['model'].unique())})")
    print()

    df_pairs = run_comparisons(df, args.output, n_grid=args.n_grid)
    print()
    make_compare_figure(df, df_pairs, args.output, n_grid=args.n_grid)
    print()
    print_summary(df_pairs)
    print()
    append_manifest(args.output, df_pairs, timestamp)
    print()
    print("── Done. Artifacts ready for bhcodex_project_catalog.py ──")
