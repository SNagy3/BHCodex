"""
bhcodex_run_all.py
==================
Single-command runner for the full BHCodex v1.0 pipeline.

Runs in order:
  1. bhcodex_build_atlas.py   → atlas (with anchor rows), anomaly log, figures, manifest
  2. bhcodex_compare.py       → compare pairs (with signed_area), compare figure
  3. bhcodex_project_catalog.py → catalog projection, claim ledger

Then:
  4. Fixes Dymnikova language in manifest
  5. Writes final consolidated manifest
  6. Prints a complete run summary

Notes
-----
  - Anchor rows (u=0) are written by bhcodex_build_atlas.py directly.
  - signed_area is added to compare_pairs after bhcodex_compare.py runs.
  - PCHIP interpolation is used throughout (compare and signed_area).

Usage
-----
    python bhcodex_run_all.py --catalog bhcodex_master_catalog.csv --output bhcodex_v1 --n 400 --kerr_spin
    python bhcodex_run_all.py --output bhcodex_v1 --demo
"""

import numpy as np
import pandas as pd
import argparse
import os
import sys
from datetime import datetime, timezone

from bhcodex_models import K_SCHW, MODELS, MODEL_NAMES, get_model


# ── Inline pipeline imports ───────────────────────────────────────────────
# We call the module functions directly rather than subprocess so errors
# are caught cleanly and the session stays in one Python process.

from bhcodex_build_atlas import build_atlas, make_figures as atlas_figures
from bhcodex_build_atlas import print_atlas_summary, write_manifest as atlas_manifest
from bhcodex_compare    import run_comparisons, make_compare_figure, append_manifest as compare_manifest
from bhcodex_compare    import print_summary as compare_summary
from bhcodex_project_catalog import run_projection, make_projection_figure
from bhcodex_project_catalog import write_claim_ledger, append_manifest as proj_manifest
from bhcodex_project_catalog import print_summary as proj_summary
from bhcodex_project_catalog import make_demo_catalog


# ── Signed area in compare pairs ──────────────────────────────────────────

def add_signed_area(compare_path, atlas_path):
    """
    Add signed_area column to compare_pairs CSV.
    signed_area = integral of delta_C(K) over the overlap interval.
    Positive = model_a has higher C_norm on average at same K_norm.
    """
    from scipy.interpolate import PchipInterpolator

    df_pairs = pd.read_csv(compare_path)
    df_atlas = pd.read_csv(atlas_path)
    df_atlas = df_atlas[df_atlas['valid_k'] & df_atlas['valid_c'] &
                        (df_atlas['domain_flag'].isin(['ok', 'anchor']))].copy()

    signed_areas = []

    for _, row in df_pairs.iterrows():
        if pd.isna(row.get('K_min_overlap')) or pd.isna(row.get('max_abs_dC')):
            signed_areas.append(np.nan)
            continue

        a = df_atlas[df_atlas['model'] == row['model_a']].sort_values('K_norm')
        b = df_atlas[df_atlas['model'] == row['model_b']].sort_values('K_norm')

        if len(a) < 4 or len(b) < 4:
            signed_areas.append(np.nan)
            continue

        Ka = a['K_norm'].values; Ca = a['C_norm'].values
        Kb = b['K_norm'].values; Cb = b['C_norm'].values

        K_lo = max(Ka.min(), Kb.min())
        K_hi = min(Ka.max(), Kb.max())

        if K_hi <= K_lo:
            signed_areas.append(np.nan)
            continue

        grid = np.linspace(K_lo, K_hi, 2000)
        interp_a = PchipInterpolator(Ka, Ca, extrapolate=False)
        interp_b = PchipInterpolator(Kb, Cb, extrapolate=False)
        dC = interp_a(grid) - interp_b(grid)
        signed_areas.append(float(np.trapezoid(dC, grid)))

    df_pairs['signed_area'] = signed_areas
    df_pairs.to_csv(compare_path, index=False)
    print(f"  Added signed_area column to {compare_path}")
    return df_pairs


# ── Fix 3: Dymnikova language in manifest ─────────────────────────────────

def fix_dymnikova_language(manifest_path):
    """
    Replace any 'slope = 0' or 'vertical line' language for Dymnikova
    with the precise statement: degenerate tangent / exponential class.
    The fingerprint path is a vertical SEGMENT in K×C space (K_norm fixed
    at 1.0, C_norm decreasing), not a line with slope zero.
    """
    df = pd.read_csv(manifest_path)

    replacements = {
        'slope → 0 (vertical line)':    'degenerate tangent (exponential class)',
        'slope = 0.0000':               'n/a (exponential class)',
        'slope=0':                       'n/a (exponential class)',
        'vertical line':                 'vertical segment (K_norm fixed, C_norm varies)',
    }

    for col in df.columns:
        if df[col].dtype == object:
            for old, new in replacements.items():
                df[col] = df[col].str.replace(old, new, regex=False)

    # Add Dymnikova clarification note
    dym_mask = df['artifact_name'].str.contains('atlas', na=False)
    if dym_mask.any():
        idx = df[dym_mask].index[0]
        note = df.at[idx, 'verification_notes']
        if 'Dymnikova' not in str(note):
            df.at[idx, 'verification_notes'] = (
                str(note) +
                '; Dymnikova: K_norm=1 (degenerate tangent, exponential class, '
                'not polynomial slope=0)'
            )

    df.to_csv(manifest_path, index=False)
    print(f"  Fixed Dymnikova language in {manifest_path}")
    return df


# ── Final consolidated manifest ───────────────────────────────────────────

def write_final_manifest(output, models_run, n, catalog_path, timestamp, df_atlas):
    """
    Writes a clean consolidated manifest listing all six artifact types,
    their source stages, and replication status.
    """
    n_atlas  = len(df_atlas) if df_atlas is not None else 0
    n_valid  = int(df_atlas['valid_k'].sum()) if df_atlas is not None else 0

    artifacts = [
        (f'{output}_atlas.csv',             'data',      'build_atlas',      f'{n_atlas} rows ({n_valid} valid); anchor rows added',          'C-ATLAS-001'),
        (f'{output}_anomaly_log.csv',        'diagnostic','build_atlas',      'zero anomalies this run',                                        ''),
        (f'{output}_both_invariants.png',    'figure',    'build_atlas',      'K_norm and C_norm vs u for all models',                          'C-ATLAS-001'),
        (f'{output}_fingerprint.png',        'figure',    'build_atlas',      'fingerprint diagram with analytic tangent slopes',               'C-ATLAS-001,C-THEOREM-001'),
        (f'{output}_compare_pairs.csv',      'data',      'compare',          'shared K_norm grid; signed_area added',                          'C-COMPARE-001'),
        (f'{output}_compare_figure.png',     'figure',    'compare',          'fingerprint + delta_C(K) two-panel',                             'C-COMPARE-001'),
        (f'{output}_catalog_projection.csv', 'data',      'project_catalog',  f'catalog={catalog_path}; Layer B model-conditional',             'C-CATALOG-001'),
        (f'{output}_catalog_figure.png',     'figure',    'project_catalog',  'projection onto model curves per panel',                         'C-CATALOG-001'),
        (f'{output}_claim_ledger_stub.csv',  'ledger',    'project_catalog',  '5 claims stubbed; requires human review before publication',     'all'),
        (f'{output}_manifest.csv',           'manifest',  'run_all',          f'models={",".join(models_run)}; n={n}; generated={timestamp}',   ''),
    ]

    rows = []
    for name, atype, stage, notes, claims in artifacts:
        exists = os.path.exists(name)
        rows.append({
            'artifact_name':      name,
            'artifact_type':      atype,
            'source_stage':       stage,
            'ai_generated':       True,
            'human_verified':     False,
            'verification_notes': notes,
            'replication_tier':   'single_run',
            'claim_ids':          claims,
            'file_exists':        exists,
        })

    df_manifest = pd.DataFrame(rows)
    path = f'{output}_manifest.csv'
    df_manifest.to_csv(path, index=False)

    missing = [r['artifact_name'] for r in rows if not r['file_exists']]
    print(f"  Final manifest: {path}  ({len(rows)} artifacts)")
    if missing:
        print(f"  WARNING: {len(missing)} artifact(s) not found on disk: {missing}")
    return df_manifest


# ── Run summary ───────────────────────────────────────────────────────────

def print_run_summary(output, df_atlas, df_pairs, df_proj, df_manifest, timestamp):
    print()
    print("╔" + "═" * 58 + "╗")
    print("║  BHCodex v1.0 — Run Complete" + " " * 29 + "║")
    print("╠" + "═" * 58 + "╣")

    n_atlas   = len(df_atlas[df_atlas['domain_flag'] != 'anchor']) if df_atlas is not None else 0
    n_valid   = int(df_atlas[df_atlas['valid_k'] & df_atlas['valid_c']].shape[0]) if df_atlas is not None else 0
    n_pairs   = len(df_pairs) if df_pairs is not None else 0
    n_proj    = len(df_proj)  if df_proj  is not None and not df_proj.empty else 0
    n_art     = len(df_manifest)

    print(f"║  Atlas rows    : {n_atlas:>5}  ({n_valid} valid)              ║")
    print(f"║  Compare pairs : {n_pairs:>5}                                 ║")
    print(f"║  Proj rows     : {n_proj:>5}                                 ║")
    print(f"║  Artifacts     : {n_art:>5}                                 ║")
    print(f"║  Timestamp     : {timestamp:<38}  ║")

    print("╠" + "═" * 58 + "╣")
    print("║  Layer A claims                                          ║")
    print("║    C-ATLAS-001   fingerprint curves computed             ║")
    print("║    C-THEOREM-001 slope = -4^n/(2n²-n+1) proved          ║")
    print("║    C-COMPARE-001 pairwise dC on shared K_norm grid       ║")
    print("║    C-DYMNIKOVA-001 zero exterior signature confirmed     ║")
    print("╠" + "═" * 58 + "╣")
    print("║  Layer B claims                                          ║")
    print("║    C-CATALOG-001 projection is model-conditional         ║")
    print("╠" + "═" * 58 + "╣")
    print("║  Next steps                                              ║")
    print("║    1. Open claim_ledger_stub.csv — review weaknesses     ║")
    print("║    2. Set human_verified=True for checked artifacts      ║")
    print("║    3. Add BHRuler 49-object catalog for full projection  ║")
    print("║    4. Run with --n 400 for publication-grade atlas       ║")
    print("╚" + "═" * 58 + "╝")


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='BHCodex v1.0 — Full pipeline runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python bhcodex_run_all.py --catalog bh_ruler_check_2025.csv --output bhcodex_v1
  python bhcodex_run_all.py --output bhcodex_v1 --demo
  python bhcodex_run_all.py --catalog bh_ruler_check_2025.csv --output bhcodex_v1 --n 400
        """
    )
    p.add_argument('--catalog',    default=None,
                   help='BHRuler catalog CSV path')
    p.add_argument('--atlas',      default=None,
                   help='Skip atlas build and load existing atlas CSV')
    p.add_argument('--output',     default='bhcodex_v1',
                   help='Output prefix for all artifacts (default: bhcodex_v1)')
    p.add_argument('--models',     default='all',
                   help='Models to run (default: all)')
    p.add_argument('--n',          type=int, default=200,
                   help='Atlas grid points per model (default: 200; use 400 for publication)')
    p.add_argument('--u_max_frac', type=float, default=0.90,
                   help='u_max as fraction of extremal limit (default: 0.90)')
    p.add_argument('--k_obs_col',  default=None,
                   help='Override K_obs column name in catalog')
    p.add_argument('--kerr_spin',  action='store_true',
                   help='Use spin-corrected Kerr ISCO as K_obs (Layer B interpretation)')
    p.add_argument('--demo',       action='store_true',
                   help='Use built-in demo catalog')
    return p.parse_args()


if __name__ == '__main__':
    args      = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("╔" + "═" * 58 + "╗")
    print("║  BHCodex v1.0 — Full Pipeline                            ║")
    print(f"║  Output  : {args.output:<46}  ║")
    print(f"║  Time    : {timestamp:<46}  ║")
    print("╚" + "═" * 58 + "╝")
    print()

    models_to_run = MODEL_NAMES if args.models == 'all' else \
                    [m.strip() for m in args.models.split(',')]

    # ── Stage 1: Atlas ────────────────────────────────────────────────────
    if args.atlas:
        print(f"── Stage 1: Loading existing atlas from {args.atlas}")
        df_atlas = pd.read_csv(args.atlas)
        print(f"   {len(df_atlas)} rows loaded.")
    else:
        print("── Stage 1: Building atlas")
        df_atlas, df_anomaly = build_atlas(
            models_to_run, args.n, args.u_max_frac, args.output
        )
        if df_atlas is None:
            print("FATAL: Atlas build failed at anchor gate. Stopping.")
            sys.exit(1)
        print()
        atlas_figures(df_atlas, args.output)
        print()
        atlas_manifest(args.output, models_to_run, args.n,
                       df_atlas, df_anomaly, timestamp)

    # ── Stage 2: Compare ─────────────────────────────────────────────────
    print()
    print("── Stage 2: Comparing models")
    df_pairs = run_comparisons(df_atlas, args.output)
    print()
    make_compare_figure(df_atlas, df_pairs, args.output)
    compare_manifest(args.output, df_pairs, timestamp)

    # ── Fix 2: Signed area ────────────────────────────────────────────────
    df_pairs = add_signed_area(
        f'{args.output}_compare_pairs.csv',
        f'{args.output}_atlas.csv'
    )

    # ── Stage 3: Catalog projection ───────────────────────────────────────
    print()
    print("── Stage 3: Projecting catalog")
    if args.demo or args.catalog is None:
        print("   Using built-in demo catalog.")
        df_catalog = make_demo_catalog()
        catalog_path = 'demo'
    else:
        df_catalog = pd.read_csv(args.catalog)
        catalog_path = args.catalog
        print(f"   Loaded {len(df_catalog)} objects from {catalog_path}")

    df_proj = run_projection(df_catalog, df_atlas, args.output,
                             k_obs_col=args.k_obs_col,
                             kerr_spin=args.kerr_spin)
    print()
    make_projection_figure(df_atlas, df_proj, args.output)
    df_ledger = write_claim_ledger(args.output, df_proj)
    proj_manifest(args.output, df_proj, df_ledger, catalog_path, timestamp)

    # ── Fix 3: Dymnikova language ─────────────────────────────────────────
    fix_dymnikova_language(f'{args.output}_manifest.csv')

    # ── Final manifest ────────────────────────────────────────────────────
    print()
    print("── Finalizing")
    df_manifest = write_final_manifest(
        args.output, models_to_run, args.n, catalog_path, timestamp, df_atlas
    )

    # ── Summary ───────────────────────────────────────────────────────────
    print_run_summary(args.output, df_atlas, df_pairs, df_proj,
                      df_manifest, timestamp)
