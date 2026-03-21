"""
bhcodex_precision_forecast.py
==============================
Required observational precision to detect Kerr-Hayward regularization.

Core question
-------------
For a given spin a* and a target regularization u_target > 0, what
fractional precision σ_K on the exterior ISCO invariant K_norm is
needed to distinguish u = u_target from u = 0 at N-sigma confidence?

    σ_K_required(a*, u_target, N) = ΔK_norm(a*, u_target) / (N · K_norm(a*, 0))

where ΔK_norm = K_norm(a*, u_target) - K_norm(a*, 0) is the K_norm
shift produced by regularization u_target at spin a*.

This produces a 2D surface over (a*, u_target) space — the required
precision map. Contours of this surface are observational targets:
any instrument achieving σ_K < σ_K_required for a given (a*, u_target)
pair would be sensitive to that level of regularization.

Layer A  — ΔK_norm(a*, u) values are from the Kerr-Hayward atlas
           (computed geometry). Layer A.
Layer B  — Interpretation as observational requirements depends on
           what K_norm can actually be measured from observations.
           The connection between K_norm and measured ISCO frequencies
           carries systematic uncertainties not modeled here.

Key results this script produces
---------------------------------
1. Precision surface σ_K(a*, u_target) as a contour plot (main figure)
2. Instrument horizon lines: current EHT (~5%), ngEHT (~1%), LISA (~0.1%)
3. Falsifiability table: minimum detectable u per spin per instrument
4. Cross-section plots: σ_K vs u_target at fixed spins

References for instrument precisions
--------------------------------------
EHT current    : ~5% K precision (Akiyama et al. 2019, 2022)
ngEHT forecast : ~1% (Johnson et al. 2023; Doeleman et al. 2023)
LISA (EMRI)    : ~0.1% (Babak et al. 2017; Gair et al. 2017)
X-ray continuum: ~5-15% (Reynolds 2021 review)

Usage
-----
    python bhcodex_precision_forecast.py \\
        --atlas bhcodex_kerr_kerr_atlas.csv \\
        --output bhcodex_kerr

    python bhcodex_precision_forecast.py \\
        --atlas bhcodex_kerr_kerr_atlas.csv \\
        --output bhcodex_kerr \\
        --n_sigma 2 \\
        --u_grid 50 --a_grid 200
"""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from datetime import datetime, timezone
import argparse


# ── Instrument precision benchmarks ──────────────────────────────────────

INSTRUMENTS = {
    'EHT (current)':    {'sigma': 0.050, 'color': '#993C1D', 'ls': '-',  'lw': 2.2},
    'ngEHT (forecast)': {'sigma': 0.010, 'color': '#185FA5', 'ls': '--', 'lw': 2.2},
    'LISA / EMRI':      {'sigma': 0.001, 'color': '#0F6E56', 'ls': ':',  'lw': 2.5},
}


# ── Atlas interpolators ───────────────────────────────────────────────────

def build_spin_slice_interpolator(df_atlas, a_target):
    """
    Build K_norm(u) interpolator for a given spin slice.
    Returns (interp_fn, u_min, u_max, K_at_u0).
    """
    sub = df_atlas[
        (df_atlas['a'] == a_target) &
        (df_atlas['domain_flag'] == 'ok')
    ].sort_values('u')

    if len(sub) < 4:
        return None, np.nan, np.nan, np.nan

    u_arr = sub['u'].values
    K_arr = sub['K_norm'].values

    # K at u=0: from anchor row
    anchor = df_atlas[
        (df_atlas['a'] == a_target) &
        (df_atlas['domain_flag'] == 'anchor')
    ]
    K_at_u0 = float(anchor['K_norm'].iloc[0]) if not anchor.empty else K_arr[0]

    interp = PchipInterpolator(
        np.concatenate([[0.0], u_arr]),
        np.concatenate([[K_at_u0], K_arr]),
        extrapolate=False
    )
    return interp, 0.0, u_arr.max(), K_at_u0


# ── Precision surface computation ─────────────────────────────────────────

def compute_precision_surface(df_atlas, n_sigma=1.0, n_u=60, n_a=300):
    """
    Compute σ_K_required(a*, u_target) over a dense grid.

    Returns:
        a_grid    : array of spin values (dense, interpolated)
        u_grid    : array of u_target values
        sigma_K   : 2D array shape (n_u, n_a) — required precision
        delta_K   : 2D array — raw K_norm shift
        K_at_u0   : array of K_norm(a, u=0) values
    """
    atlas_spins = sorted(df_atlas['a'].unique())

    # Build interpolators for each atlas spin slice
    interpolators = {}
    u_maxes       = {}
    K0_vals       = {}

    for a in atlas_spins:
        interp, u_min, u_max, K0 = build_spin_slice_interpolator(df_atlas, a)
        if interp is not None:
            interpolators[a] = interp
            u_maxes[a]       = u_max
            K0_vals[a]       = K0

    # Dense spin grid via interpolation of K0(a) and dK/du(a)
    # Use the atlas spins directly for the surface (n_a points via fine u grid)
    a_arr    = np.array(sorted(interpolators.keys()))
    u_global_max = min(u_maxes.values())  # most conservative u_max across all spins

    # u grid from near-zero to smallest u_max (so all spins have coverage)
    u_arr = np.linspace(0.001, u_global_max * 0.95, n_u)

    sigma_surface = np.full((n_u, len(a_arr)), np.nan)
    delta_surface = np.full((n_u, len(a_arr)), np.nan)
    K0_arr        = np.array([K0_vals[a] for a in a_arr])

    for j, a in enumerate(a_arr):
        interp = interpolators[a]
        K0     = K0_vals[a]

        for i, u_t in enumerate(u_arr):
            if u_t > u_maxes[a]:
                continue
            K_u = interp(u_t)
            if np.isnan(K_u):
                continue
            dK = K_u - K0
            if dK <= 0:
                continue
            sigma_req = dK / (n_sigma * K0)
            sigma_surface[i, j] = sigma_req
            delta_surface[i, j] = dK

    return a_arr, u_arr, sigma_surface, delta_surface, K0_arr


# ── Falsifiability table ───────────────────────────────────────────────────

def compute_falsifiability_table(a_arr, u_arr, sigma_surface):
    """
    For each spin and each instrument, find the minimum detectable u.

    Detection condition:
        delta_K(u) > N * sigma_inst * K0
        ↔ sigma_required(u) > sigma_inst

    So u_min_detectable is the SMALLEST u where sigma_required > sigma_inst.
    Below this u, the K_norm shift is smaller than the instrument noise floor.
    Above this u, the shift is larger than noise — the regularization is detectable.

    Returns a DataFrame with columns:
        a, instrument, sigma_instrument, u_min_detectable, detectable
    """
    rows = []
    for j, a in enumerate(a_arr):
        for inst_name, inst in INSTRUMENTS.items():
            sigma_inst = inst['sigma']
            col = sigma_surface[:, j]
            # Find smallest u where the required precision EXCEEDS sigma_inst
            # (i.e., where the signal becomes larger than the noise floor)
            detectable_mask = np.isfinite(col) & (col > sigma_inst)
            if np.any(detectable_mask):
                u_min = u_arr[np.where(detectable_mask)[0][0]]
            else:
                u_min = np.nan  # signal never exceeds noise within atlas range
            rows.append({
                'a':                  a,
                'instrument':         inst_name,
                'sigma_instrument':   sigma_inst,
                'u_min_detectable':   round(u_min, 6) if not np.isnan(u_min) else np.nan,
                'detectable':         not np.isnan(u_min),
            })
    return pd.DataFrame(rows)


# ── Figures ───────────────────────────────────────────────────────────────

def make_precision_surface_figure(a_arr, u_arr, sigma_surface, output, n_sigma):
    """
    Main figure: σ_K_required contour map over (a*, u_target) space.
    Instrument horizon lines overlaid.
    Log scale on color axis.
    """
    fig, ax = plt.subplots(figsize=(12, 7.5))

    # Mask NaN for plotting
    Z = np.ma.masked_invalid(sigma_surface)

    # Log-spaced contour levels from 0.001 to 1.0
    levels = np.logspace(-3, 0, 28)
    cf = ax.contourf(a_arr, u_arr, Z,
                     levels=levels,
                     norm=mcolors.LogNorm(vmin=0.001, vmax=1.0),
                     cmap='viridis_r', alpha=0.92)
    cs = ax.contour(a_arr, u_arr, Z,
                    levels=levels[::3],
                    norm=mcolors.LogNorm(vmin=0.001, vmax=1.0),
                    colors='white', linewidths=0.4, alpha=0.3)

    cbar = plt.colorbar(cf, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label(f'Required fractional K_norm precision  (σ_K, {n_sigma}σ)',
                   fontsize=11)
    cbar.set_ticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    cbar.set_ticklabels(['0.1%', '0.3%', '1%', '3%', '10%', '30%', '100%'])

    # Instrument horizon lines (horizontal on sigma axis)
    # Find u values where sigma_surface = sigma_instrument for each a
    for inst_name, inst in INSTRUMENTS.items():
        sigma_inst = inst['sigma']
        u_detectable = []
        for j in range(len(a_arr)):
            col = sigma_surface[:, j]
            # Smallest u where signal exceeds instrument noise
            det_mask = np.isfinite(col) & (col > sigma_inst)
            if np.any(det_mask):
                u_detectable.append(u_arr[np.where(det_mask)[0][0]])
            else:
                u_detectable.append(np.nan)
        u_det = np.array(u_detectable)
        valid_mask = np.isfinite(u_det)
        if np.any(valid_mask):
            ax.plot(a_arr[valid_mask], u_det[valid_mask],
                    color=inst['color'], ls=inst['ls'], lw=inst['lw'],
                    label=f"{inst_name}  (σ = {sigma_inst*100:.1f}%)",
                    zorder=5)
            # Fill region below the line (detectable)
            ax.fill_between(a_arr[valid_mask], 0, u_det[valid_mask],
                            color=inst['color'], alpha=0.07)

    # Catalog objects
    catalog_spins = {
        'M87*':          (0.90, 'EHT target'),
        'Sgr A*':        (0.50, 'EHT target'),
        'GRS 1915+105':  (0.99, 'XRB'),
        'Cygnus X-1':    (0.95, 'XRB'),
        'NGC 4258':      (0.00, 'Maser'),
        'Gaia BH3':      (0.00, 'Dormant'),
    }
    for name, (a_obj, cls) in catalog_spins.items():
        ax.axvline(a_obj, color='white', lw=0.5, ls=':', alpha=0.4)
        ax.text(a_obj + 0.005, u_arr.max() * 0.93,
                name, fontsize=7, color='white', alpha=0.85,
                rotation=90, va='top')

    ax.set_xlabel('Spin parameter  a*', fontsize=12)
    ax.set_ylabel('Target regularization  u', fontsize=12)
    ax.set_title(
        f'Required K_norm precision to detect Kerr-Hayward regularization  ({n_sigma}σ)\n'
        'Darker = easier to detect  |  Instrument horizons show minimum detectable u',
        fontsize=11
    )
    ax.legend(fontsize=10, loc='upper right',
              framealpha=0.85, edgecolor='gray')
    ax.set_xlim(a_arr.min(), a_arr.max())
    ax.set_ylim(u_arr.min(), u_arr.max())
    ax.grid(False)

    plt.tight_layout()
    path = f'{output}_precision_surface.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def make_cross_section_figure(a_arr, u_arr, sigma_surface, delta_surface, output, n_sigma):
    """
    Cross-section plots: σ_K_required vs u_target at each atlas spin value.
    Shows how precision requirement eases with spin.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))

    spin_colors = {
        0.0:  '#2c2c2c',
        0.3:  '#185FA5',
        0.5:  '#0F6E56',
        0.7:  '#854F0B',
        0.9:  '#993C1D',
        0.95: '#72243E',
        0.99: '#534AB7',
    }

    for j, a in enumerate(a_arr):
        col   = sigma_surface[:, j]
        dcol  = delta_surface[:, j]
        valid = np.isfinite(col)
        if not np.any(valid):
            continue
        color = spin_colors.get(float(a), 'gray')
        ax1.semilogy(u_arr[valid], col[valid],
                     color=color, lw=2.2, label=f'a = {a:.2f}')
        ax2.plot(u_arr[valid], dcol[valid] * 100,
                 color=color, lw=2.2, label=f'a = {a:.2f}')

    # Instrument lines on ax1
    for inst_name, inst in INSTRUMENTS.items():
        ax1.axhline(inst['sigma'],
                    color=inst['color'], ls=inst['ls'], lw=1.5, alpha=0.7,
                    label=f"{inst_name}  ({inst['sigma']*100:.1f}%)")

    ax1.set_xlabel('Target regularization  u', fontsize=12)
    ax1.set_ylabel(f'Required σ_K  ({n_sigma}σ detection)', fontsize=12)
    ax1.set_title('Precision requirement vs regularization target\n'
                  'Lower curves = easier to detect at that spin', fontsize=10)
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.2, which='both')
    ax1.set_ylim(5e-4, 2.0)

    ax2.set_xlabel('Target regularization  u', fontsize=12)
    ax2.set_ylabel('ΔK_norm (%) = K(a,u) − K(a,0)  ×100', fontsize=12)
    ax2.set_title('Absolute K_norm shift from regularization\n'
                  'This is the signal to be measured', fontsize=10)
    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    path = f'{output}_precision_crosssections.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def make_falsifiability_figure(df_false, output):
    """
    Bar chart: minimum detectable u per instrument per spin slice.
    The money figure for the paper — shows what each instrument can see.
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    spins = sorted(df_false['a'].unique())
    inst_names = list(INSTRUMENTS.keys())
    x = np.arange(len(spins))
    width = 0.26

    for k, inst_name in enumerate(inst_names):
        inst = INSTRUMENTS[inst_name]
        sub  = df_false[df_false['instrument'] == inst_name].sort_values('a')
        u_vals = sub['u_min_detectable'].values
        u_plot = np.where(np.isfinite(u_vals), u_vals, 0)

        bars = ax.bar(x + (k - 1) * width, u_plot,
                      width * 0.90, color=inst['color'],
                      alpha=0.82, label=inst_name)

        for i, (u_v, bar) in enumerate(zip(u_vals, bars)):
            if not np.isfinite(u_v):
                ax.text(bar.get_x() + bar.get_width()/2, 0.001,
                        '✗', ha='center', va='bottom',
                        fontsize=12, color=inst['color'], alpha=0.6)
            elif u_v > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        u_v + 0.0008,
                        f'{u_v:.3f}', ha='center', va='bottom',
                        fontsize=7.5, color=inst['color'])

    ax.set_xticks(x)
    ax.set_xticklabels([f'a = {float(a):.2f}' for a in spins], fontsize=11)
    ax.set_ylabel('Minimum detectable  u', fontsize=12)
    ax.set_title(
        'Falsifiability of Kerr-Hayward regularization per instrument per spin\n'
        'Bar = smallest u detectable  |  ✗ = not detectable within atlas range',
        fontsize=11
    )
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.2, axis='y')
    ax.set_ylim(0, 0.075)

    # u_extremal reference lines
    u_extremals = {0.0: 0.693, 0.3: 0.641, 0.5: 0.550,
                   0.7: 0.415, 0.9: 0.220, 0.95: 0.150, 0.99: 0.064}
    for i, a in enumerate(spins):
        u_ext = u_extremals.get(float(a))
        if u_ext and u_ext <= 0.075:
            ax.plot([i - 1.5*width, i + 1.5*width],
                    [u_ext, u_ext], 'k-', lw=1.5, alpha=0.35)
            ax.text(i + 1.8*width, u_ext + 0.001,
                    f'u_ext\n{u_ext:.3f}',
                    fontsize=6.5, va='bottom', color='#444444')

    plt.tight_layout()
    path = f'{output}_falsifiability.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ── Print summary ─────────────────────────────────────────────────────────

def print_summary(df_false, a_arr, u_arr, sigma_surface):
    print("\n── Falsifiability summary " + "─" * 35)
    print(f"\n  {'Instrument':20s}  {'a*':>5}  {'u_min':>10}  {'Detectable':>12}")
    print("  " + "─" * 54)

    for inst_name in INSTRUMENTS:
        sub = df_false[df_false['instrument'] == inst_name].sort_values('a')
        for _, row in sub.iterrows():
            u_str = f"{row['u_min_detectable']:.4f}" \
                    if row['detectable'] else "—  (outside atlas)"
            print(f"  {inst_name:20s}  {row['a']:>5.2f}  {u_str:>10}  "
                  f"{'YES' if row['detectable'] else 'no':>12}")
        print()

    print("── Layer A note " + "─" * 44)
    print("  ΔK_norm values are computed geometry (atlas). Layer A.")
    print("  Instrument σ_K assignments are forecasts. Layer B.")
    print("  The surface itself (σ_K_required) is Layer A.")
    print("─" * 60)


# ── Entry point ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Kerr-Hayward regularization precision forecast',
    )
    p.add_argument('--atlas',   required=True)
    p.add_argument('--output',  default='bhcodex_kerr')
    p.add_argument('--n_sigma', type=float, default=1.0,
                   help='Detection significance (default 1σ)')
    p.add_argument('--n_u',     type=int, default=60,
                   help='u grid points (default 60)')
    return p.parse_args()


if __name__ == '__main__':
    args      = parse_args()
    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    print("=" * 62)
    print("BHCodex — Kerr-Hayward Precision Forecast")
    print(f"Atlas  : {args.atlas}")
    print(f"Output : {args.output}_*")
    print(f"N_sigma: {args.n_sigma}")
    print(f"Time   : {timestamp}")
    print("=" * 62)
    print()
    print("Layer A: ΔK_norm surface from atlas geometry.")
    print("Layer B: Instrument precision benchmarks are forecasts.")
    print()

    df_atlas = pd.read_csv(args.atlas)
    print(f"  Atlas: {len(df_atlas)} rows, "
          f"spins = {sorted(df_atlas['a'].unique())}")
    print()

    print("  Computing precision surface...")
    a_arr, u_arr, sigma_surface, delta_surface, K0_arr = \
        compute_precision_surface(df_atlas, n_sigma=args.n_sigma, n_u=args.n_u)

    print(f"  Surface shape: {sigma_surface.shape}  "
          f"({len(a_arr)} spins × {len(u_arr)} u values)")
    print(f"  σ_K range: {np.nanmin(sigma_surface):.4f} – {np.nanmax(sigma_surface):.3f}")
    print()

    # Save surface as CSV
    df_surface = pd.DataFrame(sigma_surface, index=u_arr, columns=a_arr)
    df_surface.index.name = 'u_target'
    path_surface = f'{args.output}_precision_surface.csv'
    df_surface.to_csv(path_surface)
    print(f"  Saved: {path_surface}")

    # Falsifiability table
    df_false = compute_falsifiability_table(a_arr, u_arr, sigma_surface)
    path_false = f'{args.output}_falsifiability.csv'
    df_false.to_csv(path_false, index=False)
    print(f"  Saved: {path_false}")

    print()
    print("  Generating figures...")
    make_precision_surface_figure(a_arr, u_arr, sigma_surface,
                                  args.output, args.n_sigma)
    make_cross_section_figure(a_arr, u_arr, sigma_surface, delta_surface,
                              args.output, args.n_sigma)
    make_falsifiability_figure(df_false, args.output)

    print()
    print_summary(df_false, a_arr, u_arr, sigma_surface)
    print()
    print("── Done ──")
