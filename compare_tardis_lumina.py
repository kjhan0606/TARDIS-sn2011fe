#!/usr/bin/env python3
"""
Compare TARDIS, LUMINA, and observed SN 2011fe spectra.

Produces a comprehensive comparison plot:
  1. Full optical spectrum (3500-9000 A)
  2. Si II 6355 region detail (5500-7000 A)
  3. Residuals vs observed

Usage:
  python compare_tardis_lumina.py                    # Use saved spectra
  python compare_tardis_lumina.py --run-lumina       # Re-run LUMINA best model
"""
import os
import sys
import argparse
import subprocess
import tempfile
import shutil
import json
import csv
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ===== Paths =====
LUMINA_DIR = os.path.expanduser("~/BACKUP/Eunha.A1/Claude/Lumina-sn")
TARDIS_DIR = os.path.dirname(os.path.abspath(__file__))
OBS_FILE = os.path.join(LUMINA_DIR, "data/sn2011fe/sn2011fe_observed_Bmax.csv")
TARDIS_REF_SPEC = os.path.join(LUMINA_DIR, "data/sn2011fe/tardis_spectrum.csv")
TARDIS_NEW_SPEC = os.path.join(TARDIS_DIR, "tardis_spectrum_sn2011fe.csv")
LUMINA_RESULTS = os.path.join(LUMINA_DIR, "fit_results_refine_final.csv")
LUMINA_BINARY = os.path.join(LUMINA_DIR, "lumina_cuda")
LUMINA_REF_DIR = os.path.join(LUMINA_DIR, "data/tardis_reference")


def load_spectrum(filepath, wave_col, flux_col, delimiter=','):
    """Load a spectrum CSV file."""
    data = np.genfromtxt(filepath, delimiter=delimiter, names=True)
    return data[wave_col], data[flux_col]


def normalize_on_grid(wave, flux, grid, opt_lo=4000, opt_hi=7000):
    """Interpolate onto grid and normalize to peak in optical range."""
    fi = np.interp(grid, wave, flux)
    opt = (grid >= opt_lo) & (grid <= opt_hi)
    peak = fi[opt].max()
    if peak > 0:
        fi /= peak
    return fi


def compute_rms(model_n, obs_n, mask):
    """Compute RMS between two normalized spectra."""
    return np.sqrt(np.mean((model_n[mask] - obs_n[mask])**2))


def measure_si_depth(grid, flux_n):
    """Measure Si II 6355 absorption depth."""
    # Blue trough
    blue = (grid >= 5700) & (grid <= 6250)
    if blue.sum() == 0:
        return 0.0, 0.0
    F_min = flux_n[blue].min()
    wave_min = grid[blue][np.argmin(flux_n[blue])]

    # Red peak
    red = (grid >= 6250) & (grid <= 6600)
    if red.sum() == 0:
        return 0.0, 0.0
    F_peak = flux_n[red].max()

    depth = 1.0 - F_min / F_peak if F_peak > 0 else 0
    v_abs = 3e5 * (6355.0 - wave_min) / 6355.0
    return depth, v_abs


def run_lumina_best(params_row):
    """Run LUMINA with best-fit parameters and return spectrum."""
    sys.path.insert(0, os.path.join(LUMINA_DIR, "scripts"))
    from fit_parameter_search import ModelParams, LuminaFitter

    p = ModelParams(
        log_L=float(params_row['log_L']),
        v_inner=float(params_row['v_inner']),
        log_rho_0=float(params_row['log_rho_0']),
        density_exp=float(params_row['density_exp']),
        T_e_ratio=float(params_row['T_e_ratio']),
        v_core=float(params_row['v_core']),
        v_wall=float(params_row['v_wall']),
        X_Fe_core=float(params_row['X_Fe_core']),
        X_Si_wall=float(params_row['X_Si_wall']),
        v_break=float(params_row['v_break']),
        density_exp_outer=float(params_row['density_exp_outer']),
    )

    fitter = LuminaFitter(binary=LUMINA_BINARY)
    result = fitter.run_model(p, n_packets=500000, n_iters=20, tag="compare")
    return result.spectrum_wave, result.spectrum_flux


def main():
    parser = argparse.ArgumentParser(description="Compare TARDIS vs LUMINA vs observed SN 2011fe")
    parser.add_argument('--run-lumina', action='store_true',
                        help='Re-run LUMINA best model (500K pkts x 20 iters)')
    parser.add_argument('--lumina-spec', type=str, default=None,
                        help='Path to pre-saved LUMINA spectrum CSV')
    args = parser.parse_args()

    grid = np.arange(3500, 9001, 5.0)

    # ===== Load observed =====
    print("Loading observed spectrum...")
    obs_wave, obs_flux = load_spectrum(OBS_FILE, 'wavelength_angstrom', 'flux_erg_s_cm2_angstrom')
    obs_n = normalize_on_grid(obs_wave, obs_flux, grid)
    mask = obs_n > 0.05

    # ===== Load TARDIS reference (from LUMINA project data) =====
    print("Loading TARDIS reference spectrum...")
    tref_wave, tref_flux = load_spectrum(TARDIS_REF_SPEC, 'wavelength_A', 'flux_erg_s_A')
    tref_n = normalize_on_grid(tref_wave, tref_flux, grid)

    # ===== Load our new TARDIS spectrum =====
    print("Loading new TARDIS spectrum...")
    tnew_wave, tnew_flux = load_spectrum(TARDIS_NEW_SPEC, 'wavelength_A', 'flux_erg_s_A')
    tnew_n = normalize_on_grid(tnew_wave, tnew_flux, grid)

    # ===== LUMINA spectrum =====
    lumina_n = None
    lumina_label = None
    if args.lumina_spec and os.path.exists(args.lumina_spec):
        print(f"Loading LUMINA spectrum from {args.lumina_spec}...")
        lw, lf = load_spectrum(args.lumina_spec, 'wavelength_angstrom', 'flux')
        lf_A = lf / 1e8  # erg/s/cm -> erg/s/A
        lumina_n = normalize_on_grid(lw, lf_A, grid)
        lumina_label = "LUMINA best-fit"
    elif args.run_lumina:
        print("Running LUMINA best-fit model (500K x 20 iters)...")
        with open(LUMINA_RESULTS) as f:
            reader = csv.DictReader(f)
            best_row = next(reader)
        lw, lf = run_lumina_best(best_row)
        if len(lw) > 0:
            lf_A = lf / 1e8
            lumina_n = normalize_on_grid(lw, lf_A, grid)
            lumina_label = f"LUMINA (RMS={float(best_row['rms']):.4f})"
            # Save for later use
            save_path = os.path.join(TARDIS_DIR, "lumina_best_spectrum.csv")
            with open(save_path, 'w') as f:
                f.write("wavelength_angstrom,flux\n")
                for w, fl in zip(lw, lf):
                    f.write(f"{w:.2f},{fl:.6e}\n")
            print(f"  Saved LUMINA spectrum: {save_path}")
    else:
        print("No LUMINA spectrum (use --run-lumina or --lumina-spec)")

    # ===== Compute metrics =====
    rms_tref = compute_rms(tref_n, obs_n, mask)
    rms_tnew = compute_rms(tnew_n, obs_n, mask)
    si_tref, v_tref = measure_si_depth(grid, tref_n)
    si_tnew, v_tnew = measure_si_depth(grid, tnew_n)
    si_obs, v_obs = measure_si_depth(grid, obs_n)

    print(f"\n{'='*65}")
    print(f"{'Spectrum':<25} {'RMS':>8} {'Si II depth':>12} {'v_Si (km/s)':>12}")
    print(f"{'='*65}")
    print(f"{'Observed':<25} {'---':>8} {si_obs:>11.1%} {v_obs:>12.0f}")
    print(f"{'TARDIS reference':<25} {rms_tref:>8.4f} {si_tref:>11.1%} {v_tref:>12.0f}")
    print(f"{'TARDIS (this work)':<25} {rms_tnew:>8.4f} {si_tnew:>11.1%} {v_tnew:>12.0f}")

    if lumina_n is not None:
        rms_lum = compute_rms(lumina_n, obs_n, mask)
        si_lum, v_lum = measure_si_depth(grid, lumina_n)
        print(f"{'LUMINA best-fit':<25} {rms_lum:>8.4f} {si_lum:>11.1%} {v_lum:>12.0f}")
    print(f"{'='*65}")

    # ===== Plot =====
    fig, axes = plt.subplots(3, 1, figsize=(14, 14),
                              gridspec_kw={'height_ratios': [3, 3, 1.5]})
    fig.suptitle('SN 2011fe B-max: TARDIS vs LUMINA vs Observation', fontsize=15, fontweight='bold')

    # --- Panel 1: Full spectrum ---
    ax = axes[0]
    ax.plot(grid, obs_n, 'k-', lw=1.3, alpha=0.9, label='Observed (Pereira+2013)')
    ax.plot(grid, tref_n, 'b-', lw=0.9, alpha=0.5,
            label=f'TARDIS reference (RMS={rms_tref:.4f})')
    ax.plot(grid, tnew_n, 'r-', lw=1.0, alpha=0.7,
            label=f'TARDIS this work (RMS={rms_tnew:.4f})')
    if lumina_n is not None:
        rms_lum = compute_rms(lumina_n, obs_n, mask)
        ax.plot(grid, lumina_n, 'g-', lw=1.0, alpha=0.7,
                label=f'LUMINA best-fit (RMS={rms_lum:.4f})')

    ax.set_xlim(3500, 9000)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Normalized Flux', fontsize=11)
    ax.set_title('Full Optical Spectrum', fontsize=12)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Stats box
    stats = (f"TARDIS (this work):\n"
             f"  t_exp = 19 days\n"
             f"  v = 10000-25000 km/s\n"
             f"  30 shells, exponential density\n"
             f"  3-zone: Fe/Si/O\n"
             f"  100K pkts x 20 iter + 500K final\n"
             f"\nSi II 6355:\n"
             f"  Obs:   {si_obs:.1%}, {v_obs:.0f} km/s\n"
             f"  TARDIS ref: {si_tref:.1%}, {v_tref:.0f} km/s\n"
             f"  TARDIS new: {si_tnew:.1%}, {v_tnew:.0f} km/s")
    if lumina_n is not None:
        stats += f"\n  LUMINA: {si_lum:.1%}, {v_lum:.0f} km/s"
    ax.text(0.02, 0.97, stats, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    # --- Panel 2: Si II detail ---
    ax = axes[1]
    si_mask = (grid >= 5500) & (grid <= 7000)
    ax.plot(grid[si_mask], obs_n[si_mask], 'k-', lw=1.3, alpha=0.9, label='Observed')
    ax.plot(grid[si_mask], tref_n[si_mask], 'b-', lw=0.9, alpha=0.5, label='TARDIS reference')
    ax.plot(grid[si_mask], tnew_n[si_mask], 'r-', lw=1.0, alpha=0.7, label='TARDIS this work')
    if lumina_n is not None:
        ax.plot(grid[si_mask], lumina_n[si_mask], 'g-', lw=1.0, alpha=0.7, label='LUMINA best-fit')

    ax.axvline(6355, color='gray', ls='--', alpha=0.3, label='Si II 6355 rest')
    for v in [10000, 12000, 15000]:
        w = 6355 * (1 - v / 3e5)
        ax.axvline(w, color='orange', ls=':', alpha=0.3)
        ax.text(w, 0.08, f'{v//1000}k', fontsize=7, color='orange', ha='center')

    ax.set_xlim(5500, 7000)
    ax.set_ylabel('Normalized Flux', fontsize=11)
    ax.set_title('Si II 6355 Region Detail', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Residuals ---
    ax = axes[2]
    ax.plot(grid, tref_n - obs_n, 'b-', lw=0.7, alpha=0.5,
            label=f'TARDIS ref - Obs (RMS={rms_tref:.4f})')
    ax.plot(grid, tnew_n - obs_n, 'r-', lw=0.7, alpha=0.7,
            label=f'TARDIS new - Obs (RMS={rms_tnew:.4f})')
    if lumina_n is not None:
        ax.plot(grid, lumina_n - obs_n, 'g-', lw=0.7, alpha=0.7,
                label=f'LUMINA - Obs (RMS={rms_lum:.4f})')
    ax.axhline(0, color='gray', lw=0.5)
    ax.fill_between(grid, -0.05, 0.05, color='green', alpha=0.1, label='5% band')
    ax.set_xlim(3500, 9000)
    ax.set_ylim(-0.4, 0.4)
    ax.set_xlabel('Wavelength (A)', fontsize=11)
    ax.set_ylabel('Residual', fontsize=11)
    ax.set_title('Residuals vs Observed', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    outpath = os.path.join(TARDIS_DIR, "comparison_tardis_lumina_obs.png")
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {outpath}")
    plt.close()


if __name__ == '__main__':
    main()
