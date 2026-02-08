#!/usr/bin/env python3
"""
Run TARDIS simulation for SN 2011fe at B-maximum.

3-zone stratified composition:
  Core  (v_inner -> v_core): Fe-rich (IGE products)
  Wall  (v_core -> v_wall):  Si-rich (IME products)
  Outer (v_wall -> v_outer): O-rich  (unburned material)

Usage:
  conda run -n tardis python run_sn2011fe.py
  conda run -n tardis python run_sn2011fe.py --quick   # Fast test (1K pkts)
"""
import os
import sys
import time
import argparse
import numpy as np

# ===== Physical parameters for SN 2011fe at B-max =====
T_EXP_DAYS = 19.0           # Days since explosion (Nugent+2011)
LOG_L_LSUN = 9.44           # log10(L/Lsun) ~ 10^43 erg/s (Pereira+2013)
V_INNER = 10000.0            # Inner boundary (km/s)
V_OUTER = 25000.0            # Outer boundary (km/s)
N_SHELLS = 30

# Density: exponential profile
# rho(v) = rho_0 * exp(-v/v_0) at t = time_0
# Scaled to t_exp by (t_0/t_exp)^3
RHO_0 = 1.0e-10             # g/cm^3 at t_0 = 1 day, v_0
V_0 = 10000.0                # Reference velocity (km/s)

# 3-zone boundaries
V_CORE = 12000.0             # Core/wall boundary (km/s)
V_WALL = 18000.0             # Wall/outer boundary (km/s)

# Zone compositions (mass fractions)
# Core: Fe-rich (iron-group elements)
CORE = {'C': 0.00, 'O': 0.05, 'Si': 0.05, 'S': 0.05, 'Ca': 0.03,
        'Fe': 0.55, 'Co': 0.05, 'Ni': 0.10, 'Mg': 0.02, 'Ar': 0.00,
        'Na': 0.00, 'Ti': 0.01, 'Cr': 0.02, 'Mn': 0.01, 'Ne': 0.06}
# Wall: Si-rich (intermediate-mass elements)
WALL = {'C': 0.02, 'O': 0.15, 'Si': 0.45, 'S': 0.15, 'Ca': 0.05,
        'Fe': 0.05, 'Co': 0.02, 'Ni': 0.02, 'Mg': 0.04, 'Ar': 0.02,
        'Na': 0.00, 'Ti': 0.01, 'Cr': 0.01, 'Mn': 0.01, 'Ne': 0.00}
# Outer: O-rich (unburned)
OUTER = {'C': 0.10, 'O': 0.65, 'Si': 0.02, 'S': 0.02, 'Ca': 0.01,
         'Fe': 0.01, 'Co': 0.01, 'Ni': 0.01, 'Mg': 0.05, 'Ar': 0.01,
         'Na': 0.01, 'Ti': 0.00, 'Cr': 0.00, 'Mn': 0.00, 'Ne': 0.10}

# Atomic data
ATOM_DATA = os.path.expanduser("~/kurucz_cd23_chianti_H_He.h5")

# Observed spectrum for comparison
OBS_FILE = os.path.expanduser(
    "~/BACKUP/Eunha.A1/Claude/Lumina-sn/data/sn2011fe/sn2011fe_observed_Bmax.csv")

# LUMINA best-fit for comparison
LUMINA_DIR = os.path.expanduser("~/BACKUP/Eunha.A1/Claude/Lumina-sn")


def generate_abundance_csv(outpath):
    """Write per-shell abundance CSV for TARDIS custom_composition format.

    Format: whitespace-delimited, header row with element symbols,
    then a blank/comment row (skip_rows=[1]), then N_SHELLS data rows.
    """
    dv = (V_OUTER - V_INNER) / N_SHELLS

    # All elements we define (sorted alphabetically)
    elements = sorted(set(list(CORE.keys()) + list(WALL.keys()) + list(OUTER.keys())))

    with open(outpath, 'w') as f:
        # Header
        f.write(" ".join(elements) + "\n")
        # Blank row (TARDIS skips row index 1)
        f.write("\n")
        # Per-shell mass fractions
        for i in range(N_SHELLS):
            vi = V_INNER + i * dv
            vo = V_INNER + (i + 1) * dv
            v_mid = (vi + vo) / 2.0

            if v_mid < V_CORE:
                zone = CORE
            elif v_mid < V_WALL:
                zone = WALL
            else:
                zone = OUTER

            vals = [f"{zone.get(el, 0.0):.4f}" for el in elements]
            f.write(" ".join(vals) + "\n")

    print(f"  Abundance CSV: {outpath}")
    print(f"  Zones: Core (<{V_CORE}), Wall (<{V_WALL}), Outer (>{V_WALL})")


def generate_density_csv(outpath):
    """Write custom density CSV file for TARDIS."""
    dv = (V_OUTER - V_INNER) / N_SHELLS
    t_0 = 86400.0  # 1 day in seconds

    with open(outpath, 'w') as f:
        # TARDIS custom density format: velocity (km/s), density (g/cm^3) at time t_0
        f.write(f"t_0 = {t_0:.1f} s\n")
        f.write("velocity density\n")
        for i in range(N_SHELLS + 1):
            v = V_INNER + i * dv
            # Exponential density at t_0
            rho = RHO_0 * np.exp(-(v - V_INNER) / V_0)
            f.write(f"{v:.1f} {rho:.6e}\n")

    print(f"  Density CSV: {outpath}")


def write_config_yml(outpath, abundance_file, n_packets, n_iter, last_packets):
    """Write TARDIS YAML configuration."""
    config = f"""tardis_config_version: v1.0

supernova:
    luminosity_requested: {LOG_L_LSUN} log_lsun
    time_explosion: {T_EXP_DAYS} day

atom_data: {ATOM_DATA}

model:
    structure:
        type: specific
        velocity:
            start: {V_INNER:.0f} km/s
            stop: {V_OUTER:.0f} km/s
            num: {N_SHELLS}
        density:
            type: exponential
            time_0: 1 day
            rho_0: {RHO_0:.2e} g/cm^3
            v_0: {V_0:.0f} km/s
    abundances:
        type: file
        filetype: custom_composition
        filename: {abundance_file}

plasma:
    ionization: nebular
    excitation: dilute-lte
    radiative_rates_type: dilute-blackbody
    line_interaction_type: macroatom

montecarlo:
    seed: 23111963
    no_of_packets: {n_packets:.1e}
    iterations: {n_iter}
    last_no_of_packets: {last_packets:.1e}
    no_of_virtual_packets: 10
    convergence_strategy:
        type: damped
        damping_constant: 0.5
        threshold: 0.05
        lock_t_inner_cycles: 1
        t_inner_update_exponent: -0.5

spectrum:
    start: 500 angstrom
    stop: 20000 angstrom
    num: 10000
"""
    with open(outpath, 'w') as f:
        f.write(config)
    print(f"  Config: {outpath}")


def run_tardis_sim(config_path):
    """Run TARDIS and return simulation object."""
    from tardis import run_tardis as _run_tardis

    sim = _run_tardis(
        config_path,
        virtual_packet_logging=True,
        show_convergence_plots=False,
        show_progress_bars=True,
        log_level="WARNING",
        display_logging_widget=False,
    )
    return sim


def save_spectrum(sim, outpath):
    """Extract and save TARDIS spectrum to CSV."""
    ss = sim.spectrum_solver

    # Prefer virtual packets (lower noise)
    sp = ss.spectrum_virtual_packets
    wave = sp.wavelength.value       # Angstrom (descending order from TARDIS)
    flux = sp.luminosity_density_lambda.value  # erg/s/A

    # Sort by wavelength (ascending)
    idx = np.argsort(wave)
    wave = wave[idx]
    flux = flux[idx]

    with open(outpath, 'w') as f:
        f.write("wavelength_A,flux_erg_s_A\n")
        for w, fl in zip(wave, flux):
            f.write(f"{w:.2f},{fl:.6e}\n")
    print(f"  Spectrum saved: {outpath} ({len(wave)} bins)")
    return wave, flux


def plot_comparison(tardis_wave, tardis_flux, outpath="sn2011fe_tardis_comparison.png"):
    """Plot TARDIS spectrum vs observed SN 2011fe."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                              gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle('TARDIS SN 2011fe B-max: Model vs Observation', fontsize=14, fontweight='bold')

    # Common grid
    grid = np.arange(3500, 9001, 5.0)

    # Normalize TARDIS
    tardis_i = np.interp(grid, tardis_wave, tardis_flux)
    opt = (grid >= 4000) & (grid <= 7000)
    peak_t = tardis_i[opt].max()
    tardis_n = tardis_i / peak_t if peak_t > 0 else tardis_i

    # Load observed
    obs_n = None
    if os.path.exists(OBS_FILE):
        obs = np.genfromtxt(OBS_FILE, delimiter=',', names=True)
        obs_i = np.interp(grid, obs['wavelength_angstrom'], obs['flux_erg_s_cm2_angstrom'])
        peak_o = obs_i[opt].max()
        obs_n = obs_i / peak_o if peak_o > 0 else obs_i

    # Load LUMINA best-fit if available
    lumina_n = None
    lumina_refine = os.path.join(LUMINA_DIR, "fit_refine_spectrum.png")  # just check existence
    lumina_csv = None
    for candidate in ["fit_results_refine_final.csv", "fit_results_final.csv"]:
        path = os.path.join(LUMINA_DIR, candidate)
        if os.path.exists(path):
            lumina_csv = path
            break

    # Panel 1: Spectra
    ax = axes[0]
    if obs_n is not None:
        ax.plot(grid, obs_n, 'k-', alpha=0.8, lw=1.2, label='Observed (Pereira+2013)')
    ax.plot(grid, tardis_n, 'r-', alpha=0.7, lw=1.0, label='TARDIS (this work)')
    ax.set_xlim(3500, 9000)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Normalized Flux')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Stats box
    stats = (f"TARDIS SN 2011fe B-max\n"
             f"t_exp = {T_EXP_DAYS:.0f} days\n"
             f"log L = {LOG_L_LSUN}\n"
             f"v_inner = {V_INNER:.0f} km/s\n"
             f"v_outer = {V_OUTER:.0f} km/s\n"
             f"Core (<{V_CORE:.0f}): Fe-rich\n"
             f"Wall (<{V_WALL:.0f}): Si-rich\n"
             f"Outer: O-rich")
    ax.text(0.02, 0.97, stats, transform=ax.transAxes, fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    # RMS
    if obs_n is not None:
        mask = obs_n > 0.05
        rms = np.sqrt(np.mean((tardis_n[mask] - obs_n[mask])**2))
        ax.set_title(f'Full Optical Spectrum (RMS = {rms:.4f})')
    else:
        ax.set_title('Full Optical Spectrum')

    # Panel 2: Residual
    ax = axes[1]
    if obs_n is not None:
        res = tardis_n - obs_n
        ax.plot(grid, res, 'r-', alpha=0.7, lw=0.8, label=f'TARDIS - Obs')
        ax.fill_between(grid, -0.05, 0.05, color='green', alpha=0.1, label='5% band')
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xlim(3500, 9000)
    ax.set_ylim(-0.4, 0.4)
    ax.set_xlabel('Wavelength (A)')
    ax.set_ylabel('Residual')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    print(f"  Plot saved: {outpath}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run TARDIS for SN 2011fe at B-max")
    parser.add_argument('--quick', action='store_true',
                        help='Quick test with 1K packets x 5 iters')
    parser.add_argument('--packets', type=float, default=1e5,
                        help='Number of MC packets per iteration (default: 1e5)')
    parser.add_argument('--iterations', type=int, default=20,
                        help='Number of iterations (default: 20)')
    parser.add_argument('--last-packets', type=float, default=5e5,
                        help='Packets for final iteration (default: 5e5)')
    args = parser.parse_args()

    if args.quick:
        n_packets = 1e3
        n_iter = 5
        last_packets = 5e3
    else:
        n_packets = args.packets
        n_iter = args.iterations
        last_packets = args.last_packets

    print("=" * 70)
    print("TARDIS SN 2011fe at B-maximum")
    print("=" * 70)
    print(f"  t_exp = {T_EXP_DAYS} days")
    print(f"  log L = {LOG_L_LSUN} log_lsun")
    print(f"  v_inner = {V_INNER:.0f} km/s, v_outer = {V_OUTER:.0f} km/s")
    print(f"  Shells = {N_SHELLS}")
    print(f"  Packets = {n_packets:.0e} x {n_iter} iters, last = {last_packets:.0e}")
    print()

    basedir = os.path.dirname(os.path.abspath(__file__))

    # Generate input files
    print("Generating input files...")
    abund_file = os.path.join(basedir, "abundances.csv")
    density_file = os.path.join(basedir, "density.csv")
    config_file = os.path.join(basedir, "tardis_config.yml")

    generate_abundance_csv(abund_file)
    write_config_yml(config_file, abund_file, n_packets, n_iter, last_packets)

    # Run TARDIS
    print(f"\nRunning TARDIS...")
    t0 = time.time()
    sim = run_tardis_sim(config_file)
    elapsed = time.time() - t0
    print(f"  TARDIS completed in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Extract results
    print(f"\nExtracting results...")

    # T_inner
    try:
        t_inner = sim.simulation_state.t_inner.value
        print(f"  T_inner = {t_inner:.0f} K")
    except Exception as e:
        print(f"  T_inner: {e}")

    # Save spectrum
    spec_file = os.path.join(basedir, "tardis_spectrum_sn2011fe.csv")
    wave, flux = save_spectrum(sim, spec_file)

    # Plot
    plot_file = os.path.join(basedir, "sn2011fe_tardis_comparison.png")
    plot_comparison(wave, flux, plot_file)

    print(f"\nDone!")

    # Explicit cleanup to avoid segfault during Python shutdown.
    # Numba JIT-compiled objects inside TARDIS can cause a segfault
    # when the garbage collector runs at interpreter exit.
    del sim
    import gc
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
