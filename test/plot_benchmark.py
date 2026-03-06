#!/usr/bin/env python3
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "test" / "results"


def _phase_overlay_axes(ax, Me, Mr, title):
    ax[0].scatter(Me[:, 0], Me[:, 1], s=2, alpha=0.35, c="tab:blue", label="Elegant")
    ax[0].scatter(Mr[:, 0], Mr[:, 1], s=2, alpha=0.35, c="tab:orange", label="RF-Track")
    ax[0].set_title(f"{title}: x-x'")
    ax[0].set_xlabel("x [mm]")
    ax[0].set_ylabel("xp [mrad]")
    ax[1].scatter(Me[:, 2], Me[:, 3], s=2, alpha=0.35, c="tab:blue", label="Elegant")
    ax[1].scatter(Mr[:, 2], Mr[:, 3], s=2, alpha=0.35, c="tab:orange", label="RF-Track")
    ax[1].set_title(f"{title}: y-y'")
    ax[1].set_xlabel("y [mm]")
    ax[1].set_ylabel("yp [mrad]")
    Ee = np.sqrt(Me[:, 5] ** 2 + 0.51099895**2) - 0.51099895
    Er = np.sqrt(Mr[:, 5] ** 2 + 0.51099895**2) - 0.51099895
    # Plot longitudinal phase space using relative time coordinate for both codes.
    dte = Me[:, 4] - np.mean(Me[:, 4])
    dtr = Mr[:, 4] - np.mean(Mr[:, 4])
    ax[2].scatter(dte, Ee, s=2, alpha=0.35, c="tab:blue", label="Elegant")
    ax[2].scatter(dtr, Er, s=2, alpha=0.35, c="tab:orange", label="RF-Track")
    ax[2].set_title(f"{title}: dt-E")
    ax[2].set_xlabel("dt [mm/c]")
    ax[2].set_ylabel("Ekin [MeV]")
    ax[0].legend(fontsize=8, loc="best")


def main():
    eno = pd.read_csv(RES / "elegant_no_wake_along_s.csv")
    eww = pd.read_csv(RES / "elegant_with_wake_along_s.csv")

    rno = pd.read_csv(RES / "rft_no_wake_along_s.csv")
    rww = pd.read_csv(RES / "rft_with_wake_along_s.csv")

    # beta/alpha/energy/normalized emittance along s
    fig, axs = plt.subplots(4, 1, figsize=(11, 15), sharex=True)
    axs[0].plot(eno.S_m, eno.beta_x_m, 'k-', lw=2, label='Elegant no wake beta_x')
    axs[0].plot(eno.S_m, eno.beta_y_m, 'k--', lw=2, label='Elegant no wake beta_y')
    axs[0].plot(rno.S_m, rno.beta_x_m, 'b-', lw=1.8, label='RFT no wake beta_x')
    axs[0].plot(rno.S_m, rno.beta_y_m, 'b--', lw=1.8, label='RFT no wake beta_y')
    axs[0].plot(rww.S_m, rww.beta_x_m, 'r-', lw=1.5, label='RFT with wake beta_x')
    axs[0].plot(rww.S_m, rww.beta_y_m, 'r--', lw=1.5, label='RFT with wake beta_y')
    axs[0].set_ylabel('beta [m]')
    axs[0].grid(alpha=0.3)
    axs[0].legend(ncol=2, fontsize=8)

    axs[1].plot(eno.S_m, eno.alpha_x, 'k-', lw=2, label='Elegant no wake alpha_x')
    axs[1].plot(eno.S_m, eno.alpha_y, 'k--', lw=2, label='Elegant no wake alpha_y')
    axs[1].plot(rno.S_m, rno.alpha_x, 'b-', lw=1.8, label='RFT no wake alpha_x')
    axs[1].plot(rno.S_m, rno.alpha_y, 'b--', lw=1.8, label='RFT no wake alpha_y')
    axs[1].plot(rww.S_m, rww.alpha_x, 'r-', lw=1.5, label='RFT with wake alpha_x')
    axs[1].plot(rww.S_m, rww.alpha_y, 'r--', lw=1.5, label='RFT with wake alpha_y')
    axs[1].set_ylabel('alpha')
    axs[1].grid(alpha=0.3)
    axs[1].legend(ncol=2, fontsize=8)

    axs[2].plot(eno.S_m, eno.mean_P_MeV_c, 'k-', lw=2, label='Elegant no wake P')
    axs[2].plot(eww.S_m, eww.mean_P_MeV_c, 'k--', lw=2, label='Elegant with wake P')
    axs[2].plot(rno.S_m, rno.mean_P_MeV_c, 'b-', lw=1.8, label='RFT no wake P')
    axs[2].plot(rww.S_m, rww.mean_P_MeV_c, 'r-', lw=1.5, label='RFT with wake P')
    axs[2].set_ylabel('mean P [MeV/c]')
    axs[2].grid(alpha=0.3)
    axs[2].legend(fontsize=8)
    axs[2].ticklabel_format(style='plain', axis='y', useOffset=False)
    sf = ScalarFormatter(useOffset=False)
    sf.set_scientific(False)
    axs[2].yaxis.set_major_formatter(sf)

    axs[3].plot(eno.S_m, eno.emit_x_mm_mrad, 'k-', lw=2, label='Elegant no wake enx')
    axs[3].plot(eno.S_m, eno.emit_y_mm_mrad, 'k--', lw=2, label='Elegant no wake eny')
    axs[3].plot(eww.S_m, eww.emit_x_mm_mrad, color='0.4', lw=2, label='Elegant with wake enx')
    axs[3].plot(eww.S_m, eww.emit_y_mm_mrad, color='0.4', ls='--', lw=2, label='Elegant with wake eny')
    axs[3].plot(rno.S_m, rno.emit_x_mm_mrad, 'b-', lw=1.6, label='RFT no wake enx')
    axs[3].plot(rno.S_m, rno.emit_y_mm_mrad, 'b--', lw=1.6, label='RFT no wake eny')
    axs[3].plot(rww.S_m, rww.emit_x_mm_mrad, 'r-', lw=1.3, label='RFT with wake enx')
    axs[3].plot(rww.S_m, rww.emit_y_mm_mrad, 'r--', lw=1.3, label='RFT with wake eny')
    axs[3].set_xlabel('S [m]')
    axs[3].set_ylabel('norm emit [mm mrad]')
    axs[3].grid(alpha=0.3)
    axs[3].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / 'benchmark_optics_energy_along_s.png', dpi=180)
    plt.close(fig)

    E0 = np.loadtxt(RES / 'elegant_no_wake_phase_initial.txt')
    E1 = np.loadtxt(RES / 'elegant_no_wake_phase_final.txt')
    E2 = np.loadtxt(RES / 'elegant_with_wake_phase_final.txt')
    R0 = np.loadtxt(RES / 'rft_no_wake_phase_initial.txt')
    R1 = np.loadtxt(RES / 'rft_no_wake_phase_final.txt')
    R2 = np.loadtxt(RES / 'rft_with_wake_phase_final.txt')

    fig, axs = plt.subplots(3, 3, figsize=(13, 12))
    _phase_overlay_axes(axs[0], E0, R0, 'Initial')
    _phase_overlay_axes(axs[1], E1, R1, 'Final no wake')
    _phase_overlay_axes(axs[2], E2, R2, 'Final with wake')
    fig.tight_layout()
    fig.savefig(RES / 'benchmark_phase_space_compare.png', dpi=180)
    plt.close(fig)

    print(f"Saved plots in {RES}")


if __name__ == '__main__':
    main()
