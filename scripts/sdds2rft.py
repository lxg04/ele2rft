#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

import numpy as np

CLIGHT = 299792458.0
E_CHARGE = 1.602176634e-19
ELECTRON_MASS_MEV_C2 = 0.51099895


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{p.stderr}")
    return p.stdout


def _col(sdds2stream: str, sdds: Path, name: str):
    out = _run([sdds2stream, str(sdds), f"-columns={name}"])
    vals = []
    for line in out.splitlines():
        s = line.strip()
        if s:
            vals.append(float(s))
    return vals


def phase_space_from_sdds(sdds_path: Path, sdds2stream: str):
    x = [v * 1e3 for v in _col(sdds2stream, sdds_path, "x")]
    xp = [v * 1e3 for v in _col(sdds2stream, sdds_path, "xp")]
    y = [v * 1e3 for v in _col(sdds2stream, sdds_path, "y")]
    yp = [v * 1e3 for v in _col(sdds2stream, sdds_path, "yp")]
    t_raw = _col(sdds2stream, sdds_path, "t")
    t0 = float(np.mean(t_raw)) if len(t_raw) else 0.0
    # RF-Track uses bunch time coordinate as relative dt; center SDDS absolute time.
    t = [(v - t0) * CLIGHT * 1e3 for v in t_raw]
    # Elegant SDDS p is beta*gamma (dimensionless); RF-Track expects MeV/c.
    p = [v * ELECTRON_MASS_MEV_C2 for v in _col(sdds2stream, sdds_path, "p")]
    n = len(x)
    if not all(len(v) == n for v in [xp, y, yp, t, p]):
        raise RuntimeError("Inconsistent SDDS column lengths")
    phase = np.asarray([[x[i], xp[i], y[i], yp[i], t[i], p[i]] for i in range(n)], dtype=float)
    p_ref = float(np.mean(p))
    return phase, p_ref


def macro_population_from_charge_pc(charge_pc: float, charge_sign: float, n_macros: int):
    if n_macros <= 0 or charge_sign == 0:
        return 0.0
    charge_c = charge_pc * 1e-12
    # Bunch6d(..., population, ..., phase_matrix) expects total real particles in bunch.
    return abs(charge_c) / (E_CHARGE * abs(charge_sign))


def main():
    ap = argparse.ArgumentParser(description="Convert SDDS beam to RF-Track Bunch6d phase space text")
    ap.add_argument("--sdds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sdds2stream", default="/Users/liuxg/Projects/SDDS/bin/Darwin-arm64/sdds2stream")
    args = ap.parse_args()

    phase, pref = phase_space_from_sdds(Path(args.sdds), args.sdds2stream)
    np.savetxt(args.out, phase)
    print(f"Saved {args.out} with shape={phase.shape}, p_ref={pref:.9f} MeV/c")


if __name__ == "__main__":
    main()
