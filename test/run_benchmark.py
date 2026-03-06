#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
ELECTRON_MASS_MEV_C2 = 0.51099895

import RF_Track as rft
from lte2rft import main as lte2rft_main  # type: ignore
from sdds2rft import phase_space_from_sdds, macro_population_from_charge_pc


def run_cmd(cmd, cwd=None, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def extract_run_info(run_ele: Path):
    txt = run_ele.read_text()
    m_lte = re.search(r"lattice\s*=\s*([A-Za-z0-9_./-]+)", txt, re.IGNORECASE)
    m_bl = re.search(r"use_beamline\s*=\s*([A-Za-z0-9_]+)", txt, re.IGNORECASE)
    if not m_lte or not m_bl:
        raise RuntimeError(f"Could not parse lattice/use_beamline from {run_ele}")
    return m_lte.group(1), m_bl.group(1)


def sdds_col(sdds2stream: str, path: Path, col: str):
    out = run_cmd([sdds2stream, str(path), f"-columns={col}"])
    return np.asarray([float(x) for x in out.split() if x.strip()], dtype=float)


def sdds_param(sdds2stream: str, path: Path, name: str):
    out = run_cmd([sdds2stream, str(path), f"-parameter={name}"]).strip().splitlines()[0]
    return float(out)


def clean_dir_contents(path: Path):
    if not path.exists():
        return
    for child in path.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def run_elegant_case(
    elegant_dir: Path,
    run_ele: str,
    sdds2stream: str,
    rpn_defns: str,
    outdir: Path,
    tag: str,
    tmpdir: Path,
    bunch_charge_pc: float,
):
    env = dict(os.environ)
    env["RPN_DEFNS"] = rpn_defns
    run_src = elegant_dir / run_ele
    lte_name, _ = extract_run_info(run_src)
    lte_src = elegant_dir / lte_name
    run_dir = tmpdir / f"elegant_{tag}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_src, run_dir / run_src.name)
    shutil.copy2(lte_src, run_dir / lte_src.name)
    # Ensure wake-driving charge is explicit via CHARGE element in LTE.
    lte_run = run_dir / lte_src.name
    lte_txt = lte_run.read_text()
    total_c = bunch_charge_pc * 1e-12
    lte_txt_new, nsub = re.subn(
        r"(BNCH\s*:\s*CHARGE\s*,\s*TOTAL\s*=\s*)([-+0-9.eE]+)",
        rf"\g<1>{total_c:.16e}",
        lte_txt,
        count=1,
    )
    if nsub > 0:
        lte_run.write_text(lte_txt_new)
    shutil.copy2(elegant_dir / "pre_injector.sdds", run_dir / "pre_injector.sdds")
    wake_file = elegant_dir / "cband.sdds"
    if not wake_file.exists():
        wake_file = elegant_dir / "cwake.sdds"
    if wake_file.exists():
        shutil.copy2(wake_file, run_dir / "cband.sdds")

    run_cmd(["elegant", run_ele], cwd=run_dir, env=env)

    prefix = "run" if run_ele == "run.ele" else "run_wake"
    twi = run_dir / f"{prefix}.twi"
    sig = run_dir / f"{prefix}.sig"
    cen = run_dir / f"{prefix}.cen"
    watch = run_dir / ("exit_watch.out" if tag == "no_wake" else "exit_watch_wake.out")

    tw = pd.DataFrame({
        "S_m": sdds_col(sdds2stream, twi, "s"),
        "beta_x_m": sdds_col(sdds2stream, twi, "betax"),
        "alpha_x": sdds_col(sdds2stream, twi, "alphax"),
        "beta_y_m": sdds_col(sdds2stream, twi, "betay"),
        "alpha_y": sdds_col(sdds2stream, twi, "alphay"),
    })
    if cen.exists():
        s_c = sdds_col(sdds2stream, cen, "s")
        p0_c = sdds_col(sdds2stream, cen, "pCentral")
        d_c = sdds_col(sdds2stream, cen, "Cdelta")
        # Elegant pCentral is beta*gamma; convert to MeV/c.
        p_c = p0_c * (1.0 + d_c) * ELECTRON_MASS_MEV_C2
        cdf = pd.DataFrame({"S_m": s_c, "mean_P_MeV_c": p_c}).sort_values("S_m")
        tw = tw.merge(cdf, on="S_m", how="left")
        if tw["mean_P_MeV_c"].isna().all():
            tw["mean_P_MeV_c"] = sdds_param(sdds2stream, twi, "pCentral") * ELECTRON_MASS_MEV_C2
        else:
            tw["mean_P_MeV_c"] = tw["mean_P_MeV_c"].interpolate().bfill().ffill()
    else:
        tw["mean_P_MeV_c"] = sdds_param(sdds2stream, twi, "pCentral") * ELECTRON_MASS_MEV_C2
    sg = pd.DataFrame({
        "S_m": sdds_col(sdds2stream, sig, "s"),
        "emit_x_mm_mrad": sdds_col(sdds2stream, sig, "enx") * 1e6,
        "emit_y_mm_mrad": sdds_col(sdds2stream, sig, "eny") * 1e6,
    })
    tw = tw.merge(sg, on="S_m", how="left")
    tw["emit_x_mm_mrad"] = tw["emit_x_mm_mrad"].interpolate().bfill().ffill()
    tw["emit_y_mm_mrad"] = tw["emit_y_mm_mrad"].interpolate().bfill().ffill()
    tw.to_csv(outdir / f"elegant_{tag}_along_s.csv", index=False)

    # Save Elegant phase space with RF-Track-compatible units: mm, mrad, mm/c, MeV/c.
    Min, _ = phase_space_from_sdds(run_dir / "pre_injector.sdds", sdds2stream)
    Mout, _ = phase_space_from_sdds(watch, sdds2stream)
    # Ensure stored longitudinal coordinate is explicitly relative for plotting.
    Min[:, 4] -= np.mean(Min[:, 4])
    Mout[:, 4] -= np.mean(Mout[:, 4])
    np.savetxt(outdir / f"elegant_{tag}_phase_initial.txt", Min)
    np.savetxt(outdir / f"elegant_{tag}_phase_final.txt", Mout)


def run_rft_case(
    elegant_dir: Path,
    run_ele: str,
    sdds2stream: str,
    outdir: Path,
    tag: str,
    wake_on: bool,
    bunch_charge_pc: float,
    tmpdir: Path,
):
    run_path = elegant_dir / run_ele
    lte_name, beamline = extract_run_info(run_path)
    lte_path = elegant_dir / lte_name

    gen_py = tmpdir / f"generated_{tag}.py"
    map_json = tmpdir / f"mapping_{tag}.json"
    warn_txt = tmpdir / f"warnings_{tag}.txt"

    # call translator CLI-style
    argv_bak = sys.argv
    sys.argv = [
        "lte2rft.py",
        "--lte", str(lte_path),
        "--beamline", beamline,
        "--out-py", str(gen_py),
        "--out-json", str(map_json),
        "--warnings", str(warn_txt),
    ]
    try:
        lte2rft_main()
    finally:
        sys.argv = argv_bak

    import importlib.util
    spec = importlib.util.spec_from_file_location(f"gen_{tag}", str(gen_py))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    phase, p_ref = phase_space_from_sdds(elegant_dir / "pre_injector.sdds", sdds2stream)
    pop = macro_population_from_charge_pc(bunch_charge_pc, -1.0, len(phase))

    lat = mod.build_lattice(
        p_ref_mev_c=p_ref,
        charge_sign=-1.0,
        quad_sign=+1.0,
        wake_on=wake_on,
        wake_a=6.6e-3,
        wake_g=15.495e-3,
        wake_lcell=17.495e-3,
    )
    # RF-Track native workflow: autophase structures with a reference particle.
    pref = rft.Bunch6d(rft.electronmass, pop, -1.0, np.array([0, 0, 0, 0, 0, p_ref], dtype=float))
    lat.autophase(pref)
    b0 = rft.Bunch6d(rft.electronmass, pop, -1.0, phase)
    b1 = lat.track(rft.Bunch6d(rft.electronmass, pop, -1.0, phase))

    # Use relative arrival time (dt) for consistent longitudinal phase-space comparison.
    M0 = np.asarray(b0.get_phase_space("%x %xp %y %yp %dt %Pc"), dtype=float)
    M1 = np.asarray(b1.get_phase_space("%x %xp %y %yp %dt %Pc"), dtype=float)
    # Some RF-Track workflows may still carry global arrival-time offsets; remove explicitly.
    M0[:, 4] -= np.mean(M0[:, 4])
    M1[:, 4] -= np.mean(M1[:, 4])
    np.savetxt(outdir / f"rft_{tag}_phase_initial.txt", M0)
    np.savetxt(outdir / f"rft_{tag}_phase_final.txt", M1)

    tt = np.asarray(lat.get_transport_table("%S %beta_x %alpha_x %beta_y %alpha_y %emitt_x %emitt_y %mean_P %mean_Ekin"), dtype=float)
    df = pd.DataFrame(tt, columns=["S_m", "beta_x_m", "alpha_x", "beta_y_m", "alpha_y", "emit_x_mm_mrad", "emit_y_mm_mrad", "mean_P_MeV_c", "mean_Ekin_MeV"])
    # pyExample11 uses %emitt_x/%emitt_y as normalized emittance [mm.mrad].
    df.to_csv(outdir / f"rft_{tag}_along_s.csv", index=False)

def main():
    ap = argparse.ArgumentParser(description="Run elegant and RF-Track no-wake/with-wake benchmarks")
    ap.add_argument("--rpn-defns", default="/Users/liuxg/Projects/SDDS/defns.rpn")
    ap.add_argument("--sdds2stream", default="/Users/liuxg/Projects/SDDS/bin/Darwin-arm64/sdds2stream")
    ap.add_argument("--bunch-charge-pc", type=float, default=100.0)
    ap.add_argument("--elegant-charge-pc", type=float, default=None, help="If unset, uses --bunch-charge-pc")
    args = ap.parse_args()

    elegant_dir = ROOT / "elegant"
    outdir = ROOT / "test" / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    clean_dir_contents(outdir)
    tmpdir = outdir / "_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)

    elegant_charge_pc = args.bunch_charge_pc if args.elegant_charge_pc is None else args.elegant_charge_pc
    run_elegant_case(
        elegant_dir,
        "run.ele",
        args.sdds2stream,
        args.rpn_defns,
        outdir,
        "no_wake",
        tmpdir,
        bunch_charge_pc=elegant_charge_pc,
    )
    run_elegant_case(
        elegant_dir,
        "run_wake.ele",
        args.sdds2stream,
        args.rpn_defns,
        outdir,
        "with_wake",
        tmpdir,
        bunch_charge_pc=elegant_charge_pc,
    )

    run_rft_case(
        elegant_dir,
        "run.ele",
        args.sdds2stream,
        outdir,
        "no_wake",
        wake_on=False,
        bunch_charge_pc=args.bunch_charge_pc,
        tmpdir=tmpdir,
    )
    run_rft_case(
        elegant_dir,
        "run_wake.ele",
        args.sdds2stream,
        outdir,
        "with_wake",
        wake_on=True,
        bunch_charge_pc=args.bunch_charge_pc,
        tmpdir=tmpdir,
    )
    shutil.rmtree(tmpdir, ignore_errors=True)

    print(f"Saved benchmark outputs in: {outdir}")


if __name__ == "__main__":
    main()
