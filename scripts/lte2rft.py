#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path


def split_csv_top(text: str):
    out, buf, dep, ins = [], [], 0, False
    for ch in text:
        if ch == '"':
            ins = not ins
            buf.append(ch)
        elif not ins and ch == '(':
            dep += 1
            buf.append(ch)
        elif not ins and ch == ')':
            dep -= 1
            buf.append(ch)
        elif not ins and dep == 0 and ch == ',':
            out.append(''.join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append(''.join(buf).strip())
    return [x for x in out if x]


def parse_params(text: str):
    d = {}
    for p in split_csv_top(text):
        if '=' not in p:
            continue
        k, v = p.split('=', 1)
        d[k.strip().upper()] = v.strip()
    return d


def parse_lte(path: Path):
    elems, lines = {}, {}
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith('!') or ':' not in s:
            continue
        name, rhs = s.split(':', 1)
        name = name.strip().upper()
        rhs = rhs.strip()
        if rhs.upper().startswith('LINE='):
            m = re.search(r"LINE\s*=\s*\((.*)\)\s*$", rhs, re.IGNORECASE)
            if m:
                lines[name] = [x.strip().upper() for x in split_csv_top(m.group(1))]
            continue
        parts = split_csv_top(rhs)
        etype = parts[0].strip().upper()
        params = parse_params(','.join(parts[1:])) if len(parts) > 1 else {}
        elems[name] = {'type': etype, 'params': params}
    return elems, lines


def choose_line(lines: dict, beamline: str | None):
    if beamline:
        key = beamline.upper()
        if key not in lines:
            raise RuntimeError(f"Beamline not found: {beamline}")
        return key
    if not lines:
        raise RuntimeError("No LINE definitions found")
    return list(lines.keys())[-1]


def expand_line(name: str, lines: dict):
    out, stack = [], [name.upper()]
    while stack:
        cur = stack.pop()
        if cur in lines:
            stack.extend(reversed(lines[cur]))
        else:
            out.append(cur)
    return out


def ctor_for(elem_name: str, elem: dict):
    t = elem['type']
    p = elem['params']
    if t == 'DRIF':
        return f"rft.Drift({float(p.get('L','0'))})", None
    if t == 'QUAD':
        l = float(p.get('L', '0')); k1 = float(p.get('K1', '0'))
        # Use P_Q=np.nan so RF-Track updates rigidity during autophase/tracking.
        return f"rft.Quadrupole({l}, np.nan, quad_sign*({k1}))", None
    if t == 'SBEN':
        l = float(p.get('L', '0')); a = float(p.get('ANGLE', '0')); e1 = float(p.get('E1', '0')); e2 = float(p.get('E2', '0'))
        return f"_build_sbend({l}, {a}, p_ref_mev_c_over_q, {e1}, {e2})", None
    if t == 'RBEN':
        l = float(p.get('L', '0')); a = float(p.get('ANGLE', '0')); e1 = float(p.get('E1', '0')); e2 = float(p.get('E2', '0'))
        return f"_build_rbend({l}, {a}, p_ref_mev_c_over_q, {e1}, {e2})", "RBEN mapped via compatibility helper"
    if t == 'RFCW':
        l = float(p.get('L', '0'))
        v = float(p.get('VOLT', '0'))
        f = float(p.get('FREQ', '0'))
        ph = float(p.get('PHASE', '0'))
        cl = float(p.get('CELL_LENGTH', p.get('LCELL', '0')))
        return f"_build_rfcw({l}, {cl}, {v}, {f}, {ph}, wake_on, wake_a, wake_g, wake_lcell)", "RFCW mapped to TW_Structure"
    if t in {'MARK', 'MONI'}:
        return "rft.Bpm()", None
    if t in {'HKICK', 'VKICK', 'KICK'}:
        return "rft.Corrector()", f"{t} mapped to Corrector() placeholder"
    return None, f"Unsupported element: {elem_name} {t} {p}"


def generate_py(expanded, elems, out_py: Path):
    lines = []
    lines += ["import RF_Track as rft", "import numpy as np", ""]
    lines += [
        "def _build_sbend(L, angle, p_over_q, e1, e2):",
        "    try:",
        "        return rft.SBend(L, angle, p_over_q, e1, e2)",
        "    except TypeError:",
        "        return rft.SBend(L, angle, p_over_q)",
        "",
        "def _build_rbend(L, angle, p_over_q, e1, e2):",
        "    if hasattr(rft, 'RBend'):",
        "        try:",
        "            return rft.RBend(L, angle, p_over_q, e1, e2)",
        "        except TypeError:",
        "            return rft.RBend(L, angle, p_over_q)",
        "    return _build_sbend(L, angle, p_over_q, e1, e2)",
        "",
        "def _build_rfcw(L, cell_length, volt_V, freq_Hz, phase_deg, wake_on, wake_a, wake_g, wake_lcell):",
        "    if L <= 0:",
        "        return rft.Drift(0.0)",
        "    if freq_Hz == 0 or volt_V == 0:",
        "        return rft.Drift(L)",
        "    # RFCW -> native analytic TW_Structure (no field-map file required).",
        "    # Use effective gradient from integrated voltage over element length.",
        "    a0 = float(volt_V / L)",
        "    if cell_length and cell_length > 0:",
        "        n_cells = float(L / cell_length)",
        "        ph_adv = 2.0 * np.pi * cell_length * freq_Hz / rft.clight",
        "    else:",
        "        n_cells = 1.0",
        "        ph_adv = 2.0 * np.pi / 3.0",
        "    rf = rft.TW_Structure(a0, 0, freq_Hz, ph_adv, n_cells)",
        "    # Elegant RFCA/RFCW convention: PHASE=90 deg is on-crest acceleration.",
        "    # RF-Track (with autophase) uses phid=0 deg as on-crest, hence -90 deg shift.",
        "    rf.set_phid(phase_deg - 90.0)",
        "    rf.set_nsteps(max(50, int(L * 250)))",
        "    if hasattr(rf, 'set_tt_nsteps'):",
        "        rf.set_tt_nsteps(max(20, int(L * 200)))",
        "    if wake_on and hasattr(rft, 'ShortRangeWakefield'):",
        "        srwf = rft.ShortRangeWakefield(wake_a, wake_g, wake_lcell)",
        "        rf.add_collective_effect(srwf)",
        "        rf.set_cfx_nsteps(10)",
        "    return rf",
        "",
        "def build_lattice(p_ref_mev_c, charge_sign=-1.0, quad_sign=-1.0, wake_on=False, wake_a=6.6e-3, wake_g=15.495e-3, wake_lcell=17.495e-3):",
        "    p_ref_mev_c_over_q = p_ref_mev_c / charge_sign if charge_sign != 0 else p_ref_mev_c",
        "    lat = rft.Lattice()",
    ]
    for n in expanded:
        e = elems.get(n)
        if e is None:
            continue
        c, _ = ctor_for(n, e)
        if c is not None:
            lines.append(f"    lat.append({c})  # {n}:{e['type']}")
    lines += ["    return lat", ""]
    out_py.write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description='Translate LTE into RF-Track lattice builder module')
    ap.add_argument('--lte', required=True)
    ap.add_argument('--beamline', default=None)
    ap.add_argument('--out-py', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--warnings', required=True)
    args = ap.parse_args()

    elems, lines = parse_lte(Path(args.lte))
    use_line = choose_line(lines, args.beamline)
    expanded = expand_line(use_line, lines)

    mapping, warns = [], []
    for n in expanded:
        e = elems.get(n)
        if e is None:
            warns.append(f"Undefined element in beamline: {n}")
            continue
        c, w = ctor_for(n, e)
        mapping.append({'name': n, 'type': e['type'], 'rftrack_ctor': c})
        if w:
            warns.append(w)

    generate_py(expanded, elems, Path(args.out_py))
    Path(args.out_json).write_text(json.dumps(mapping, indent=2))
    Path(args.warnings).write_text(("\n".join(warns)+"\n") if warns else "")
    print(f"Translated beamline {use_line}: {len(mapping)} elements")
    print(f"Warnings: {len(warns)}")


if __name__ == '__main__':
    main()
