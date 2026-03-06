# ele2rft

Minimal benchmark package to translate elegant inputs to RF-Track and compare no-wake vs with-wake tracking.

## Prerequisites

- `elegant` executable in `PATH`
- SDDS tools available (`sdds2stream`; default path in scripts: `/Users/liuxg/Projects/SDDS/bin/Darwin-arm64/sdds2stream`)
- Python env with `RF-Track`, `numpy`, `pandas`, `matplotlib`

## Folder layout

- `elegant/`: elegant source inputs (kept clean, no run artifacts)
- `scripts/`
  - `sdds2rft.py`: SDDS -> RF-Track distribution conversion
  - `lte2rft.py`: LTE -> RF-Track lattice translation
- `test/`
  - `run_benchmark.py`: runs elegant + RF-Track (no wake and with wake)
  - `plot_benchmark.py`: generates benchmark plots
  - `results/`: generated outputs

## Run benchmark (example with conda env `rft`)

```bash
cd /Users/liuxg/Projects/ele2rft/ele2rft
source /Users/liuxg/miniconda3/etc/profile.d/conda.sh
conda activate rft
python test/run_benchmark.py \
  --rpn-defns /Users/liuxg/Projects/SDDS/defns.rpn \
  --sdds2stream /Users/liuxg/Projects/SDDS/bin/Darwin-arm64/sdds2stream \
  --bunch-charge-pc 100 \
  --elegant-charge-pc 100
python test/plot_benchmark.py
```

`test/run_benchmark.py` writes only final benchmark artifacts to `test/results/` (temporary files are cleaned automatically).

## Important notes for correct matching

- Wake RFCW setup in `elegant/match0_with_watch_wake.lte` uses:
  - `WAKEFILE="cband.sdds"`
  - `TCOLUMN="t"`, `WXCOLUMN="Wt"`, `WYCOLUMN="Wt"`, `WZCOLUMN="Wl"`
  - `INTERPOLATE=1`, `SMOOTHING=1`, `ZWAKE=1`, `TRWAKE=1`
  - source wake file location in this repo: `elegant/cband.sdds`
- Beam charge for wake driving is explicitly set in lattice via `BNCH: CHARGE,TOTAL=...`
  - benchmark script rewrites this value per run using `--elegant-charge-pc` (default: uses `--bunch-charge-pc`)
- RF phase convention is different between elegant and RF-Track:
  - elegant RFCA/RFCW uses `PHASE=90 deg` for on-crest acceleration
  - translator applies a `-90 deg` shift when building RF-Track TW structures
- RF-Track lattice is auto-phased (`lat.autophase(...)`) before tracking.
- Longitudinal phase-space comparison uses relative time coordinate (`dt`) in both codes.

## Main outputs

- `test/results/benchmark_optics_energy_along_s.png`
- `test/results/benchmark_phase_space_compare.png`
- along-s CSV files and initial/final phase-space TXT files for elegant and RF-Track

## Change Log

- 2026-03-02 | Author: liuxg@ihep.ac.cn
  - Fixed RF phase convention between elegant RFCW and RF-Track TW structure (`-90 deg` mapping in translator).
  - Added explicit beam charge element in LTE: `BNCH: CHARGE,TOTAL=...`.
  - Updated benchmark runner to rewrite Elegant charge from CLI (`--elegant-charge-pc`) and keep `results/` minimal.
  - Verified wake effect scaling by centroid/final momentum:
    - 100 pC: Elegant `-0.206427 MeV/c`, RF-Track `-0.206887 MeV/c`.
    - 1000 pC: Elegant `-2.064195 MeV/c`, RF-Track `-2.068797 MeV/c`.
  - Kept key benchmark artifacts in `test/results/` (two plots + comparison CSV/TXT files).
