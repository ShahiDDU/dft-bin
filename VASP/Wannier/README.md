# VASP_Wannier — interactive VASP → Wannier90 workflow

A generalised, interactive driver that sets up, launches and plots
Wannier90 calculations starting from a converged PBE+SOC SCF.

## Usage

```bash
# From any folder:
DFT VASP_Wannier         # full interactive menu
VASP_Wannier             # via the thin wrapper at /home/shahi/bin/
```

## What it does

1. **Sets up `06_wann_pbe_soc/`** in the current dir (or under every `P*/`
   for a pressure sweep). Auto-detects the source SCF, parses ENCUT / PREC /
   POTCAR channels / E_F / lowest band, and writes:

   ```
   06_wann_pbe_soc/
     INCAR        KPOINTS    POSCAR    POTCAR    CHGCAR    run.sh
     .efermi      (E_F cached for the plotter)
   ```

2. **Launches the 3-stage chain**:

   ```
   VASP NSCF (LWANNIER90)  →  wannier90.x (MLWF)  →  postw90.x (DOS)
   ```

3. **Plots** (`plot_wannier.py`):
   - DOS near E_F
   - DOS over the full manifold
   - Wannier band only
   - Element-projected fat band (uses sibling `04_band_soc/PBAND_ELEMENTS_*.dat`)
   - Side-by-side DFT | Wannier
   - Direct overlay DFT + Wannier (red dashed on blue solid)

4. **Recovers** common failures with targeted fixes:
   - `NCORE/=1` → forces `NCORE=1`
   - CHGCAR FFT mismatch → re-reads PREC from source
   - `param_get_projections too few` → expands projections to VASP's auto-count
   - `Energy window contains fewer states` → lowers dis_win_min
   - OOM signal-9 → suggests halving NPROCS
   - Plane-wave coefficient mismatch → `ISTART=0`, delete WAVECAR

## Files in this directory

| File | Role |
|---|---|
| `wannier_vasp.py`    | Main interactive driver |
| `plot_wannier.py`    | Plot menu (DOS / band / fat-band / overlay) |
| `INCAR.template`     | INCAR with `__PLACEHOLDER__` tokens |
| `KPOINTS.template`   | Monkhorst-Pack template |
| `run.sh.template`    | 3-stage launcher template |
| `README.md`          | This file |

## Defaults

| | |
|---|---|
| Output folder name | `06_wann_pbe_soc` |
| K-mesh             | `8 8 4` (Γ-centred MP) |
| MPI ranks          | `4` with `OMP_NUM_THREADS=2` by shared DFT default; change only with an explicit `DFT_NPROCS` / `DFT_OMP_NUM_THREADS` override |
| Projections        | parsed from POTCAR per species |
| `dis_froz_*`       | `E_F ± 2` eV |
| `dis_win_min`      | lowest band − 1 eV |
| `dis_win_max`      | `E_F + 7` eV |
| K-path (band)      | imported from sibling `04_band_soc/KPOINTS` |

## Bin paths

```bash
VASP_NCL=/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl
W90     =/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x
PW90    =/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x
MPI     =/home/shahi/software/gnu/openmpi-5.0.6/bin
```

All overridable via env vars.
