# VASP + Wannier90 — step-by-step guide

End-to-end procedure for building Wannier-interpolated **DOS** and **band
structures** from a converged PBE+SOC SCF, using the `VASP_Wannier`
interactive tool installed in this DFT subsection of `/home/shahi/bin/`.

> **Tool**: `VASP_Wannier`  •  source: `/home/shahi/bin/VASP/Wannier/`
>
> **Plotter**: `DFT VASP_Wannier_Plot`  •  source: `/home/shahi/bin/VASP/Wannier/plot_wannier.py`
>
> **Templates**: `INCAR.template`, `KPOINTS.template`, `run.sh.template`

---

## Table of contents

1. [What this workflow produces](#1-what-this-workflow-produces)
2. [Software stack & paths](#2-software-stack--paths)
3. [Prerequisites in your case folder](#3-prerequisites-in-your-case-folder)
4. [The 3-stage chain at a glance](#4-the-3-stage-chain-at-a-glance)
5. [Step-by-step: single calculation](#5-step-by-step-single-calculation)
6. [Step-by-step: pressure sweep](#6-step-by-step-pressure-sweep)
7. [Output files](#7-output-files)
8. [Quality criteria — how to know it converged well](#8-quality-criteria--how-to-know-it-converged-well)
9. [Plotting (DOS, band, fat-band, overlay)](#9-plotting-dos-band-fat-band-overlay)
10. [Common failures and how the tool handles them](#10-common-failures-and-how-the-tool-handles-them)
11. [Manual (non-interactive) workflow](#11-manual-non-interactive-workflow)
12. [INCAR tag reference for Wannier step](#12-incar-tag-reference-for-wannier-step)
13. [Recommendations for projection / windows / NBANDS](#13-recommendations-for-projection--windows--nbands)
14. [Worked example — ZrTe$_5$ P0 (ambient pressure)](#14-worked-example--zrte_5-p0-ambient-pressure)
15. [Bookmarks — useful one-liners](#15-bookmarks--useful-one-liners)

---

## 1. What this workflow produces

For each pressure / case you get a `06_wann_pbe_soc/` folder containing:

| File | Purpose |
|---|---|
| `wannier90_band.dat` | Interpolated band structure along the high-symmetry path |
| `wannier90-dos.dat`  | Wannier-interpolated DOS on a dense MP mesh |
| `wannier90_hr.dat`   | Real-space H(R) — for WannierTools / wannier-berri / pythTB |
| `wannier90.chk`      | Checkpoint (lets you re-plot without re-wannierising) |
| `wannier90.wout`     | Detailed log: spread, disentanglement, MLWF iterations |
| `.efermi`            | Cached Fermi level for the plotter |
| `*.png` (after plotting) | DOS, band, fat-band, overlay PNGs |

**Typical timing on this machine** (4 MPI ranks, 8×8×4 mesh, ZrTe$_5$-size cell):

| Stage | Time |
|---|---|
| (A) VASP NSCF (LWANNIER90=.TRUE.) | ~45 min |
| (B) wannier90.x (MLWF) | ~30 min |
| (C) postw90.x (DOS) | ~5 min |
| **Total per case** | **~80 min** |

---

## 2. Software stack & paths

| Component | Location |
|---|---|
| VASP 6.5.1 + VASP2WANNIER90 | `/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl` |
| Wannier90 3.1.0             | `/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x` |
| postw90 (MPI build)         | `/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x` |
| OpenMPI 5.0.6               | `/home/shahi/software/gnu/openmpi-5.0.6/bin/mpirun` |
| VASPKIT 1.5.1               | `/home/shahi/software/gnu/vaspkit.1.5.1.linux.x64/vaspkit.1.5.1/bin/vaspkit` |

All paths can be overridden via environment variables (`VASP_NCL`, `W90`, `PW90`).

The tool activates the `vaspkit` conda environment automatically via the
DFT launcher, so you don't need to `conda activate` yourself.

---

## 3. Prerequisites in your case folder

Before launching the Wannier workflow you must have:

```
<case>/
├── 01_relax/           CONTCAR (optimised geometry)
└── 02_scf_soc/         CHGCAR + WAVECAR + OUTCAR + POTCAR + INCAR (converged PBE+SOC SCF)
```

The tool will also use, **if present**, a previous DFT band-structure folder
for the K-path:

```
└── 04_band_soc/        KPOINTS + KLABELS + BAND.dat + PBAND_ELEMENTS_*.dat
```

If `04_band_soc/` is absent, the tool falls back to a default cubic K-path
and you can edit `wannier90.win` manually before launch (option 6 in the menu).

---

## 4. The 3-stage chain at a glance

```
   02_scf_soc/        →  Stage A    →   Stage B            →   Stage C
   (converged SCF)       VASP NSCF      wannier90.x            postw90.x
                         LWANNIER90     (MLWF + bands_plot)    (dense DOS)
                            │                │                     │
                            ▼                ▼                     ▼
                     amn / mmn / eig    chk + band.dat       dos.dat
                                        + wout + hr.dat
```

All three stages are wrapped by `run.sh`, which the tool generates.

---

## 5. Step-by-step: single calculation

### 5.1 Open the tool from the case folder

```bash
cd <case>                          # e.g. ZrTe5_bulk/P0
VASP_Wannier                       # or:  DFT VASP_Wannier
```

You will see:

```
== VASP → Wannier90 interactive workflow ==
  cwd: /…/P0
  ✓ POSCAR
  ✓ source SCF found
  ✗ wannier90.win
  ✗ wannier90_band.dat

  1) Set up Wannier folder in current dir
  2) Pressure sweep — set up under each P*/
  3) Launch 3-stage chain here
  4) Plot Wannier outputs (DOS / band / fat-band / overlay)
  5) wannier90 restart=plot — regenerate band only
  6) Edit wannier90.win
  c) Change working directory
  q) Quit
```

The state line tells you what's already present and what's still missing.

### 5.2 Select option 1 — "Set up Wannier folder"

The tool asks (most have sensible defaults; just press Enter):

| Prompt | Default | What to type |
|---|---|---|
| Output folder name | `06_wann_pbe_soc` | Enter for default |
| Edit projections? | `n` | Enter (auto-detected from POTCAR) |
| Edit windows? | `n` | Enter (auto-computed from OUTCAR) |
| NBANDS | auto from `1.15 × num_proj + 12` | Enter |
| MP mesh | `8 8 4` | Enter for default (production) |
| postw90 DOS mesh | `24 24 8` | Enter |
| Write UNK files? | `n` | Enter (only if you need real-space WF plots) |
| MAGMOM | `3N×0` | Enter for non-magnetic |

After ~3 seconds the folder is populated:

```
06_wann_pbe_soc/
  INCAR        KPOINTS        POSCAR        POTCAR        CHGCAR        run.sh
  .efermi      (cached for plotter)
```

### 5.3 Inspect what was generated (optional but recommended)

```bash
cd 06_wann_pbe_soc
grep -E "ENCUT|PREC|NBANDS|dis_froz|dis_win|num_iter" INCAR
```

The two windows `dis_froz_min/max` (= $E_\mathrm{F} \pm 2$ eV) and
`dis_win_min/max` (lowest band → $E_\mathrm{F}+7$ eV) control how
wannier90 disentangles the bands. If you're targetting a topological
band gap, leaving the auto defaults is usually fine. To customize:

```bash
DFT VASP_Wannier            # back to main menu
# choose 6) Edit wannier90.win — but at this point the .win
# is still embedded in INCAR's WANNIER90_WIN block, so:
nano INCAR                  # find "WANNIER90_WIN" and edit there
```

After VASP runs once, an external `wannier90.win` file appears too — that's
the one used by stage B/C, and you can edit it via menu option 6.

### 5.4 Launch the chain (option 3)

```bash
cd <case>
VASP_Wannier
# → choose 3
# → NPROCS: 4 (default — memory-safe; press Enter)
# → Run detached (nohup)? y (default)
```

The tool launches `nohup bash run.sh > vasp.stdout 2>&1 &` and prints:

```
Launched in background.  Watch live with:
   tail -f .../06_wann_pbe_soc/vasp.out
   tail -f .../06_wann_pbe_soc/w90.out
   tail -f .../06_wann_pbe_soc/postw90.out
```

You can quit the menu (`q`) — VASP keeps running thanks to `nohup`.

### 5.5 While it runs

| Stage | Check progress via |
|---|---|
| A (VASP) | `tail -f vasp.out` — look for `DAV:` lines |
| B (w90)  | `tail -f w90.out` + `grep "<-- DIS" wannier90.wout \| tail` |
| C (pw90) | `tail -f postw90.out` |

When all three finish you'll see in `vasp.stdout`:

```
DONE.  Outputs:
  ... wannier90_band.dat
  ... wannier90-dos.dat
  ... wannier90_hr.dat
```

### 5.6 Make the plots (option 4)

```bash
cd <case>/06_wann_pbe_soc
DFT VASP_Wannier_Plot
# → choose 7 (all six plots) and quit
```

You get six PNGs in the same folder:

| PNG | Content |
|---|---|
| `wannier_dos.png` | DOS in [-5, +3] eV near $E_\mathrm{F}$ |
| `wannier_dos_full.png` | DOS over the full band manifold |
| `wannier_band.png` | Wannier band only |
| `fatband.png` | Element-projected fat band (from sibling `04_band_soc/PBAND_ELEMENTS_*.dat`) |
| `comparison_panel.png` | Side-by-side DFT \| Wannier |
| `band_overlay.png` | Direct overlay DFT (blue) + Wannier (red dashed) |

---

## 6. Step-by-step: pressure sweep

For a pressure study with `P0/`, `P1/`, … `P6/` siblings:

```bash
cd <ZrTe5_bulk>     # the parent folder containing P*/
VASP_Wannier
# → choose 2
# → Output folder name: (Enter for 06_wann_pbe_soc)
```

The tool loops over every `P*/` directory and sets up
`P*/06_wann_pbe_soc/` for each, using that pressure's own:
- `01_relax/CONTCAR`
- `02_scf_soc/CHGCAR` + `OUTCAR` + `POTCAR` + `INCAR`
- `04_band_soc/KPOINTS` (for the K-path)
- `02_scf_soc` $E_\mathrm{F}$ (sets `dis_froz_min/max = E_F ± 2`)

To launch each pressure sequentially (recommended — they don't fit in
memory together):

```bash
for P in P0 P1 P2 P3 P4 P5 P6; do
    echo "================= $P ================="
    ( cd $P/06_wann_pbe_soc && bash run.sh > "../$P.log" 2>&1 )
done
```

Total wall-time at 8×8×4: **~80 min × 7 ≈ 9–10 hours.**

---

## 7. Output files

After Stage C completes, in `06_wann_pbe_soc/`:

| File | Size (8×8×4) | Description |
|---|---|---|
| `wannier90.amn`        | ~20–200 MB | Projection matrices A_mn(k) |
| `wannier90.mmn`        | ~150–1400 MB | Overlap matrices M_mn(k,b) |
| `wannier90.eig`        | ~200 KB–2 MB | Kohn-Sham eigenvalues |
| `wannier90.chk`        | ~70–560 MB | Wannier checkpoint (gauge U_mn(k)) |
| `wannier90.wout`       | ~500 KB | Detailed Wannier log |
| `wannier90_band.dat`   | ~4 MB | Interpolated bands E_n(k_path) |
| `wannier90_band.gnu`   | ~1 KB | Auto gnuplot script |
| `wannier90_band.kpt`   | ~40–60 KB | k-points along the band path |
| `wannier90_hr.dat`     | ~40–230 MB | Real-space Hamiltonian H(R) — for WannierTools |
| `wannier90-dos.dat`    | ~175 KB | Postw90 DOS |
| `vasp.out`             | ~3–30 KB | VASP NSCF log |
| `w90.out`              | ~10 KB | wannier90.x log (less detailed than .wout) |
| `postw90.out`          | ~1–5 KB | postw90.x log |
| `.efermi`              | <100 B | Cached Fermi level for the plotter |

Once the data are extracted (plots), large intermediate files can be
deleted (`WAVECAR`, `CHGCAR`, `wannier90.amn`, `wannier90.mmn`,
`wannier90.chk`) — only `wannier90_band.dat`, `wannier90-dos.dat`,
`wannier90_hr.dat`, and `wannier90.wout` need to be kept for archival.

---

## 8. Quality criteria — how to know it converged well

Open `wannier90.wout` and look for these signals:

1. **`All done: wannier90 exiting`** near the end.
2. **`Final Spread (Ang^2) Omega Total = …`** — divide by `num_wann` to get
   average spread per WF. **~1–3 Å² per WF** is healthy. >5 Å² suggests
   either too few iterations or a bad initial projection.
3. **`Omega_I` converged** to ~1e-9 — gauge-invariant part of the spread,
   stable across runs.
4. **No `Error at k-point N`** — if present, the inner frozen window is
   too tight; shrink `dis_froz_min/max`.
5. **No `dis_windows: Energy window contains fewer states than target WFs`**
   — if present, the outer disentanglement window is too narrow; lower
   `dis_win_min` or raise NBANDS.

Then validate against DFT:

```bash
DFT VASP_Wannier_Plot      # choose 6 (overlay)
```

The red dashed Wannier band must **track the blue DFT band exactly inside
the frozen window** (typically $\pm 2$ eV around $E_\mathrm{F}$). Deviations
outside the frozen window are normal — Wannier is only required to be
faithful inside it.

---

## 9. Plotting (DOS, band, fat-band, overlay)

Run from inside a finished `06_wann_pbe_soc/`:

```bash
DFT VASP_Wannier_Plot
```

The plotter menu:

```
== Wannier90 plot menu ==
  cwd: …/06_wann_pbe_soc
  E_F = 5.8900 eV
  K-labels: [Γ, X, S, R, A, Z, Γ, Y, X1, A1, T, Y]

  1) Wannier DOS near E_F (-5..+3 eV)
  2) Wannier DOS over full band manifold
  3) Wannier band only
  4) Element-projected fat band (from DFT PBAND)
  5) Side-by-side: VASPKIT DFT band | Wannier band
  6) Direct overlay: Wannier on DFT
  7) All of the above
  q) Quit
```

The plotter automatically:
- Reads $E_\mathrm{F}$ from `./.efermi` or `../02_scf_soc/OUTCAR`
- Imports K-path labels from `../04_band_soc/KLABELS`
- Detects whether VASPKIT's BAND/PBAND files are E_F-shifted (they are)
  vs Wannier's data (absolute) and shifts correctly.
- Handles **arbitrary species count** for fat-band coloring — picks
  colors from `[red, blue, green, orange, purple]` and labels from
  the `PBAND_ELEMENTS_*.dat` header.

---

## 10. Common failures and how the tool handles them

The tool has been hardened against the following errors. If you see them,
the fix is already baked into the templates — re-running setup option 1
will produce the corrected INCAR.

| # | Symptom in `vasp.out` | Root cause | Fix in the tool |
|---|---|---|---|
| 1 | `LWANNIER90 ... NCORE/=1 ... I REFUSE TO CONTINUE` | LWANNIER90 invokes PEAD routines that don't support band parallelism | Template sets `NCORE=1` |
| 2 | `charge density could not be read from CHGCAR for ICHARG>10` | INCAR `PREC` doesn't match source SCF (different FFT grid) | Tool **parses `PREC` from the source `INCAR`** and copies it |
| 3 | `wannier interface is returning N projections while NUM_WANN is M` | VASP auto-counts NUM_WANN from POTCAR channels; my user projections were fewer | Tool auto-builds projections from VRHFIN line in POTCAR to match VASP's count |
| 4 | `number of k-points has changed, file: X present: Y` + `plane wave coefficients changed` | Tried to reuse a collinear WAVECAR with `LSORBIT=.TRUE.` | Template sets `ISTART=0`; tool never copies WAVECAR for SOC |
| 5 | `Error at k-point N  ndimwin N1 num_wann N2` (N1 < N2) | Outer disentanglement window excluded deep semicore bands | Tool reads the **lowest band energy from OUTCAR** and sets `dis_win_min = lowest − 1 eV` |
| 6 | `signal 9 (Killed)` on one MPI rank, no .amn produced | OOM — too many MPI ranks × NCORE=1 exceeded 31 GiB | Default `NPROCS=4` (now the template's default) is memory-safe; raise only if you have headroom |
| 7 | `param_get_projections: too few projection functions defined` | Same as #3 — happens *inside* wannier90.x when the .amn was undersized | Same fix as #3 |
| 8 | `f`-projection inflating NUM_WANN to 400+ | POTCAR PAW projectors include f-channels for accuracy but they shouldn't be wannierised | Tool drops `f` from auto-projections |

---

## 11. Manual (non-interactive) workflow

If you prefer to bypass the menu, the templates in
`/home/shahi/bin/VASP/Wannier/` can be used directly:

```bash
cd <case>
mkdir -p 06_wann_pbe_soc && cd 06_wann_pbe_soc

# Copy templates
cp /home/shahi/bin/VASP/Wannier/INCAR.template     INCAR
cp /home/shahi/bin/VASP/Wannier/KPOINTS.template   KPOINTS
cp /home/shahi/bin/VASP/Wannier/run.sh.template    run.sh
chmod +x run.sh

# Per-case files
cp ../01_relax/CONTCAR  POSCAR
cp ../02_scf_soc/POTCAR POTCAR
cp ../02_scf_soc/CHGCAR CHGCAR

# Substitute placeholders in INCAR / KPOINTS / run.sh
EF=$(grep "E-fermi" ../02_scf_soc/OUTCAR | awk '{print $3}' | tail -1)
ELO=$(echo "$EF - 2" | bc -l)
EHI=$(echo "$EF + 2" | bc -l)

sed -i "s/__SYSTEM__/$(basename $(dirname $PWD))/" INCAR
sed -i "s/__ENCUT__/450/"        INCAR
sed -i "s/__PREC__/Normal/"      INCAR
sed -i "s/__LMAXMIX__/4/"        INCAR
sed -i "s/__NBANDS__/130/"       INCAR
sed -i "s/__MAGMOM__/36*0/"      INCAR
sed -i "s/__LWRITE_UNK__/.FALSE./" INCAR
sed -i "s/__DIS_FROZ_MIN__/$ELO/" INCAR
sed -i "s/__DIS_FROZ_MAX__/$EHI/" INCAR
# ... etc.

sed -i "s/__MESH__/8 8 4/" KPOINTS
sed -i "s|__VASP_NCL__|/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl|" run.sh
# ... etc.

# Launch
export NPROCS=4   # default; raise to 8 only if you've verified memory fits
nohup bash run.sh > vasp.stdout 2>&1 & disown
```

But honestly, the interactive tool does all of this in 30 seconds. Use it.

---

## 12. INCAR tag reference for Wannier step

Mandatory / strongly recommended (all in the template):

| Tag | Value | Why |
|---|---|---|
| `ISTART = 0`              | always — collinear WAVECAR is incompatible with SOC |
| `ICHARG = 1`              | read converged CHGCAR (NSCF) |
| `LWANNIER90 = .TRUE.`     | switches on VASP→Wannier90 interface |
| `LWRITE_MMN_AMN = .TRUE.` | ensure .amn / .mmn / .eig are written even in library mode |
| `LWRITE_UNK = .FALSE.`    | unless you want huge real-space WF files |
| `LSORBIT = .TRUE.`        | SOC |
| `LNONCOLLINEAR = .TRUE.`  | noncollinear (auto, but explicit is clearer) |
| `ISYM = 0`                | full k-mesh, no time-reversal collapse |
| `NCORE = 1`               | **mandatory** — LWANNIER90 needs serial band parallelism |
| `KPAR = 1`                | required since NCORE=1 monopolises ranks |
| `NSIM = 4`                | small block size to manage memory |
| `PREC` = source SCF's PREC| FFT grid must match the CHGCAR's grid |
| `ENCUT` = source SCF's    | same |
| `LASPH = .TRUE.`          | mandatory for d/f electrons |
| `LMAXMIX = 4`             | for d-electron compounds; 6 for f |
| `ADDGRID = .TRUE.`        | helps PAW convergence |
| `NELM = 60`               | only one electronic step is enough for NSCF |
| `EDIFF = 1E-6`            | matches source SCF |
| `NBANDS`                  | ≥ VASP's auto NUM_WANN + ~12 buffer |
| `MAGMOM`                  | `3 × Nion × 0` for non-magnetic |
| `LWAVE = .FALSE.`         | save disk |
| `LCHARG = .FALSE.`        | NSCF — no charge update |

Inside `WANNIER90_WIN = "..."` (VASP 6.2+ syntax):

| Tag | Default | Why |
|---|---|---|
| `num_iter = 500`          | enough for ZrTe5-size cells |
| `dis_num_iter = 1000`     | disentanglement can be slow |
| `Begin Projections / End` | $s$, $p$, $d$ per species — from POTCAR VRHFIN |
| `dis_win_min`             | lowest band − 1 eV (absolute) |
| `dis_win_max`             | $E_\mathrm{F} + 7$ eV |
| `dis_froz_min/max`        | $E_\mathrm{F} \pm 2$ eV |
| `bands_plot = .true.`     | requests band interpolation |
| `dos = .true.`            | requests postw90 DOS |
| `dos_kmesh`               | dense MP for DOS (e.g. 24 24 8) |
| `write_hr = .true.`       | so wannier_hr.dat is written |
| `write_xyz = .true.`      | WF centres in xyz |

The KPOINTS file uses `Gamma`-centred MP with **no symmetry reduction**
(matches `mp_grid` automatically generated by VASP in `wannier90.win`).

---

## 13. Recommendations for projection / windows / NBANDS

### Projections

The tool builds them from POTCAR's VRHFIN line. Manual override examples:

| System | Recommended `Begin Projections` block |
|---|---|
| ZrTe$_5$ (Zr-d + Te-p valence) | `Zr : s; p; d  ;  Te : s; p` |
| Bi$_2$Se$_3$, Bi$_2$Te$_3$ | `Bi : p  ;  Se : p` (or +s for tighter) |
| TaAs, NbP (Weyl semimetals) | `Ta : d  ;  As : p` |
| Transition-metal oxides | metal : d ; O : p |
| Pure metals (Cu, Au) | just `s; p; d` on the metal |

### Frozen window

Always `[E_F − Δ, E_F + Δ]` with Δ chosen so the bands of interest
fit inside. Typical Δ:
- Topological semimetals near a Dirac/Weyl point: **2 eV**
- Wide-bandgap insulators: **3–5 eV**
- Materials with multiple bands very close to E_F: smaller (~1 eV)

### Disentanglement window

Must contain at least `num_wann` bands at every k-point.
- `dis_win_min` = lowest single-particle energy − 1 eV
- `dis_win_max` = `E_F` + 5 to 10 eV (depends on conduction reach)

### NBANDS

Must be ≥ `num_wann` AND large enough that the highest band stays
above `dis_win_max`. Safe default: `1.15 × num_wann + 12`.

### MP mesh

| Quality | Mesh (ZrTe5-size cell) | k-points |
|---|---|---|
| quick test | 4 4 2 | 32 |
| **production** | **8 8 4** | **256** |
| high-resolution DOS | 10 10 5 | 500 |
| topology (surface states etc.) | 12 12 6 | 864 |

---

## 14. Worked example — ZrTe$_5$ P0 (ambient pressure)

```bash
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/P0
VASP_Wannier
# Menu choice: 1
# All prompts: press Enter for defaults
# (Auto-detected: src=P0/02_scf_soc, geom=P0/01_relax/CONTCAR,
#                 E_F=5.890, projections=Zr:s;p;d/Te:s;p,
#                 NBANDS=130, mesh=8 8 4, DOS=24 24 8)

# Quit and launch
VASP_Wannier
# Menu choice: 3
# NPROCS: 4 (default), detached: y, quit: q

# Wait ~80 min — check progress:
tail -f P0/06_wann_pbe_soc/vasp.out

# When done, plot:
cd P0/06_wann_pbe_soc
DFT VASP_Wannier_Plot
# Choice: 7 (all), then q
```

Expected result for P0:

| Quantity | Value |
|---|---|
| Final Ω_total | ~218 Å² |
| Ω_I | ~178 Å² (gauge-invariant) |
| Ω_D | < 1 Å² |
| Ω per WF | ~1.9 Å² (excellent) |
| `wannier_band.png` overlay vs DFT | indistinguishable in [-2, +2] eV |

---

## 15. Bookmarks — useful one-liners

```bash
# Set up everything for a new case
cd <case> && VASP_Wannier   # → option 1 → defaults → q

# Set up all P*/ subfolders at once
cd <parent> && VASP_Wannier  # → option 2

# Launch a single case (detached)
cd <case>/06_wann_pbe_soc && nohup bash run.sh > vasp.stdout 2>&1 & disown

# Watch all stages live
tail -f <case>/06_wann_pbe_soc/vasp.out

# Get all 6 plots in one shot
cd <case>/06_wann_pbe_soc && DFT VASP_Wannier_Plot   # → 7 → q

# Re-do only the band plot along a different k-path (no MLWF redo)
cd <case>/06_wann_pbe_soc && VASP_Wannier            # → option 5

# Diagnostic — quality of the Wannier model
grep -E "Omega|All done|Error" wannier90.wout | tail -10

# Disk cleanup after data extraction (saves 1+ GB per case)
rm WAVECAR CHGCAR wannier90.amn wannier90.mmn wannier90.chk
```

---

*Last verified: 19 May 2026 — `VASP_Wannier` v1.0 tested on ZrTe$_5$ P0
(ambient) and P1 (pressure-1).  This guide lives at
`/home/shahi/bin/VASP/VASP_WANNIER_GUIDE.md` and stays in sync with the
tool at `/home/shahi/bin/VASP/Wannier/`.*
