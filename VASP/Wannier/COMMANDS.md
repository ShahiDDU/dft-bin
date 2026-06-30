# Commands cheat-sheet — Wannier-based DOS and band

Every shell command used during a complete VASP → Wannier90 calculation
of **DOS and band structure**, organised by stage. Copy-paste-able.

Companion to the main guide at `/home/shahi/bin/VASP/VASP_WANNIER_GUIDE.md`.

---

## 0. Environment (once per shell)

```bash
# Binaries (already on PATH for /home/shahi)
export VASP_NCL=/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl
export W90=/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x
export PW90=/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x
export PATH=/home/shahi/software/gnu/openmpi-5.0.6/bin:$PATH

# Default parallelism (memory-safe on a 31 GiB workstation)
export NPROCS=4
```

---

## 1. Pre-flight check — verify your case has everything

```bash
P=P0                                              # or any case folder
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/$P

# Required source files
ls 01_relax/CONTCAR
ls 02_scf_soc/{CHGCAR,WAVECAR,OUTCAR,POTCAR,INCAR}

# Read the Fermi level (used downstream)
grep "E-fermi" 02_scf_soc/OUTCAR | tail -1

# Optional but nice: parent band-structure folder for the K-path
ls 04_band_soc/{KPOINTS,KLABELS,BAND.dat,PBAND_ELEMENTS_SOC.dat}
```

---

## 2. Set up the Wannier folder (interactive)

```bash
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/$P
VASP_Wannier                                     # opens the menu
# → choose 1  (Set up Wannier folder in current dir)
# → all prompts: press Enter for defaults
# → q  (quit menu)
```

This auto-populates `$P/06_wann_pbe_soc/`:

```
INCAR  KPOINTS  POSCAR  POTCAR  CHGCAR  run.sh  .efermi
```

**Or non-interactive (script-feeded defaults):**

```bash
printf '1\n\nn\nn\n\n\n\nn\n\nq\n' | VASP_Wannier
```

---

## 3. Pressure-sweep setup (P0–P6 in one go)

```bash
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk
VASP_Wannier        # → option 2 → Enter for default folder name → q
```

This creates `P0/06_wann_pbe_soc/`, `P1/06_wann_pbe_soc/`, …, `P6/06_wann_pbe_soc/`
each populated with that pressure's own files.

---

## 4. Sanity-check the generated INCAR (optional)

```bash
cd 06_wann_pbe_soc

# Most important tags
grep -E "ENCUT|PREC|NBANDS|LSORBIT|LWANNIER90|NCORE|MAGMOM|dis_froz|dis_win|num_iter|num_wann|num_bands" INCAR
```

Expected for ZrTe$_5$ P0:

```
ENCUT       = 450
PREC        = Normal              # must match source 02_scf_soc PREC
NBANDS      = 130
LSORBIT     = .TRUE.
ISYM        = 0                   # full BZ, no symmetry reduction
LWANNIER90  = .TRUE.
NCORE       = 1                   # required for LWANNIER90
MAGMOM      = 36*0
dis_win_min = -44.64              # encompasses Zr 4s/4p semicore
dis_win_max = 13.0
dis_froz_min = 3.89               # E_F − 2
dis_froz_max = 7.89               # E_F + 2
```

---

## 5. Launch the 3-stage chain

### Option A — via the interactive tool (recommended)

```bash
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk/$P
VASP_Wannier
# → choose 3   (Launch 3-stage chain here)
# → NPROCS = 4 (default, press Enter)
# → Run detached? y
# → q  (quit menu — VASP keeps running)
```

### Option B — directly

```bash
cd $P/06_wann_pbe_soc
nohup bash run.sh > vasp.stdout 2>&1 &
disown
```

### Watch live (any time after launch)

```bash
tail -f $P/06_wann_pbe_soc/vasp.out           # Stage A — VASP NSCF
tail -f $P/06_wann_pbe_soc/w90.out            # Stage B — wannier90.x MLWF
tail -f $P/06_wann_pbe_soc/postw90.out        # Stage C — postw90.x DOS

# Or a refreshing summary
watch -n 5 'tail -3 $P/06_wann_pbe_soc/OSZICAR; echo; tail -3 $P/06_wann_pbe_soc/wannier90.wout'
```

---

## 6. Inspect convergence (after Stage A done)

```bash
cd 06_wann_pbe_soc
# Stage A — VASP NSCF
grep -E "^DAV:|^RMM:" vasp.out | tail -10        # electronic SCF iters
grep "E-fermi" OUTCAR | tail -1                  # Fermi level
ls -la wannier90.amn wannier90.mmn wannier90.eig # files VASP wrote for Wannier
```

---

## 7. Inspect convergence (after Stage B done)

```bash
# Stage B — wannier90.x
grep "<-- DIS" wannier90.wout | tail -5          # disentanglement
grep "Final Omega_I" wannier90.wout              # gauge-invariant spread
grep "<-- CONV" wannier90.wout | tail -5         # MLWF iterations
grep -E "Omega.*=" wannier90.wout | tail -4      # final spread breakdown
grep "All done:" wannier90.wout                  # confirm successful exit
```

**Quality target**: `Omega Total / num_wann` should be **~1–3 Å²/WF**.

---

## 8. Inspect stage C done

```bash
ls -la wannier90-dos.dat                          # postw90 DOS
ls -la wannier90_band.dat                         # interpolated band
ls -la wannier90_hr.dat                           # real-space H(R)
```

---

## 9. Plot — full menu

```bash
cd 06_wann_pbe_soc
DFT VASP_Wannier_Plot
# → choose 7   (All of the above)
# → q

# Produces 6 PNGs:
ls *.png
#   wannier_dos.png             DOS near E_F (-5..+3 eV)
#   wannier_dos_full.png        DOS over full band manifold
#   wannier_band.png            Wannier band only
#   fatband.png                 Element-projected fat band (Te red, Zr blue)
#   comparison_panel.png        DFT | Wannier side-by-side
#   band_overlay.png            DFT (blue) + Wannier (red dashed) overlay
```

### Non-interactive

```bash
printf '7\nq\n' | DFT VASP_Wannier_Plot
```

### Single plots

```bash
# Just the auto-gnuplot band script (no Python)
cd 06_wann_pbe_soc
gnuplot wannier90_band.gnu                       # → wannier90_band.pdf
```

---

## 10. Re-do band with a new K-path (no MLWF redo)

```bash
cd 06_wann_pbe_soc
VASP_Wannier
# → choose 5  (wannier90 restart=plot)
# → say 'y' to import K-path from ../04_band_soc/KPOINTS
# → q
```

Total time: ~1–2 min. Uses the existing `wannier90.chk`.

---

## 11. Pressure-sweep launch (P0 → P6 sequentially)

```bash
cd /home/shahi/Dropbox/Linux/VASP/ZrTe5/ZrTe5/ZrTe5_bulk

for P in P0 P1 P2 P3 P4 P5 P6; do
    echo "================ $P ================"
    cd $P/06_wann_pbe_soc
    NPROCS=4 bash run.sh > "../$P.log" 2>&1
    printf '7\nq\n' | DFT VASP_Wannier_Plot
    cd ../..
done
```

(Do NOT run them in parallel — each consumes ~80% of available RAM.)

---

## 12. Sanity-check plots are using correct E_F

```bash
# Each 06_wann_pbe_soc/ keeps E_F cached for the plotter
cat $P/06_wann_pbe_soc/.efermi
# 5.890038       (P0)
# 6.306300       (P1)
```

Plotter uses `.efermi` first, then `FERMI_ENERGY`, then `../04_band_soc/FERMI_ENERGY`, then OUTCAR.

---

## 13. Common diagnostics / troubleshooting commands

```bash
# Are VASP / wannier90 / postw90 still running?
pgrep -af "vasp_ncl|wannier90.x|postw90" | grep -v "bash -c"

# Kill stuck VASP
pkill -KILL -f vasp_ncl
pkill -KILL -f prterun

# Identify which DAV step we're on
grep -cE "^DAV:" vasp.out

# OOM / signal-9 detection
grep -i "signal 9\|killed\|terminated" vasp.out

# Disentanglement window too narrow?
grep "Energy window contains fewer states" wannier90.wout

# Inner (frozen) window too tight?
grep "Error at k-point" wannier90.wout

# Memory pressure right now
free -h | head -3

# Verify the CHGCAR is from the right SCF (not from a sibling P*)
md5sum 06_wann_pbe_soc/CHGCAR 02_scf_soc/CHGCAR
```

---

## 14. Data extraction for downstream analysis

```bash
# Real-space H(R) for WannierTools / wannier-berri / pythTB
ls wannier90_hr.dat
# Format: <Rx Ry Rz>  <m> <n>  <Re(H)> <Im(H)>  (in eV)

# Band file format (k-distance, E in eV; bands blank-separated)
head -5 wannier90_band.dat
# Blocks of 200 k-points per band, 116 bands total for ZrTe5

# DOS file format (E in eV, DOS in states/eV/cell)
head -5 wannier90-dos.dat
```

### Quick Python read

```python
import numpy as np

# DOS
d = np.loadtxt("wannier90-dos.dat")
E_F = float(open(".efermi").read().split()[0])
print(f"DOS at E_F = {d[np.argmin(np.abs(d[:,0]-E_F)), 1]:.3f}")

# Band — bands are blank-separated blocks
def read_band(path):
    bands, cur = [], []
    for line in open(path):
        if not line.strip():
            if cur: bands.append(np.array(cur)); cur = []
            continue
        cur.append([float(x) for x in line.split()])
    if cur: bands.append(np.array(cur))
    return bands

bands = read_band("wannier90_band.dat")
print(f"{len(bands)} bands; {len(bands[0])} k-points per band")
```

---

## 15. Disk cleanup after data extraction

```bash
cd 06_wann_pbe_soc
# Safe to delete after plots/data are extracted:
rm -f WAVECAR CHG CHGCAR wannier90.amn wannier90.mmn wannier90.chk

# Keep these for archival:
ls INCAR KPOINTS POSCAR POTCAR run.sh wannier90.win .efermi \
   wannier90_band.dat wannier90-dos.dat wannier90_hr.dat \
   wannier90.wout *.png
```

Per case folder this saves **>1.5 GB**.

---

## 16. Verify the tool itself is healthy

```bash
# Tool is registered
/home/shahi/bin/DFT --list vasp | grep -i wannier

# Smoke test (just shows menu and quits)
echo q | VASP_Wannier

# Wrapper works
which VASP_Wannier
ls -la /home/shahi/bin/VASP/Wannier/
```

---

## Cross-references

- Full step-by-step physics + theory: `/home/shahi/bin/VASP/VASP_WANNIER_GUIDE.md`
- Tool source: `/home/shahi/bin/VASP/Wannier/wannier_vasp.py`, `plot_wannier.py`
- Templates: `/home/shahi/bin/VASP/Wannier/{INCAR,KPOINTS,run.sh}.template`
- Bug history: `/home/shahi/bin/VASP/Wannier/CHANGELOG.md`

---

*Last updated: 2026-05-19 — verified end-to-end on ZrTe$_5$ P0 (ambient) and P1 (pressure-1).*
