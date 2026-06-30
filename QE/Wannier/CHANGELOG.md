# Changelog — QE Wannier tools

`/home/shahi/bin/QE/Wannier/qe_wannier.py` (driver) →
`wannier_qe_single.py` (single-folder) + `wannier_qe_pressure.py` (pressure-sweep).
**Standing rule:** whenever a bug is discovered in the tool, the fix is applied
directly here in `/home/shahi/bin/`, never just in a case folder.

## 2026-05-20 · later

### Renamed / restructured

- Moved `QE/W90/Wannier.py` → `QE/Wannier/wannier_qe_single.py`.
- Moved `QE/setup_bulk_pressure_wannier.py` → `QE/Wannier/wannier_qe_pressure.py`.
- New driver `QE/Wannier/qe_wannier.py` provides an interactive menu that
  dispatches to either underlying module (mirrors `VASP_Wannier` layout).
- Top-level wrapper `/home/shahi/bin/QE_Wannier` added.
- `dft_tools/registry.sh` updated: new tool name `QE_Wannier`; legacy aliases
  `wannier` and `qe_bulk_pressure` still work and resolve to the new paths.

## 2026-05-20

### Fixed — `wannier_qe_single.py` (was `Wannier.py`)

- **Disentanglement windows are now E_F-relative by default.**
  Previously `--dis-win "-10 10"` and `--dis-froz "-2 2"` were interpreted as
  absolute eV.  For a material with E_F ≈ 6.95 eV (e.g. ZrTe₅ at ambient with
  KJPAW pseudopotentials), this placed the **frozen window 8 eV below E_F** —
  Wannier interpolation was unconstrained at the Fermi level, producing
  MAE ≈ 0.33 eV near E_F (verified on `/media/shahi/DFT/NANOLABO/ZrTe5_Ambient_Kjpaw/`).
  Defaults are now `--dis-win "-8 +10"` and `--dis-froz "-2 +2"` interpreted
  as offsets from auto-detected E_F.  Legacy behaviour available via
  `--abs-windows`.  E_F must be detectable in the source folder (else error).

- **`--wannier-mesh` default raised from `6x2x2` → `8x4x4`.**
  `6×2×2 = 24` k-points was grossly under-sampled for Wannier90 disentanglement
  (only 2 k-points along b, c).  `8×4×4 = 128` is a memory-safe baseline for
  most cells and matches what VASP_Wannier uses for ZrTe₅.

- **`num_iter`, `dis_num_iter` raised** from 300 → 400 / 500; added
  `dis_mix_ratio = 0.5` for damped MLWF mixing.

### Fixed — `wannier_qe_pressure.py` (was `setup_bulk_pressure_wannier.py`)

- **Wizard prompts for windows changed semantics**:
  - Old: `dis_win_min dis_win_max (eV)` default `"-8 8"` → absolute eV.
  - New: `dis_win  offsets from E_F  (eV)` default `"-8 +10"` → offsets.
  Same change for `dis_froz`: was `"-2 2"` absolute, now `"-2 +2"` offsets.

- **New wizard prompt: `Reference E_F in eV`.**
  Optional; if supplied, the wizard writes absolute `dis_win_min/max` and
  `dis_froz_min/max` in the `.win` file as `E_F + offset`.  If blank, the
  raw offsets are written and a warning is printed instructing the user to
  edit the `.win` after each pressure's SCF completes.

- **`Config.reference_fermi: Optional[float]`** field added.
  Default `None` preserves the wizard-skip path.

- **`write_wannier_win()` now takes `fermi: Optional[float]`** and shifts
  windows by E_F when provided; falls back to raw values otherwise.

- **`num_iter`, `dis_num_iter` raised** from 300 → 400 / 500 in
  `write_wannier_win()`; added `dis_mix_ratio = 0.5`.

### Background

The bug was discovered while diagnosing the failed ZrTe₅ Wannier run at
`/media/shahi/DFT/NANOLABO/ZrTe5_Ambient_Kjpaw/qe/wannier/`:

| Symptom in old run | Cause |
|---|---|
| `<<< Disentanglement convergence criteria not satisfied >>>` in `.wout` | Bugs #1 + #2 + #3 below combined |
| Ω_total / num_wann = 3.30 Å² (target 1–3) | Same |
| MAE 0.33 eV near E_F between DFT and Wannier bands | Bug #1 |

The corrected run (8×3×3 mesh, conv_thr 1e-10/1e-8, david diag, windows
centred on E_F) is at `.../wannier_fixed/` — see its `FIX_REPORT.md`.
