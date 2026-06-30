# Changelog — VASP_Wannier tool

All notable fixes and feature changes for `/home/shahi/bin/VASP/Wannier/`
will be logged here. **Standing rule:** whenever a bug is discovered in
the tool, the fix is applied directly to the script in `/home/shahi/bin/`
(not just locally in the case folder).

## 2026-05-19

### Added
- **Two weight-based fat-band plot styles** in `plot_wannier.py`:
  - **`plot_fatband_cmap`** (option 8) — bands drawn as continuous lines
    whose colour smoothly interpolates between elements using `RdBu_r`
    (2 species) or `rainbow` (>2). Colour bar shows the
    species → colour mapping.  Cleaner than the dot-size style for
    visualizing band-character along the path.
  - **`plot_fatband_lw`** (option 9) — same colour-coding plus line-width
    modulation by total non-vacuum weight (thicker line = more weight).
  Both use matplotlib's `LineCollection` for performant rendering of
  ~150 k-points × ~112 bands × ~10 segments each.
  Updated plot menu: option 7 ("all") now also produces these two PNGs.

### Fixed
- **`plot_wannier.py:read_efermi` regex hardened.**
  Previously `r"\s*([-+]?\d+\.\d+)"` (with `re.match`) matched any line
  starting with whitespace + a float, which could accidentally pick up a
  number embedded in a comment.  Now:
    1. Skip blank lines and `#`-comment lines.
    2. Require the float to be the first non-whitespace token (followed
       by whitespace, `#`, or EOL).
    3. Accept scientific notation (`5.89e+00`).
    4. OUTCAR fallback now uses the **last** `E-fermi` line (handles
       multi-step runs).
  Verified against 7 unit tests including a "number-in-comment" case.

- **`grep_lowest_band` was matching PAW projector descriptions instead of band eigenvalues.**
  The previous regex `^\s*1\s+(-?\d+\.\d+)` matched any line starting with
  `1`, including POTCAR projector lines like `1 -5.95 23 2.300` (l=1
  projector at energy −5.95 Ry).  This gave `dis_win_min ≈ E_F − 1` instead
  of the proper `lowest_band − 1`, which excluded the deep semicore bands
  (Zr 4s/4p/5s, Te 5s) from the disentanglement subspace and caused
  visible artifacts in the band plot.
  Now anchored to `band No.  band energies` header lines; also falls back
  to EIGENVAL if needed.

- **`detect_source` / `detect_relax` / `detect_band_soc`** now check both
  `cwd/02_scf_soc/` and `cwd/../02_scf_soc/` so the tool works whether
  you run it from a pressure folder or from inside a Wannier subfolder.

- **`parse_potcar_orbitals`** rewritten to read the VRHFIN line (which
  lists the valence shells) instead of PAW projector blocks (which include
  f-channels for accuracy and would inflate NUM_WANN beyond the
  physically-relevant subspace).  Handles both `s2p4` (Te) and `4s4p5s4d`
  (Zr_sv) formats.

- **NBANDS auto-cap** added (`max 200`) so a parsing mistake can't blow
  memory.

- **`NBANDS` prompt** now falls back gracefully if user types something
  non-numeric.

### Changed
- **Default `NPROCS` lowered from 8 → 4** in both `run.sh.template` and
  `wannier_vasp.py`.  8 ranks × NCORE=1 triggered OOM on rank 0 during
  AMN computation on the 31 GiB workstation.  4 ranks is memory-safe;
  change `DFT_NPROCS` / `DFT_OMP_NUM_THREADS` only for a deliberate override.

### Added
- Initial release of `VASP_Wannier` interactive driver, `plot_wannier.py`
  plot menu, `INCAR.template`, `KPOINTS.template`, `run.sh.template`,
  and the `README.md` / `STEP_BY_STEP.md` / `CHANGELOG.md` documentation.
- Registered as `VASP_Wannier` (workflow) and `VASP_Wannier_Plot`
  (plot menu) in `/home/shahi/bin/dft_tools/registry.sh`.
- Top-level wrapper `/home/shahi/bin/VASP_Wannier`.
- Comprehensive `/home/shahi/bin/VASP/VASP_WANNIER_GUIDE.md` step-by-step
  documentation.
