# wien2k_tools — canonical script library

Created 2026-05-04. **Source of truth** for custom WIEN2k scripts I (Claude) author.
For new scripts: write here first, then copy into the working dir to run.

## Scripts

| File | Purpose |
|---|---|
| `zrte5_extract_data.py` | Walk per-pressure dirs, parse struct/scf/spaghetti, emit `data.json` |
| `zrte5_build_manuscript.py` | `data.json` → `ZrTe5_manuscript.md` |
| `zrte5_build_pdf.py` | Markdown → PDF (reportlab); embeds combined band+DOS figures |
| `interp_klist_band.py` | Densify a sparse WIEN2k klist_band by inserting N interior pts/segment |
| `gen_klist_oc.py` | Generate dense WIEN2k klist for orthorhombic C-centered (oC) Bravais lattice from struct |
| `band_only_TEMPLATE.sh` | Template wrapper for band-only re-run (restore SCF state → lapw1 -band → lapw2 -qtl -band → spaghetti → plot → save to `_v2/`) |

## Workflow convention (per user, 2026-05-04)

> "Make folder there [bin/wien2k_tools/] and copy and run from there"

1. Author / edit a new script in `/home/shahi/bin/wien2k_tools/`
2. `cp` it into the WIEN2k working directory it's needed in
3. Run from the working directory
4. If you change the script in a working dir, **port the change back to bin/** immediately

## NOT in this dir

The per-case **11-script set** (config.sh, _log_helper.sh, 01_init.sh, 02_relax.sh,
phase_calc.sh, 06_plot_dos_band.py, 07_plot_element_projected.py, gen_case_int.py,
combine_phases_plot.py, redo_dos.sh, replot_from_save.sh, run_all.sh) lives inside
each working dir (e.g., `/home/shahi/WIEN2k/ZrTe5_2Gpa/`) — these are the standard
phase-mode workflow scripts, not custom Claude-authored tools.
