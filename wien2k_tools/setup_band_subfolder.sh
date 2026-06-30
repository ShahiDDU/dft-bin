#!/bin/bash
# setup_band_subfolder.sh — set up one (pressure, phase) subfolder for band-only re-run.
#
# Usage:
#   setup_band_subfolder.sh PRESSURE_DIR SOURCE_SAVE_DIR SOURCE_CASE NEW_SUBDIR_NAME NEW_CASE_NAME PHASE_KIND
#
# Args:
#   PRESSURE_DIR     full path of pressure dir, e.g. /home/shahi/WIEN2k/ZrTe5_2Gpa
#   SOURCE_SAVE_DIR  name of save dir under PRESSURE_DIR, e.g. ZrTe5_2Gpa_pbe_mbj
#   SOURCE_CASE      WIEN2k case name in source dir, e.g. ZrTe5_2Gpa  (or ZrTe5_final for ambient mbj_soc)
#   NEW_SUBDIR_NAME  new subfolder name, e.g. 2Gpa_band_pbe_mbj
#   NEW_CASE_NAME    new case name (= NEW_SUBDIR_NAME), e.g. 2Gpa_band_pbe_mbj
#   PHASE_KIND       one of: pbe | pbe_soc | pbe_mbj | pbe_mbj_soc
#
# Copies SCF state files from SOURCE_SAVE_DIR/SOURCE_CASE.* to NEW_SUBDIR_NAME/NEW_CASE_NAME.*
# Copies klist_band from PRESSURE_DIR (already dense). Copies .machines.

set -euo pipefail
PDIR="$1"; SRC="$2"; SCASE="$3"; NEW="$4"; NCASE="$5"; KIND="$6"

cd "$PDIR"
SRC_PATH="$PDIR/$SRC"

[ -d "$SRC_PATH" ] || { echo "ERROR: source $SRC_PATH not found"; exit 1; }

# Create new subfolder
mkdir -p "$NEW"

# Whitelist of file extensions to copy by phase kind (incl DOS for plot panel)
case "$KIND" in
    pbe)         EXTS="struct in0 in1 in2 inc inm indftd3 vsp vns clmsum scf insp inst dos1ev dos2ev dos3ev" ;;
    pbe_soc)     EXTS="struct in0 in1 in2 in2c inc inm inso indftd3 vsp vns clmsum scf insp inst dos1ev dos2ev dos3ev" ;;
    pbe_mbj)     EXTS="struct in0 in0_grr in0abp in1 in2 inc inm inm_tau indftd3 inq vsp vns r2v tausum clmsum scf insp inst int dos1ev dos2ev dos3ev" ;;
    pbe_mbj_soc) EXTS="struct in0 in0_grr in0abp in1 in2 in2c inc inm inm_tau inso indftd3 inq vsp vns r2v tausum clmsum scf insp inst int dos1ev dos2ev dos3ev" ;;
    *) echo "ERROR: unknown PHASE_KIND $KIND"; exit 1 ;;
esac

copied=0
for ext in $EXTS; do
    if [ -f "$SRC_PATH/${SCASE}.${ext}" ]; then
        cp -p "$SRC_PATH/${SCASE}.${ext}" "$NEW/${NCASE}.${ext}"
        copied=$((copied+1))
    fi
done

# Klist (from pressure dir master copy — already dense)
KLIST_SRC="$PDIR/${SCASE}.klist_band"
# For Ambient SOC variant or ZrTe5_final case-name override, derive klist from the standard pressure case
if [ ! -f "$KLIST_SRC" ]; then
    # Ambient: case=ZrTe5_Amb_SOC but klist might be there
    KLIST_SRC="$(dirname $PDIR)/ZrTe5_Amb/ZrTe5_Amb_SOC.klist_band"
fi
[ -f "$KLIST_SRC" ] || { echo "ERROR: no klist_band found at $KLIST_SRC"; exit 1; }
cp -p "$KLIST_SRC" "$NEW/${NCASE}.klist_band"

# .machines (from pressure dir)
[ -f "$PDIR/.machines" ] && cp -p "$PDIR/.machines" "$NEW/.machines"

# Plot scripts (06 and 07 — per-case style; need them in subfolder for cwd-detection)
for s in 06_plot_dos_band.py 07_plot_element_projected.py; do
    if [ -f "$PDIR/$s" ]; then cp -p "$PDIR/$s" "$NEW/$s"; fi
done

echo "  ✓ $NEW/  ($copied files copied, klist + .machines + plot scripts)"
