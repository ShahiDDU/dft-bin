#!/bin/bash
# orchestrate_band_v2_all.sh — master driver for the 25 band-only re-runs
# across all 7 pressures × 4 phases (with Ambient PBE/PBE+SOC reused from
# Amb_repeat, and 1 GPa PBE already done).
#
# Run this from anywhere; it executes everything in sequence and logs to
# /home/shahi/WIEN2k/band_v2_master.log
set -uo pipefail

LOG=/home/shahi/WIEN2k/band_v2_master.log
exec > >(tee -a "$LOG") 2>&1
echo "================================================================"
echo "[$(date)] orchestrate_band_v2_all.sh START"
echo "================================================================"

SETUP=/home/shahi/bin/wien2k_tools/setup_band_subfolder.sh
RUN=/home/shahi/bin/wien2k_tools/run_band_only.sh

# ── (Pressure dir, source save dir, source case name, new subdir, phase) ──
# Format: PDIR | SOURCE_SAVE | SOURCE_CASE | NEW_SUBDIR (= NEW_CASE) | PHASE_KIND
JOBS=(
    # Ambient — 2 jobs (PBE/SOC come from Amb_repeat reuse, see end of script)
    "/home/shahi/WIEN2k/ZrTe5_Amb|ZrTe5_Amb_SOC_pbe_mbj|ZrTe5_Amb_SOC|Amb_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_Amb|ZrTe5_Amb_SOC_MBJ_pbe|ZrTe5_final|Amb_band_pbe_mbj_soc|pbe_mbj_soc"
    # 1 GPa — 3 jobs (PBE already done as ZrTe5_1Gpa_pbe_v2 in earlier work; we'll re-do as 1Gpa_band_pbe to match new convention)
    "/home/shahi/WIEN2k/ZrTe5_1Gpa|ZrTe5_1Gpa_pbe|ZrTe5_1Gpa|1Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_1Gpa|ZrTe5_1Gpa_pbe_soc|ZrTe5_1Gpa|1Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_1Gpa|ZrTe5_1Gpa_pbe_mbj|ZrTe5_1Gpa|1Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_1Gpa|ZrTe5_1Gpa_pbe_mbj_soc|ZrTe5_1Gpa|1Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
    # 2 GPa — 4 jobs
    "/home/shahi/WIEN2k/ZrTe5_2Gpa|ZrTe5_2Gpa_pbe|ZrTe5_2Gpa|2Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_2Gpa|ZrTe5_2Gpa_pbe_soc|ZrTe5_2Gpa|2Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_2Gpa|ZrTe5_2Gpa_pbe_mbj|ZrTe5_2Gpa|2Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_2Gpa|ZrTe5_2Gpa_pbe_mbj_soc|ZrTe5_2Gpa|2Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
    # 3 GPa — 4 jobs
    "/home/shahi/WIEN2k/ZrTe5_3Gpa|ZrTe5_3Gpa_pbe|ZrTe5_3Gpa|3Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_3Gpa|ZrTe5_3Gpa_pbe_soc|ZrTe5_3Gpa|3Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_3Gpa|ZrTe5_3Gpa_pbe_mbj|ZrTe5_3Gpa|3Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_3Gpa|ZrTe5_3Gpa_pbe_mbj_soc|ZrTe5_3Gpa|3Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
    # 4 GPa — 4 jobs
    "/home/shahi/WIEN2k/ZrTe5_4Gpa|ZrTe5_4Gpa_pbe|ZrTe5_4Gpa|4Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_4Gpa|ZrTe5_4Gpa_pbe_soc|ZrTe5_4Gpa|4Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_4Gpa|ZrTe5_4Gpa_pbe_mbj|ZrTe5_4Gpa|4Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_4Gpa|ZrTe5_4Gpa_pbe_mbj_soc|ZrTe5_4Gpa|4Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
    # 5 GPa — 4 jobs
    "/home/shahi/WIEN2k/ZrTe5_5Gpa|ZrTe5_5Gpa_pbe|ZrTe5_5Gpa|5Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_5Gpa|ZrTe5_5Gpa_pbe_soc|ZrTe5_5Gpa|5Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_5Gpa|ZrTe5_5Gpa_pbe_mbj|ZrTe5_5Gpa|5Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_5Gpa|ZrTe5_5Gpa_pbe_mbj_soc|ZrTe5_5Gpa|5Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
    # 6 GPa — 4 jobs
    "/home/shahi/WIEN2k/ZrTe5_6Gpa|ZrTe5_6Gpa_pbe|ZrTe5_6Gpa|6Gpa_band_pbe|pbe"
    "/home/shahi/WIEN2k/ZrTe5_6Gpa|ZrTe5_6Gpa_pbe_soc|ZrTe5_6Gpa|6Gpa_band_pbe_soc|pbe_soc"
    "/home/shahi/WIEN2k/ZrTe5_6Gpa|ZrTe5_6Gpa_pbe_mbj|ZrTe5_6Gpa|6Gpa_band_pbe_mbj|pbe_mbj"
    "/home/shahi/WIEN2k/ZrTe5_6Gpa|ZrTe5_6Gpa_pbe_mbj_soc|ZrTe5_6Gpa|6Gpa_band_pbe_mbj_soc|pbe_mbj_soc"
)

NJOBS=${#JOBS[@]}
SUCCESS=0; FAIL=0; FAILED_NAMES=()

# ── Phase 1: Setup ──────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "Phase 1: SETUP all $NJOBS subfolders"
echo "============================================================"

for j in "${JOBS[@]}"; do
    PDIR=$(echo "$j" | cut -d'|' -f1)
    SRC=$(echo "$j" | cut -d'|' -f2)
    SCASE=$(echo "$j" | cut -d'|' -f3)
    NEW=$(echo "$j" | cut -d'|' -f4)
    KIND=$(echo "$j" | cut -d'|' -f5)
    if bash "$SETUP" "$PDIR" "$SRC" "$SCASE" "$NEW" "$NEW" "$KIND" 2>&1 | tail -1; then :; else
        echo "  SETUP FAILED for $NEW"; FAILED_NAMES+=("$NEW (setup)")
    fi
done

# ── Phase 2: Run band-only ──────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "Phase 2: RUN $NJOBS band-only jobs sequentially"
echo "============================================================"

for j in "${JOBS[@]}"; do
    PDIR=$(echo "$j" | cut -d'|' -f1)
    NEW=$(echo "$j" | cut -d'|' -f4)
    KIND=$(echo "$j" | cut -d'|' -f5)
    SUBDIR="$PDIR/$NEW"
    if [ ! -d "$SUBDIR" ]; then
        echo "  SKIP: $NEW (subfolder missing)"
        FAIL=$((FAIL+1)); FAILED_NAMES+=("$NEW (no subfolder)")
        continue
    fi
    cp -p "$RUN" "$SUBDIR/run_band_only.sh"
    echo ""
    echo "[$(date '+%H:%M:%S')] >>> Job $((SUCCESS+FAIL+1))/$NJOBS: $NEW (phase=$KIND)"
    if (cd "$SUBDIR" && bash run_band_only.sh "$KIND") 2>&1 | tail -10; then
        SUCCESS=$((SUCCESS+1))
        echo "  ✓ DONE: $NEW"
    else
        FAIL=$((FAIL+1)); FAILED_NAMES+=("$NEW (run)")
        echo "  ✗ FAILED: $NEW"
    fi
done

# ── Phase 3: Reuse Amb_repeat for Ambient PBE/SOC ──────────────────────────
echo ""
echo "============================================================"
echo "Phase 3: Mirror Amb_repeat (PBE+PBE_SOC) into the subfolder convention"
echo "============================================================"

# We just symlink/copy plots from Amb_repeat so the 7-pressure 2x2 plot can find them
mkdir -p /home/shahi/WIEN2k/ZrTe5_Amb/Amb_band_pbe
mkdir -p /home/shahi/WIEN2k/ZrTe5_Amb/Amb_band_pbe_soc

# Copy spaghetti, qtl, scf, struct, klist_band from Amb_repeat — rename to Amb_band_<phase>.*
for src_dst in "ZrTe5_Amb_repeat_pbe:Amb_band_pbe" "ZrTe5_Amb_repeat_pbe_soc:Amb_band_pbe_soc"; do
    SRC_NAME=$(echo $src_dst | cut -d: -f1)
    DST_NAME=$(echo $src_dst | cut -d: -f2)
    SRC=/home/shahi/WIEN2k/ZrTe5_Amb_repeat/$SRC_NAME
    DST=/home/shahi/WIEN2k/ZrTe5_Amb/$DST_NAME
    for ext in spaghetti_ene qtl scf struct klist_band bands.agr outputt; do
        f=$SRC/ZrTe5_Amb_repeat.${ext}
        [ -f "$f" ] && cp -p "$f" "$DST/${DST_NAME}.${ext}"
    done
    # Also copy the original Amb DOS files for plotting (from old SCF save dir)
    PHASE=${DST_NAME#Amb_band_}
    OLD=/home/shahi/WIEN2k/ZrTe5_Amb/ZrTe5_Amb_SOC_${PHASE}
    if [ -d "$OLD" ]; then
        for de in dos1ev dos2ev dos3ev; do
            [ -f "$OLD/ZrTe5_Amb_SOC.$de" ] && cp -p "$OLD/ZrTe5_Amb_SOC.$de" "$DST/${DST_NAME}.${de}"
        done
    fi
    # Plot scripts
    for s in 06_plot_dos_band.py 07_plot_element_projected.py; do
        [ -f /home/shahi/WIEN2k/ZrTe5_Amb/$s ] && cp -p /home/shahi/WIEN2k/ZrTe5_Amb/$s $DST/$s
    done
    # Now invoke plot
    (cd $DST && python3 06_plot_dos_band.py $DST_NAME v2 2>&1 | tail -3) || true
    (cd $DST && python3 07_plot_element_projected.py $DST_NAME v2 2>&1 | tail -3) || true
    echo "  ✓ Mirrored $SRC_NAME → $DST_NAME"
done

# ── Final summary ───────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "[$(date)] orchestrate_band_v2_all.sh DONE"
echo "  Successful: $SUCCESS / $NJOBS"
echo "  Failed    : $FAIL"
[ ${#FAILED_NAMES[@]} -gt 0 ] && printf "  Failed list:\n%s\n" "${FAILED_NAMES[@]/#/    - }"
echo "============================================================"
