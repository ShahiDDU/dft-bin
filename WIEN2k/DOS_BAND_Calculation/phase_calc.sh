#!/bin/bash
# ============================================================================
# phase_calc.sh PHASE_LABEL
#
# Runs ONE phase end-to-end: SCF → DOS → band → plot → save.
#
# PHASE_LABEL ∈ { pbe, pbe_soc, pbe_mbj, pbe_mbj_soc }
#
# Inputs (env, set by run_all.sh):
#   USE_VDW       : 0 / 1 / 2 / 3 (0 = none)
#   VDW_FLAG      : "" or "-dftd3" (or other)
#   DO_DOS        : 0 / 1
#   DO_BAND       : 0 / 1
#   FULL_OUTPUT   : 0 = dep-only (skip DOS/band/plot), 1 = full
#   DOS_NUMK_OVR  : optional override for DOS k-point count (else config.sh)
#
# Convention:
#   - Spaghetti is invoked with -p ALWAYS (triggers per-process outputso merge).
#   - After save_lapw -d <DIR>, .scf is restored from <DIR> (save_lapw deletes it).
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(basename "$(pwd)")}"
PHASE="${1:?usage: phase_calc.sh <pbe|pbe_soc|pbe_mbj|pbe_mbj_soc>}"
USE_VDW="${USE_VDW:-0}"
VDW_FLAG="${VDW_FLAG:-}"
DO_DOS="${DO_DOS:-1}"
DO_BAND="${DO_BAND:-1}"
FULL_OUTPUT="${FULL_OUTPUT:-1}"
DOS_NUMK_USE="${DOS_NUMK_OVR:-${DOS_NUMK}}"

# ── Per-phase flags ─────────────────────────────────────────────────────────
case "$PHASE" in
    pbe)         SOC_FLAG=""    ; NEEDS_MBJ_RECIPE=0 ; EC="$PBE_EC" ; CC="$PBE_CC" ; ITER="$PBE_ITER" ;;
    pbe_soc)     SOC_FLAG="-so" ; NEEDS_MBJ_RECIPE=0 ; EC="$SOC_EC" ; CC="$SOC_CC" ; ITER="$SOC_ITER" ;;
    pbe_mbj)     SOC_FLAG=""    ; NEEDS_MBJ_RECIPE=1 ; EC="$MBJ_EC" ; CC="$MBJ_CC" ; ITER="$MBJ_ITER" ;;
    pbe_mbj_soc) SOC_FLAG="-so" ; NEEDS_MBJ_RECIPE=0 ; EC="$MBJ_EC" ; CC="$MBJ_CC" ; ITER="$MBJ_ITER" ;;
    *) echo "ERROR: unknown phase '$PHASE'"; exit 1 ;;
esac

SAVE_DIR="${CASE}_${PHASE}"
log_header "PHASE ${PHASE} — SCF (SOC=${SOC_FLAG:-no}, MBJ-recipe=${NEEDS_MBJ_RECIPE}, vdW=${USE_VDW})"

# ── Pre-flight: ensure SOC inputs exist AND are non-empty ──────────────────
# init_lapw -b creates empty placeholder .inso — must check size, not just existence.
if [ "$SOC_FLAG" = "-so" ]; then
    if [ ! -s "${CASE}.inso" ]; then
        echo "==> ${CASE}.inso missing or empty — running init_so_lapw (default answers)"
        # init_so_lapw is interactive; pipe blank lines to accept all defaults
        # (non-magnetic system: default magnetization axis, no RLO, all atoms with SOC)
        run_logged "printf '\\n\\n\\n\\n\\n\\n' | init_so_lapw"
        if [ ! -s "${CASE}.inso" ]; then
            echo "ERROR: init_so_lapw did not create a valid ${CASE}.inso."
            echo "       Provide one manually (typical content: 4 0 0; -10 1.9; 0 0 1; 0; 0 0)"
            exit 1
        fi
    fi
    if [ ! -s "${CASE}.in2c" ]; then
        run_logged "cp ${CASE}.in2 ${CASE}.in2c"
    fi
fi

# ── MBJ recipe (only for pbe_mbj; pbe_mbj_soc inherits MBJ in0 from pbe_mbj) ──
if [ "$NEEDS_MBJ_RECIPE" = 1 ]; then
    echo ""
    echo "==> init_mbj_lapw recipe (UG Sec.5.2.20)"
    run_logged "echo '1' | init_mbj_lapw"
    echo "==> single-cycle SCF to populate r2v + tausum"
    run_logged "run_lapw -p ${VDW_FLAG} -NI -i 1 -ec ${PRE_EC} -cc ${PRE_CC} || true"
    run_logged "echo '1' | init_mbj_lapw"
fi

# ── SCF ─────────────────────────────────────────────────────────────────────
echo ""
echo "==> SCF: -ec ${EC} -cc ${CC} -i ${ITER} ${SOC_FLAG} ${VDW_FLAG}"
run_logged "run_lapw -p ${SOC_FLAG} ${VDW_FLAG} -ec ${EC} -cc ${CC} -i ${ITER}"

# ── Save ────────────────────────────────────────────────────────────────────
run_logged "save_lapw -d ${SAVE_DIR}"
[ -f "${SAVE_DIR}/${CASE}.scf" ] && cp -p "${SAVE_DIR}/${CASE}.scf" "${CASE}.scf" || true

echo ""
echo "==> SCF summary:"
grep ":ENE" "${CASE}.scf" | tail -3 || true
grep ":DIS" "${CASE}.scf" | tail -1 || true
grep ":FER" "${CASE}.scf" | tail -1 || true
grep "ec cc fc and str_conv" "${CASE}.scf" | tail -1 || true

# ── Stop here if dep-only mode ──────────────────────────────────────────────
if [ "$FULL_OUTPUT" = 0 ]; then
    log_note "**${PHASE}**: dep-only — no DOS/band/plot."
    echo "PHASE ${PHASE}: dep-only mode (no DOS/band/plot). Done."
    exit 0
fi

# ──────────────────────────────────────────────────────────────────────────
# DOS
# ──────────────────────────────────────────────────────────────────────────
if [ "$DO_DOS" = 1 ]; then
    log_header "PHASE ${PHASE} — DOS  (${DOS_NUMK_USE} k-pts, tetrahedron)"

    [ -f "${CASE}.klist_scf" ] || run_logged "cp ${CASE}.klist ${CASE}.klist_scf"
    [ -f "${CASE}.kgen_scf"  ] || run_logged "cp ${CASE}.kgen  ${CASE}.kgen_scf"

    run_logged "printf '%s\\n%s\\n' ${DOS_NUMK_USE} ${DOS_KSHIFT} | x kgen"
    run_logged "x lapw1 -p"
    if [ "$SOC_FLAG" = "-so" ]; then
        run_logged "x lapwso -p"
    fi
    run_logged "x lapw2 -p ${SOC_FLAG} -qtl"
    run_logged "x tetra ${SOC_FLAG}"
    if [ ! -s "${CASE}.dos1ev" ]; then
        run_logged "x tetra ${SOC_FLAG}"
    fi

    run_logged "cp ${CASE}.klist_scf ${CASE}.klist"
    run_logged "cp ${CASE}.kgen_scf  ${CASE}.kgen"
    log_note "DOS file: $(ls -lh "${CASE}.dos1ev" 2>/dev/null | awk '{print $5}')"
fi

# ──────────────────────────────────────────────────────────────────────────
# Band structure
# ──────────────────────────────────────────────────────────────────────────
if [ "$DO_BAND" = 1 ]; then
    log_header "PHASE ${PHASE} — Band structure (parallel; user-provided klist_band)"

    if [ ! -f "${CASE}.klist_band" ]; then
        echo "ERROR: ${CASE}.klist_band missing."
        echo "       Please create it manually before re-running this phase."
        exit 1
    fi

    [ -f "${CASE}.klist_scf" ] || run_logged "cp ${CASE}.klist ${CASE}.klist_scf"
    run_logged "cp ${CASE}.klist_band ${CASE}.klist"

    # Purge any stale per-process or master band files (avoid stale-master trap)
    run_logged "rm -f ${CASE}.klist_[1-9]* ${CASE}.klist_band_[1-9]* 2>/dev/null || true"
    run_logged "rm -f ${CASE}.energy ${CASE}.energy_[1-9]* 2>/dev/null || true"
    run_logged "rm -f ${CASE}.energyso ${CASE}.energyso_[1-9]* ${CASE}.energysodn ${CASE}.energysodn_[1-9]* ${CASE}.energydum ${CASE}.energydum_[1-9]* 2>/dev/null || true"
    run_logged "rm -f ${CASE}.output1 ${CASE}.output1_[1-9]* ${CASE}.outputso ${CASE}.outputso_[1-9]* 2>/dev/null || true"
    run_logged "rm -f ${CASE}.spaghetti_ene ${CASE}.spaghetti_ps ${CASE}.bands.agr ${CASE}.qtl 2>/dev/null || true"

    run_logged "x lapw1 -p -band"
    if [ "$SOC_FLAG" = "-so" ]; then
        run_logged "x lapwso -p"
    fi
    run_logged "x lapw2 -p ${SOC_FLAG} -qtl -band"

    # Inject Fermi level into case.insp before spaghetti
    EF=$(grep "EF=" "${CASE}.in1" 2>/dev/null | head -1 | sed 's/.*EF=//;s/ .*//' | cut -c1-15)
    [ -z "$EF" ] && EF=$(grep ":FER" "${CASE}.scf" | tail -1 | awk '{print $NF}')
    cat > "${CASE}.insp" <<EOF
### Figure configuration
 5.0   3.0
10.0  15.0   3.0
 1.0   4
 1.0   1    1
 1.1   2    4
### Data configuration
${PLOT_EMIN:--4.0}   ${PLOT_EMAX:-3.0}  2
1      ${EF}
1   999
0      1    0.2
EOF

    # spaghetti -p triggers per-process outputso merge (mandatory in WIEN2k 24.1)
    run_logged "x spaghetti -p ${SOC_FLAG}"

    # Sanity: k-points produced should match klist_band rows
    KEXP=$(grep -cE "^[A-Z ]" "${CASE}.klist_band" || echo 0)
    KGOT=$(awk '/^ *bandindex:[[:space:]]*1$/{f=1;n=0;next} /^ *bandindex:/{f=0} f && NF==5{n++} END{print n}' "${CASE}.spaghetti_ene" 2>/dev/null || echo 0)
    if [ "$KGOT" -ne "$KEXP" ]; then
        echo "WARNING: spaghetti k-pt count mismatch (klist=${KEXP}, spaghetti=${KGOT})."
    fi

    run_logged "cp ${CASE}.klist_scf ${CASE}.klist"
    log_note "Band file: $(ls -lh "${CASE}.spaghetti_ene" 2>/dev/null | awk '{print $5}')  ${KGOT} k-pts"
fi

# ──────────────────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────────────────
if [ "$DO_DOS" = 1 ] || [ "$DO_BAND" = 1 ]; then
    log_header "PHASE ${PHASE} — Publication plot"
    # 06_plot_dos_band.py CASE [LABEL]
    # LABEL is appended to filename (and used in title)
    run_logged "python3 06_plot_dos_band.py ${CASE} ${PHASE}"
fi

# ──────────────────────────────────────────────────────────────────────────
# Copy DOS / band / plot files into the save dir
# ──────────────────────────────────────────────────────────────────────────
for f in "${CASE}.dos1ev" "${CASE}.dos2ev" "${CASE}.spaghetti_ene" "${CASE}.bands.agr" \
         "${CASE}_${PHASE}_band_dos.pdf" "${CASE}_${PHASE}_band_dos.png"; do
    [ -f "$f" ] && cp -p "$f" "${SAVE_DIR}/" 2>/dev/null || true
done

echo ""
echo "PHASE ${PHASE}: complete  →  results in ${SAVE_DIR}/  +  ${CASE}_${PHASE}_band_dos.{pdf,png}"
