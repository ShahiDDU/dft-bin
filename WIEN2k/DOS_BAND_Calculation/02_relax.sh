#!/bin/bash
# ============================================================================
# Step 2: PBE atomic-position relaxation (lattice fixed)
#
# Method:  MSR1a force minimisation via run_lapw -min  (UG Sec.5.3.2)
# Functional: PBE [+ vdW correction if USE_VDW != 0]
# (mBJ cannot do force minimisation; SOC must NOT be used with MSR1a — F. Tran.)
#
# Inputs (env):
#   USE_VDW     : 0 / 1 / 2 / 3   (chosen by run_all.sh; 0 = no vdW)
#   VDW_FLAG    : "" or "-dftd3" (or other)  (chosen by run_all.sh)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(basename "$(pwd)")}"
USE_VDW="${USE_VDW:-0}"
VDW_FLAG="${VDW_FLAG:-}"

log_header "STEP 2 — PBE atomic relaxation (MSR1a, vdW=${USE_VDW})"

if [ ! -f "${CASE}.in0" ]; then
    echo "ERROR: Run 01_init.sh first."
    exit 1
fi
if [ "$USE_VDW" -ne 0 ] && [ ! -f "${CASE}.indftd3" ]; then
    echo "ERROR: ${CASE}.indftd3 missing but USE_VDW=$USE_VDW requires it."
    exit 1
fi

LAT_BEFORE=$(awk 'NR==4' "${CASE}.struct")
echo "==> Initial lattice: ${LAT_BEFORE}"

# Phase A: pre-relax SCF
echo ""
echo "==> Phase A: pre-relax SCF  (-ec ${PRE_EC} -cc ${PRE_CC} -i ${PRE_ITER} ${VDW_FLAG})"
run_logged "run_lapw -p -i ${PRE_ITER} -ec ${PRE_EC} -cc ${PRE_CC} ${VDW_FLAG}"
grep ":FGL" "${CASE}.scf" | tail -8 || true
run_logged "save_lapw -d ${CASE}_starting"
[ -f "${CASE}_starting/${CASE}.scf" ] && cp -p "${CASE}_starting/${CASE}.scf" "${CASE}.scf" || true

# Phase B: MSR1a
echo ""
echo "==> Phase B: MSR1a relaxation  (-fc ${RELAX_FC} -ec ${RELAX_EC} -cc ${RELAX_CC} -i ${RELAX_ITER} ${VDW_FLAG})"
run_logged "run_lapw -p -min -fc ${RELAX_FC} -ec ${RELAX_EC} -cc ${RELAX_CC} -i ${RELAX_ITER} ${VDW_FLAG}"
echo ""
echo "==> Final forces:"
grep ":FGL" "${CASE}.scf" | tail -8 || true

# Lattice sanity
LAT_AFTER=$(awk 'NR==4' "${CASE}.struct")
if [ "${LAT_BEFORE}" != "${LAT_AFTER}" ]; then
    echo "ERROR: lattice changed during relaxation!"
    echo "  Before: ${LAT_BEFORE}"
    echo "  After:  ${LAT_AFTER}"
    exit 1
fi
echo "==> Lattice preserved ✓"

run_logged "save_lapw -d ${CASE}_relaxed"
[ -f "${CASE}_relaxed/${CASE}.scf" ] && cp -p "${CASE}_relaxed/${CASE}.scf" "${CASE}.scf" || true

log_note "**Relaxation done** — saved to ${CASE}_relaxed/"
log_note "- Final lattice: $(awk 'NR==4' "${CASE}.struct")"
log_note "- Last energy: $(grep ':ENE' "${CASE}.scf" 2>/dev/null | tail -1)"

echo ""
echo "Next: phase_calc.sh <pbe|pbe_soc|pbe_mbj|pbe_mbj_soc> (driven by run_all.sh)"
