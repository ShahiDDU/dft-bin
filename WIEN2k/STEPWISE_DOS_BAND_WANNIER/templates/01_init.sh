#!/bin/bash
# ============================================================================
# Step 1: Initialize WIEN2k case (PBE start, atoms-only relaxation prep)
# Reference: WIEN2k 24.1 UG, Sec. 5.1.3 (init_lapw flags)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh

CASE="${CASE:-$(detect_case)}"
[ -f ./config.sh ] && source ./config.sh
CASE="${CASE:-$(detect_case)}"
ensure_state_file "$CASE"

if [ ! -f "${CASE}.struct" ]; then
    echo "ERROR: ${CASE}.struct not found in $(pwd)"
    exit 1
fi

log_header "STEP 1 — init_lapw (vxc=${VXC}, RKmax=${RKMAX}, T=${FERMIT} Ry, ${NUMK} k-pts, prec=${PREC})"

echo "==> Initializing ${CASE}"
echo "    vxc=${VXC}  RKmax=${RKMAX}  T=${FERMIT} Ry  ${NUMK} k-pts  prec=${PREC}  ecut=${ECUT}"
run_logged "init_lapw -b -vxc ${VXC} -ecut ${ECUT} -rkmax ${RKMAX} -numk ${NUMK} -fermit ${FERMIT} -prec ${PREC}"
require_nonempty "${CASE}.in0" "${CASE}.in1" "${CASE}.in2" "${CASE}.klist" "${CASE}.kgen"
save_checkpoint "initialization" "${CASE}.in0" "${CASE}.in1" "${CASE}.in2" "${CASE}.klist" "${CASE}.kgen"

echo ""
echo "==> Init done. Generated input files:"
ls "${CASE}".in0 "${CASE}".in1* "${CASE}".in2* "${CASE}".inc \
   "${CASE}".inm "${CASE}".kgen "${CASE}".klist 2>/dev/null || true

# ---- Verify initial state ----
echo ""
echo "==> Sanity check:"
grep "^TOT" "${CASE}.in0" | head -1
echo "    First line of klist (should show num. k-pts):"
head -1 "${CASE}.klist"

# ---- Log result ----
log_note "**Result:**  init_lapw completed successfully."
log_note "- in0 line 1: $(grep '^TOT' "${CASE}.in0" | head -1)"
log_note "- klist line 1: $(head -1 "${CASE}.klist")"
state_set_status "initialization" "completed"

echo ""
echo "Next: run scalar SCF from stepwise_runner.sh or bash 03_scf_pbe.sh"
