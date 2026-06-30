#!/bin/bash
# ============================================================================
# Step 1: Initialize WIEN2k case (PBE start, atoms-only relaxation prep)
# Reference: WIEN2k 24.1 UG, Sec. 5.1.3 (init_lapw flags)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh

CASE="${CASE:-$(basename "$(pwd)")}"
[ -f ./config.sh ] && source ./config.sh

if [ ! -f "${CASE}.struct" ]; then
    echo "ERROR: ${CASE}.struct not found in $(pwd)"
    exit 1
fi

log_header "STEP 1 — init_lapw (vxc=${VXC}, RKmax=${RKMAX}, T=${FERMIT} Ry, ${NUMK} k-pts, prec=${PREC})"

echo "==> Initializing ${CASE}"
echo "    vxc=${VXC}  RKmax=${RKMAX}  T=${FERMIT} Ry  ${NUMK} k-pts  prec=${PREC}  ecut=${ECUT}"
run_logged "init_lapw -b -vxc ${VXC} -ecut ${ECUT} -rkmax ${RKMAX} -numk ${NUMK} -fermit ${FERMIT} -prec ${PREC}"

echo ""
echo "==> Init done. Generated input files:"
ls "${CASE}".in0 "${CASE}".in1 "${CASE}".in2 "${CASE}".inc \
   "${CASE}".inm "${CASE}".kgen "${CASE}".klist 2>/dev/null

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

echo ""
echo "Next: run 02_run_relax.sh  (PBE+DFT-D3 atoms-only relaxation, MSR1a method)"
