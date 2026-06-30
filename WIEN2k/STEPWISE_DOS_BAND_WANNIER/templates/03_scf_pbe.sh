#!/bin/bash
# ============================================================================
# Step 3: PBE SCF driver for scalar and SOC ZrTe5 runs.
#
# Scalar route:
#   - run_lapw -p
#   - save to ${CASE}_pbe_save/
#
# SOC route:
#   - restore from a converged scalar save
#   - init_so_lapw with a documented quantization axis
#   - run_lapw -p -so
#   - save to ${CASE}_pbe_soc_save/
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(detect_case)}"
ENABLE_SOC="${ENABLE_SOC:-0}"
PHASE="${PHASE:-pbe}"
SAVE_DIR="${SAVE_DIR_OVERRIDE:-${CASE}_${PHASE}_save}"
FORCE_RERUN="${FORCE_RERUN:-0}"
SOURCE_SAVE_DIR="${SOURCE_SAVE_DIR:-${CASE}_pbe_save}"
SOC_INIT_CMD="$(command -v init_so_lapw || true)"
ensure_state_file "$CASE"

if [ ! -f "${CASE}.in0" ]; then
    echo "ERROR: ${CASE}.in0 missing — run 01_init.sh first."
    exit 1
fi

if [ "$FORCE_RERUN" != "1" ] && [ -d "$SAVE_DIR" ] && [ -f "${SAVE_DIR}/${CASE}.scf" ]; then
    echo "==> ${SAVE_DIR}/ already exists with a saved SCF — skipping."
    log_note "STEP 3: ${PHASE} SCF skipped — ${SAVE_DIR}/ already present."
    exit 0
fi

restore_save_dir() {
    local src="$1"
    echo "==> Restoring SCF state from ${src}/ into cwd"
    for f in "${src}/${CASE}".* ; do
        [ -f "$f" ] && cp -p "$f" "${CASE}.$(basename "$f" | sed "s/^${CASE}\.//")" 2>/dev/null || true
    done
}

if [ "$ENABLE_SOC" = "1" ]; then
    if [ ! -d "$SOURCE_SAVE_DIR" ] || [ ! -f "${SOURCE_SAVE_DIR}/${CASE}.scf" ]; then
        echo "ERROR: scalar source save ${SOURCE_SAVE_DIR}/ not found — run scalar PBE SCF first."
        exit 1
    fi
    restore_save_dir "$SOURCE_SAVE_DIR"

    if [ ! -s "${CASE}.inso" ] || [ "${SOC_FORCE_REINIT:-0}" = "1" ]; then
        if [ -z "$SOC_INIT_CMD" ]; then
            echo "ERROR: init_so_lapw not found in PATH."
            exit 1
        fi
        log_header "STEP 3 — PBE+SOC init_so_lapw"
        echo "==> Initializing SOC with quantization axis ${SOC_DIRECTION}"
        log_cmd "printf '${SOC_DIRECTION}\\n\\n\\n\\nN\\n' | ${SOC_INIT_CMD}"
        printf "%s\n\n\n\nN\n" "${SOC_DIRECTION}" | "${SOC_INIT_CMD}"
        require_nonempty "${CASE}.inso"
        save_checkpoint "${PHASE}_initso" "${CASE}.inso" "${CASE}.struct" "${CASE}.in1"
    fi

    log_header "STEP 3 — PBE+SOC SCF (-ec ${PBE_EC} -cc ${PBE_CC} -i ${PBE_ITER})"
    echo "==> PBE+SOC SCF: ec=${PBE_EC} cc=${PBE_CC} iter=${PBE_ITER} axis=${SOC_DIRECTION}"
    run_logged "run_lapw -p -so -ec ${PBE_EC} -cc ${PBE_CC} -i ${PBE_ITER}"
else
    log_header "STEP 3 — PBE SCF (-ec ${PBE_EC} -cc ${PBE_CC} -i ${PBE_ITER})"
    echo "==> PBE SCF (scalar): ec=${PBE_EC} cc=${PBE_CC} iter=${PBE_ITER}"
    run_logged "run_lapw -p -ec ${PBE_EC} -cc ${PBE_CC} -i ${PBE_ITER}"
fi

require_nonempty "${CASE}.scf"
grep -q ":FER" "${CASE}.scf" || fail_step "${CASE}.scf has no Fermi energy after SCF"
save_checkpoint "${PHASE}_scf_live" "${CASE}.scf" "${CASE}.dayfile" "${CASE}.inso"

run_logged "save_lapw -d ${SAVE_DIR}"
require_nonempty "${SAVE_DIR}/${CASE}.scf"
[ -f "${SAVE_DIR}/${CASE}.scf" ] && cp -p "${SAVE_DIR}/${CASE}.scf" "${CASE}.scf"
[ -f "${SAVE_DIR}/${CASE}.inso" ] && cp -p "${SAVE_DIR}/${CASE}.inso" "${CASE}.inso"
save_checkpoint "${PHASE}_saved" "${SAVE_DIR}/${CASE}.scf" "${SAVE_DIR}/${CASE}.inso"

echo ""
echo "==> SCF summary:"
grep ":ENE" "${CASE}.scf" | tail -3 || true
grep ":DIS" "${CASE}.scf" | tail -1 || true
grep ":FER" "${CASE}.scf" | tail -1 || true

log_note "**Result:** ${PHASE} SCF converged. Save dir: ${SAVE_DIR}/"
if [ "$ENABLE_SOC" = "1" ]; then
    state_set_status "soc_scf" "completed"
else
    state_set_status "scalar_scf" "completed"
fi
echo ""
echo "Next: run 04_dos_band.sh  (WIEN2k-reference DOS + band structure)"
