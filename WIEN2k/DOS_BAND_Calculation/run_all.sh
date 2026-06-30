#!/bin/bash
# ============================================================================
# Master orchestrator for the phase-mode WIEN2k workflow.
#
# Asks the user (interactively) what to compute, resolves dependencies,
# handles resume of existing save dirs, and runs each phase via phase_calc.sh.
#
# Phases:  pbe  pbe_soc  pbe_mbj  pbe_mbj_soc
# Tree:    pbe → pbe_soc                 (in-place from PBE)
#          pbe → pbe_mbj → pbe_mbj_soc   (in-place from each)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(basename "$(pwd)")}"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

DFT_NOTIFY_SCRIPT="${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"
notify_dft_exit() {
    local rc=$?
    if [[ "${DFT_NOTIFY:-0}" == "1" ]]; then
        if [[ "$rc" -eq 0 ]]; then
            "$DFT_NOTIFY_SCRIPT" success "WIEN2k DOS/band workflow completed: ${CASE}" "Folder: $(pwd)" || true
        else
            "$DFT_NOTIFY_SCRIPT" failed "WIEN2k DOS/band workflow failed: ${CASE}" "Folder: $(pwd)
Exit code: $rc
Check ${CASE}.dayfile, phase logs, and lapw error files." || true
        fi
    fi
    exit "$rc"
}
trap notify_dft_exit EXIT

# Suppress -u for the menu reads (allow empty replies → defaults)
set +u

ALL_PHASES=(pbe pbe_soc pbe_mbj pbe_mbj_soc)

# ── Pre-flight ──────────────────────────────────────────────────────────────
[ -f "${CASE}.struct" ] || { echo "ERROR: ${CASE}.struct missing"; exit 1; }

echo "================================================"
echo "WIEN2k phase-mode workflow for ${CASE}"
echo "================================================"

# ── 1. Phase selection ──────────────────────────────────────────────────────
echo "Available phases: ${ALL_PHASES[*]}"
read -r -p "Phases to compute (Enter = all 4): " PHASES_INPUT
if [ -z "$PHASES_INPUT" ]; then
    PHASES=(${ALL_PHASES[@]})
else
    PHASES=($PHASES_INPUT)
fi
# Validate
for p in "${PHASES[@]}"; do
    if [[ ! " ${ALL_PHASES[*]} " =~ " ${p} " ]]; then
        echo "ERROR: unknown phase '${p}'"; exit 1
    fi
done
declare -A is_selected
for p in "${PHASES[@]}"; do is_selected[$p]=1; done
echo "  Selected: ${PHASES[*]}"
echo ""

# ── 2. vdW menu ─────────────────────────────────────────────────────────────
echo "van der Waals correction:"
echo "  0 = none"
echo "  1 = DFT-D3 with BJ damping  (Grimme JCP 132, 154104, 2010 — recommended)"
echo "  2 = DFT-D3 with zero damping"
echo "  3 = DFT-D2  (older Grimme)"
read -r -p "Choice [0]: " VDW_CHOICE
VDW_CHOICE="${VDW_CHOICE:-0}"
case "$VDW_CHOICE" in
    0) USE_VDW=0; VDW_FLAG="" ;;
    1|2) USE_VDW=1; VDW_FLAG="-dftd3" ;;   # zero/BJ chosen via case.indftd3 line
    3) USE_VDW=1; VDW_FLAG="-dftd2" ;;
    *) echo "ERROR: invalid vdW choice"; exit 1 ;;
esac
echo "  vdW: choice=${VDW_CHOICE} (flag=${VDW_FLAG:-none})"
echo ""

# If vdW chosen but indftd3 missing: pre-create from WIEN2k template with
# func=pbe (template default is "func default"; we set explicit pbe to keep
# results byte-comparable across runs).
if [ "$USE_VDW" -ne 0 ] && [ ! -f "${CASE}.indftd3" ]; then
    if [ -f "$WIENROOT/SRC_templates/template.indftd3" ]; then
        cp "$WIENROOT/SRC_templates/template.indftd3" "${CASE}.indftd3"
        sed -i 's/^func       default$/func       pbe/' "${CASE}.indftd3"
        echo "  Created ${CASE}.indftd3 from template (func=pbe)."
    else
        echo "  Note: ${CASE}.indftd3 missing — WIEN2k will auto-generate at first run_lapw -dftd3."
    fi
fi

# ── 3. Atomic relaxation ────────────────────────────────────────────────────
read -r -p "Run PBE atomic relaxation before SCF? (y/n) [n]: " ans
USE_RELAX=0
[ "${ans,,}" = "y" ] && USE_RELAX=1
echo "  Relax: $([ "$USE_RELAX" = 1 ] && echo "yes (PBE${VDW_FLAG:+ +vdW})" || echo "no")"
echo ""

# ── 4. DOS / band toggles ───────────────────────────────────────────────────
read -r -p "Compute DOS for each phase? (y/n) [y]: " ans
DO_DOS=1
[ "${ans,,}" = "n" ] && DO_DOS=0
read -r -p "Compute band structure for each phase? (y/n) [y]: " ans
DO_BAND=1
[ "${ans,,}" = "n" ] && DO_BAND=0
echo "  DOS=${DO_DOS}  Band=${DO_BAND}"
echo ""

# klist_band check (only if band requested)
if [ "$DO_BAND" = 1 ] && [ ! -f "${CASE}.klist_band" ]; then
    echo "ERROR: ${CASE}.klist_band missing but DO_BAND=1."
    echo "       Please create it manually before re-running."
    exit 1
fi

# ── 5. DOS k-point density ──────────────────────────────────────────────────
if [ "$DO_DOS" = 1 ]; then
    read -r -p "DOS k-point density (Enter = ${DOS_NUMK}): " ans
    DOS_NUMK_OVR="${ans:-${DOS_NUMK}}"
else
    DOS_NUMK_OVR="${DOS_NUMK}"
fi
echo "  DOS_NUMK = ${DOS_NUMK_OVR}"
echo ""

# ── 6. Custom convergence (optional walk-through) ───────────────────────────
read -r -p "Customize SCF convergence parameters? (y/n) [n]: " ans
if [ "${ans,,}" = "y" ]; then
    echo "(Press Enter to keep default in [brackets])"
    prompt_var() { local v="$1" desc="$2" def="$3" reply; read -r -p "  $v ($desc) [$def]: " reply; export "$v=${reply:-$def}"; }
    prompt_var PRE_EC   "pre-relax energy conv. (Ry)"  "${PRE_EC}"
    prompt_var PRE_CC   "pre-relax charge conv."       "${PRE_CC}"
    prompt_var PRE_ITER "pre-relax max iters"          "${PRE_ITER}"
    prompt_var RELAX_FC "relax force conv. (mRy/bohr)" "${RELAX_FC}"
    prompt_var RELAX_EC "relax energy conv. (Ry)"      "${RELAX_EC}"
    prompt_var RELAX_CC "relax charge conv."           "${RELAX_CC}"
    prompt_var RELAX_ITER "relax max iters"            "${RELAX_ITER}"
    prompt_var PBE_EC   "PBE SCF energy conv. (Ry)"    "${PBE_EC}"
    prompt_var PBE_CC   "PBE SCF charge conv."         "${PBE_CC}"
    prompt_var PBE_ITER "PBE SCF max iters"            "${PBE_ITER}"
    prompt_var SOC_EC   "PBE+SOC energy conv. (Ry)"    "${SOC_EC}"
    prompt_var SOC_CC   "PBE+SOC charge conv."         "${SOC_CC}"
    prompt_var SOC_ITER "PBE+SOC max iters"            "${SOC_ITER}"
    prompt_var MBJ_EC   "MBJ-phase energy conv. (Ry)"  "${MBJ_EC}"
    prompt_var MBJ_CC   "MBJ-phase charge conv."       "${MBJ_CC}"
    prompt_var MBJ_ITER "MBJ-phase max iters"          "${MBJ_ITER}"
fi
echo ""

# ── 7. Resume detection ─────────────────────────────────────────────────────
declare -A skip_phase
for p in "${ALL_PHASES[@]}"; do
    if [ -d "${CASE}_${p}" ]; then
        echo "Found existing save dir: ${CASE}_${p}/"
        read -r -p "  (s)kip phase / (r)e-run from scratch [s]: " ans
        if [ "${ans,,}" = "r" ]; then
            rm -rf "${CASE}_${p}"
            echo "  removed; will re-run."
        else
            skip_phase[$p]=1
            echo "  will skip."
        fi
    fi
done

# ── 8. Dependency resolution ────────────────────────────────────────────────
declare -A is_dep
need_dep() {
    local p="$1"
    if [ -z "${is_selected[$p]:-}" ] && [ -z "${is_dep[$p]:-}" ] && [ -z "${skip_phase[$p]:-}" ]; then
        echo "  Phase '${p}' is needed as a dependency for selected phases."
        read -r -p "    Include '${p}' silently (no DOS/band/plot for it)? (y/n) [y]: " ans
        if [ "${ans,,}" = "n" ]; then
            echo "ERROR: cannot proceed without dependency '${p}'."
            exit 1
        fi
        is_dep[$p]=1
    fi
}
NEEDS_DEPS=0
for p in "${PHASES[@]}"; do
    case "$p" in
        pbe_soc|pbe_mbj|pbe_mbj_soc)  need_dep pbe; NEEDS_DEPS=1 ;;
    esac
    case "$p" in
        pbe_mbj_soc)                  need_dep pbe_mbj; NEEDS_DEPS=1 ;;
    esac
done
[ "$NEEDS_DEPS" = 0 ] && echo "  No dependencies need to be added."
echo ""

# ── 9. Final plan summary + confirm ─────────────────────────────────────────
PHASES_TO_RUN=()
for p in "${ALL_PHASES[@]}"; do
    if [ -n "${is_selected[$p]:-}" ] || [ -n "${is_dep[$p]:-}" ]; then
        if [ -z "${skip_phase[$p]:-}" ]; then
            PHASES_TO_RUN+=("$p")
        fi
    fi
done

echo "============== PLAN =============="
echo "  Selected phases : ${PHASES[*]}"
echo "  Dependency-only : ${!is_dep[*]:-none}"
echo "  Skip (existing) : ${!skip_phase[*]:-none}"
echo "  To run, in order: ${PHASES_TO_RUN[*]:-NONE}"
echo "  vdW choice      : ${VDW_CHOICE} (${VDW_FLAG:-no flag})"
echo "  Relax           : ${USE_RELAX}"
echo "  DOS / Band      : ${DO_DOS} / ${DO_BAND}"
echo "  DOS_NUMK        : ${DOS_NUMK_OVR}"
echo "=================================="
read -r -p "Proceed? (y/n) [y]: " ans
[ "${ans,,}" = "n" ] && { echo "Aborted."; exit 0; }

# Re-enable strict mode for the actual run
set -u

# ── Export env for child scripts ────────────────────────────────────────────
export USE_VDW VDW_FLAG USE_RELAX DO_DOS DO_BAND DOS_NUMK_OVR
export PRE_EC PRE_CC PRE_ITER RELAX_FC RELAX_EC RELAX_CC RELAX_ITER
export PBE_EC PBE_CC PBE_ITER SOC_EC SOC_CC SOC_ITER MBJ_EC MBJ_CC MBJ_ITER
export DOS_NUMK DOS_KSHIFT PLOT_EMIN PLOT_EMAX

# ── Init ────────────────────────────────────────────────────────────────────
if [ ! -f "${CASE}.in0" ]; then
    log "STEP 1: init_lapw"
    bash 01_init.sh
else
    log "STEP 1: skipped (${CASE}.in0 already present)"
fi

# ── Optional relaxation ─────────────────────────────────────────────────────
if [ "$USE_RELAX" = 1 ]; then
    if [ -d "${CASE}_relaxed" ]; then
        log "STEP 2: relaxation skipped (${CASE}_relaxed/ exists)"
    else
        log "STEP 2: PBE relaxation (vdW=${VDW_CHOICE})"
        bash 02_relax.sh
    fi
fi

# ── Phase loop ──────────────────────────────────────────────────────────────
LAST_RUN=""
for p in "${PHASES_TO_RUN[@]}"; do
    # Determine FULL_OUTPUT (1 if user-selected, 0 if dep-only)
    FO=0
    [ -n "${is_selected[$p]:-}" ] && FO=1

    # Special restore: pbe_mbj must start from clean PBE state.
    # If the previous run was pbe_soc, the cwd has SOC modifications.
    # Restore from CASE_pbe/ to get back to clean PBE state.
    if [ "$p" = "pbe_mbj" ] && [ "$LAST_RUN" = "pbe_soc" ]; then
        log "  Restoring PBE state from ${CASE}_pbe/ before MBJ branch"
        for f in "${CASE}_pbe/${CASE}".* ; do
            [ -f "$f" ] && cp -p "$f" "${CASE}.$(basename "$f" | sed "s/^${CASE}\.//")" 2>/dev/null || true
        done
    fi

    log "PHASE ${p}  (full_output=${FO})"
    FULL_OUTPUT=$FO bash phase_calc.sh "$p"
    LAST_RUN="$p"
done

log "=== Workflow complete ==="
echo ""
echo "Per-phase output files:"
for p in "${PHASES[@]}"; do
    [ -f "${CASE}_${p}_band_dos.pdf" ] && ls -lh "${CASE}_${p}_band_dos.pdf" "${CASE}_${p}_band_dos.png" 2>/dev/null
done
