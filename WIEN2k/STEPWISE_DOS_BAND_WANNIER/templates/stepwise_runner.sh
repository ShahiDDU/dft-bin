#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(detect_case)}"
ensure_state_file "$CASE"

scalar_save_dir() {
    echo "${SCALAR_SAVE_DIR:-${CASE}_pbe_save}"
}

soc_save_dir() {
    echo "${SOC_SAVE_DIR:-${CASE}_pbe_soc_save}"
}

scalar_wann_dir() {
    echo "${CASE}_${WANN_SUBDIR_SUFFIX_SCALAR:-pbe_w2w_nohdlo}"
}

soc_wann_dir() {
    echo "${CASE}_${WANN_SUBDIR_SUFFIX_SOC:-pbe_soc_w2w_nohdlo}"
}

show_status() {
    echo ""
    echo "Case: ${CASE}"
    echo "Folder: $PWD"
    echo "Key files:"
    [ -f "${CASE}.struct" ] && echo "  struct: yes" || echo "  struct: no"
    [ -f "${CASE}.klist_band" ] && echo "  klist_band: yes" || echo "  klist_band: no"
    [ -f "${CASE}.in0" ] && echo "  init: yes" || echo "  init: no"
    [ -f "$(scalar_save_dir)/${CASE}.scf" ] && echo "  scalar save: yes ($(scalar_save_dir))" || echo "  scalar save: no"
    [ -f "$(soc_save_dir)/${CASE}.scf" ] && echo "  soc save: yes ($(soc_save_dir))" || echo "  soc save: no"
    [ -f "${CASE}_pbe_band_dos.pdf" ] && echo "  scalar band+dos plot: yes" || echo "  scalar band+dos plot: no"
    [ -f "${CASE}_pbe_soc_band_dos.pdf" ] && echo "  soc band+dos plot: yes" || echo "  soc band+dos plot: no"
    [ -f "$(scalar_wann_dir)/$(basename "$(scalar_wann_dir)").wout" ] && echo "  scalar wannier: yes" || echo "  scalar wannier: no"
    [ -f "$(soc_wann_dir)/$(basename "$(soc_wann_dir)").wout" ] && echo "  soc wannier: yes" || echo "  soc wannier: no"
    [ -f "${CASE}_pbe_wannier_vs_wien2k.pdf" ] && echo "  scalar overlay: yes" || echo "  scalar overlay: no"
    [ -f "${CASE}_pbe_soc_wannier_vs_wien2k.pdf" ] && echo "  soc overlay: yes" || echo "  soc overlay: no"
}

run_init() {
    bash 01_init.sh
}

run_scalar_scf() {
    ENABLE_SOC=0 PHASE=pbe SAVE_DIR_OVERRIDE="$(scalar_save_dir)" bash 03_scf_pbe.sh
}

run_scalar_dos_band() {
    ENABLE_SOC=0 PHASE=pbe SAVE_DIR_OVERRIDE="$(scalar_save_dir)" bash 04_dos_band.sh
}

run_scalar_wannier() {
    ENABLE_SOC=0 PHASE=pbe SAVE_DIR_OVERRIDE="$(scalar_save_dir)" WANN_SUBDIR="$(scalar_wann_dir)" bash 08_wannier.sh
}

run_scalar_compare() {
    ENABLE_SOC=0 PHASE=pbe SAVE_DIR_OVERRIDE="$(scalar_save_dir)" WANN_SUBDIR="$(scalar_wann_dir)" python3 09_plot_wannier_compare.py "$CASE"
}

run_soc_scf() {
    ENABLE_SOC=1 PHASE=pbe_soc SAVE_DIR_OVERRIDE="$(soc_save_dir)" SOURCE_SAVE_DIR="$(scalar_save_dir)" bash 03_scf_pbe.sh
}

run_soc_dos_band() {
    ENABLE_SOC=1 PHASE=pbe_soc SAVE_DIR_OVERRIDE="$(soc_save_dir)" bash 04_dos_band.sh
}

run_soc_wannier() {
    ENABLE_SOC=1 PHASE=pbe_soc SAVE_DIR_OVERRIDE="$(soc_save_dir)" WANN_SUBDIR="$(soc_wann_dir)" bash 08_wannier.sh
}

run_soc_compare() {
    ENABLE_SOC=1 PHASE=pbe_soc SAVE_DIR_OVERRIDE="$(soc_save_dir)" WANN_SUBDIR="$(soc_wann_dir)" python3 09_plot_wannier_compare.py "$CASE"
}

run_scalar_full() {
    run_init
    run_scalar_scf
    run_scalar_dos_band
    run_scalar_wannier
    run_scalar_compare
}

run_soc_full() {
    run_soc_scf
    run_soc_dos_band
    run_soc_wannier
    run_soc_compare
}

usage() {
    cat <<EOF
Usage:
  bash stepwise_runner.sh                 # interactive menu
  bash stepwise_runner.sh <command>

Commands:
  status
  init
  scalar-scf
  scalar-dos-band
  scalar-wannier
  scalar-compare
  soc-scf
  soc-dos-band
  soc-wannier
  soc-compare
  scalar-full
  soc-full
EOF
}

dispatch() {
    case "${1:-}" in
        status) show_status ;;
        init) run_init ;;
        scalar-scf) run_scalar_scf ;;
        scalar-dos-band) run_scalar_dos_band ;;
        scalar-wannier) run_scalar_wannier ;;
        scalar-compare) run_scalar_compare ;;
        soc-scf) run_soc_scf ;;
        soc-dos-band) run_soc_dos_band ;;
        soc-wannier) run_soc_wannier ;;
        soc-compare) run_soc_compare ;;
        scalar-full) run_scalar_full ;;
        soc-full) run_soc_full ;;
        -h|--help|help) usage ;;
        *) echo "Unknown command: $1" >&2; usage; exit 2 ;;
    esac
}

if [ $# -ge 1 ]; then
    dispatch "$1"
    exit 0
fi

while true; do
    show_status
    echo ""
    echo "Stepwise WIEN2k DOS/Band/Wannier menu"
    echo "  1) init"
    echo "  2) scalar SCF"
    echo "  3) scalar DOS + band"
    echo "  4) scalar Wannier"
    echo "  5) scalar overlay plot"
    echo "  6) SOC SCF"
    echo "  7) SOC DOS + band"
    echo "  8) SOC Wannier"
    echo "  9) SOC overlay plot"
    echo " 10) full scalar sequence"
    echo " 11) full SOC sequence"
    echo "  c) show config hint"
    echo "  q) quit"
    read -r -p "Choice: " ans
    case "${ans:-}" in
        1) run_init ;;
        2) run_scalar_scf ;;
        3) run_scalar_dos_band ;;
        4) run_scalar_wannier ;;
        5) run_scalar_compare ;;
        6) run_soc_scf ;;
        7) run_soc_dos_band ;;
        8) run_soc_wannier ;;
        9) run_soc_compare ;;
        10) run_scalar_full ;;
        11) run_soc_full ;;
        c)
            echo "Edit config.sh before the Wannier step. The key required field is WANN_PROJ."
            ;;
        q|Q) exit 0 ;;
        *) echo "Invalid choice." ;;
    esac
done
