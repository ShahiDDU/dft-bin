#!/usr/bin/env bash
set -euo pipefail

VASPKIT_EXE="${VASPKIT:-/home/shahi/software/gnu/vaspkit.1.5.1.linux.x64/vaspkit.1.5.1/bin/vaspkit}"

usage() {
  cat <<'EOF'
Usage:
  DFT vaspkit [workdir] [purpose]
  run_vaspkit.sh [workdir] [purpose]

Launches VASPKIT interactively in the selected folder.

Common use:
  DFT vaspkit . poscar
  DFT vaspkit /path/to/calculation kmesh
  DFT vaspkit /path/to/calculation kpath
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

workdir="${1:-.}"
purpose="${2:-auto}"
if [[ ! -d "$workdir" ]]; then
  echo "ERROR: workdir not found: $workdir" >&2
  exit 2
fi
if [[ ! -x "$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: $VASPKIT_EXE" >&2
  echo "Set VASPKIT=/path/to/vaspkit if needed." >&2
  exit 2
fi

cd "$workdir"
echo "Launching VASPKIT in: $PWD"
case "$purpose" in
  poscar)
    echo "Purpose: POSCAR primitive/standard-cell/reformat/symmetry preparation."
    ;;
  potcar)
    echo "Purpose: POTCAR generation for the current POSCAR species order."
    ;;
  kmesh)
    echo "Purpose: regular KPOINTS mesh generation."
    ;;
  kpath)
    echo "Purpose: band KPATH/KPOINTS generation."
    ;;
  analysis)
    echo "Purpose: DOS/PDOS/band/charge post-processing."
    ;;
  auto) ;;
  *)
    echo "Purpose: $purpose"
    ;;
esac
echo
echo "Typical VASPKIT tasks:"
echo "- POSCAR operations: standard cell, primitive cell, reformat POSCAR, symmetry."
echo "- POTCAR generation: use VASPKIT's POTCAR menu for the current POSCAR."
echo "- KPOINTS mesh: use the KPOINTS generation menu."
echo "- Band path: use the band-structure/KPATH generation menu."
echo "- DOS/PDOS/band post-processing: use VASPKIT analysis menus after VASP finishes."
echo
exec "$VASPKIT_EXE"
