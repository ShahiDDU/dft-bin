#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF' >&2
Usage:
  setup_bulk_pressure_mbj_soc.sh <source-poscar> <target-root> [system-name]
  setup_bulk_pressure_mbj_soc.sh                     # interactive mode

Environment overrides:
  PRESSURES_GPA="0 2 4 6"                     Pressure series in GPa
  PIPELINES="pbe pbe_soc pbe_mbj pbe_mbj_soc" Electronic workflows to generate
  CONVERGENCE_MODE="0"                        1 = also generate convergence-test folders
  CONV_PIPELINE="pbe_mbj_soc"                 Pipeline used for convergence templates
  CONV_ENCUTS="420 520 620"                   ENCUT test values
  CONV_DOS_MESHES="11x11x7 15x15x9 19x19x11" DOS mesh test values
  CONV_NBANDS="128 160 192"                   NBANDS test values
  WANNIER_MODE="0"                            1 = add Wannier90 folders and runners
  WANNIER_PIPELINES="pbe_mbj_soc"             Pipelines for Wannier90 folders
  WANNIER_NUM_WANN="40"                       Number of Wannier functions
  WANNIER_PROJECTIONS="Zr:d;Te:p"             Projections separated by semicolon
  WANNIER_DIS_WIN="-8 8"                      Outer disentanglement window in eV
  WANNIER_DIS_FROZ="-2 2"                     Frozen window in eV
  RELAX_MESH="9 9 5"                          Relax k-mesh
  SCF_MESH="11 11 7"                          SCF k-mesh
  DOS_MESH="15 15 9"                          DOS k-mesh
  BAND_MESH="11 11 7"                         Regular mesh kept for band step
  WANNIER_MESH="8 8 4"                         Wannier interface k-mesh
  NBANDS="160"                                NBANDS for band step
  ENCUT="520"                                 ENCUT in eV
  NEDOS="3000"                                DOS energy grid
  EMIN_DOS="-8"                               DOS lower bound in eV
  EMAX_DOS="8"                                DOS upper bound in eV
  IVDW="12"                                   vdW correction
  WORKFLOW_DIR_NAME="bulk_pressure_workflow"
  VASP_STD="/path/to/vasp_std"
  VASP_NCL="/path/to/vasp_ncl"
  VASPKIT="/path/to/vaspkit"
  VASPKIT_POSCAR_PREP="0"                    1 = pause runners for VASPKIT POSCAR/structure preparation
  VASPKIT_KMESH_PREP="0"                     1 = pause runners for VASPKIT KPOINTS mesh generation
  KPATH_SOURCE="/path/to/KPATH.in"           Optional existing VASPKIT line-mode path copied to KPOINTS_OPT
  POTCAR_SOURCE="/path/to/POTCAR"            Optional existing POTCAR copied into generated folders
  COPY_POTCAR="auto"                         auto/1 copies POTCAR_SOURCE when present; 0 disables
  WANNIER90_EXE="/path/to/wannier90.x"
  POSTW90_EXE="/path/to/postw90.x"

Pipeline names:
  pbe
  pbe_soc
  pbe_mbj
  pbe_mbj_soc

Example:
  PIPELINES="pbe pbe_soc pbe_mbj_soc" \
  PRESSURES_GPA="0 2 4 6" \
  VASP/setup_bulk_pressure_mbj_soc.sh POSCAR ./MyMaterial MyMaterial
EOF
  exit 2
}

ask_value() {
  local prompt="$1"
  local default="${2:-}"
  local answer
  if [[ -n "$default" ]]; then
    read -r -p "${prompt} [${default}]: " answer || true
  else
    read -r -p "${prompt}: " answer || true
  fi
  printf '%s\n' "${answer:-$default}"
}

ask_yes_no() {
  local prompt="$1"
  local default="${2:-y}"
  local suffix answer
  case "$default" in
    y|Y|yes|YES|1|true|TRUE) suffix="Y/n" ;;
    *) suffix="y/N" ;;
  esac
  while true; do
    read -r -p "${prompt} (${suffix}): " answer || true
    answer="${answer:-$default}"
    case "$answer" in
      y|Y|yes|YES|1|true|TRUE) printf '1\n'; return 0 ;;
      n|N|no|NO|0|false|FALSE) printf '0\n'; return 0 ;;
      *) echo "Please answer y or n." ;;
    esac
  done
}

suggest_vasp_wannier_projections() {
  local poscar="$1"
  local line token orb first projections sep
  line="$(sed -n '6p' "$poscar" 2>/dev/null || true)"
  first="${line%% *}"
  if [[ -z "$line" || "$first" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "Zr:d;Te:p"
    return 0
  fi
  projections=""
  sep=""
  for token in $line; do
    case "$token" in
      H|He) orb="s" ;;
      C|Si|Ge|Sn|Pb) orb="sp3" ;;
      Sc|Ti|V|Cr|Mn|Fe|Co|Ni|Cu|Zn|Y|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|Hf|Ta|W|Re|Os|Ir|Pt|Au|Hg) orb="d" ;;
      *) orb="p" ;;
    esac
    projections="${projections}${sep}${token}:${orb}"
    sep=";"
  done
  printf '%s\n' "${projections:-Zr:d;Te:p}"
}

poscar_total_atoms() {
  local poscar="$1"
  awk '
    NR == 6 {
      symbols = 0
      for (i = 1; i <= NF; i++) {
        if ($i !~ /^[0-9]+$/) symbols = 1
      }
      if (!symbols) {
        sum = 0
        for (i = 1; i <= NF; i++) sum += $i
        print sum
        exit
      }
    }
    NR == 7 {
      sum = 0
      for (i = 1; i <= NF; i++) sum += $i
      print sum
      exit
    }
  ' "$poscar"
}

if [[ $# -eq 0 ]]; then
  echo "Interactive VASP bulk pressure DOS/band/Wannier workflow generator"
  echo "Press Enter to accept defaults."
  echo

  default_poscar="${VASP_SOURCE_POSCAR:-$PWD/POSCAR}"
  SOURCE_POSCAR_IN="$(ask_value "Source POSCAR" "$default_poscar")"
  TARGET_ROOT_IN="$(ask_value "Target root folder" "$(dirname "$SOURCE_POSCAR_IN")")"
  SYSTEM_NAME_IN="$(ask_value "System/material name" "$(basename "$TARGET_ROOT_IN")")"

  WORKFLOW_DIR_NAME="${WORKFLOW_DIR_NAME:-$(ask_value "Workflow folder name" "bulk_pressure_workflow")}"
  PRESSURES_GPA="${PRESSURES_GPA:-$(ask_value "Pressures in GPa" "0 2 4 6")}"
  PIPELINES="${PIPELINES:-$(ask_value "Pipelines" "pbe pbe_soc pbe_mbj pbe_mbj_soc")}"

  if [[ -z "${CONVERGENCE_MODE:-}" ]]; then
    CONVERGENCE_MODE="$(ask_yes_no "Generate convergence-test folders?" "y")"
  fi
  if [[ "$CONVERGENCE_MODE" == "1" ]]; then
    CONV_PIPELINE="${CONV_PIPELINE:-$(ask_value "Convergence pipeline" "pbe_mbj_soc")}"
    CONV_ENCUTS="${CONV_ENCUTS:-$(ask_value "ENCUT test values" "420 520 620")}"
    CONV_DOS_MESHES="${CONV_DOS_MESHES:-$(ask_value "DOS mesh test values" "11x11x7 15x15x9 19x19x11")}"
    CONV_NBANDS="${CONV_NBANDS:-$(ask_value "NBANDS test values" "128 160 192")}"
  fi

  if [[ -z "${WANNIER_MODE:-}" ]]; then
    WANNIER_MODE="$(ask_yes_no "Generate Wannier90 folders and runners?" "y")"
  fi
  if [[ "$WANNIER_MODE" == "1" ]]; then
    DEFAULT_WANNIER_PROJECTIONS="$(suggest_vasp_wannier_projections "$SOURCE_POSCAR_IN")"
    WANNIER_PIPELINES="${WANNIER_PIPELINES:-$(ask_value "Wannier pipelines" "pbe_mbj_soc")}"
    WANNIER_NUM_WANN="${WANNIER_NUM_WANN:-$(ask_value "Wannier num_wann" "40")}"
    WANNIER_PROJECTIONS="${WANNIER_PROJECTIONS:-$(ask_value "Wannier projections separated by semicolon" "$DEFAULT_WANNIER_PROJECTIONS")}"
    WANNIER_DIS_WIN="${WANNIER_DIS_WIN:-$(ask_value "Wannier dis_win_min dis_win_max (eV)" "-8 8")}"
    WANNIER_DIS_FROZ="${WANNIER_DIS_FROZ:-$(ask_value "Wannier dis_froz_min dis_froz_max (eV)" "-2 2")}"
    WANNIER_BANDS_POINTS="${WANNIER_BANDS_POINTS:-$(ask_value "Wannier band points per segment" "120")}"
    WANNIER_DOS_KMESH="${WANNIER_DOS_KMESH:-$(ask_value "postw90 DOS interpolation kmesh" "60 60 40")}"
    WANNIER_MESH="${WANNIER_MESH:-$(ask_value "Wannier interface k-mesh" "8 8 4")}"
  fi

  ENCUT="${ENCUT:-$(ask_value "ENCUT (eV)" "520")}"
  NBANDS="${NBANDS:-$(ask_value "NBANDS" "160")}"
  NEDOS="${NEDOS:-$(ask_value "NEDOS" "3000")}"
  EMIN_DOS="${EMIN_DOS:-$(ask_value "DOS EMIN (eV)" "-8")}"
  EMAX_DOS="${EMAX_DOS:-$(ask_value "DOS EMAX (eV)" "8")}"
  IVDW="${IVDW:-$(ask_value "IVDW vdW correction" "12")}"

  RELAX_MESH="${RELAX_MESH:-$(ask_value "RELAX k-mesh (or auto)" "auto")}"
  SCF_MESH="${SCF_MESH:-$(ask_value "SCF k-mesh (or auto)" "auto")}"
  DOS_MESH="${DOS_MESH:-$(ask_value "DOS k-mesh (or auto)" "auto")}"
  BAND_MESH="${BAND_MESH:-$(ask_value "BAND regular k-mesh (or auto)" "auto")}"
  NCORE_TAG="${NCORE_TAG:-$(ask_value "NCORE tag (blank = auto/unset)" "")}"
  KPAR_TAG="${KPAR_TAG:-$(ask_value "KPAR tag (blank = auto/unset)" "")}"

  VASP_STD="${VASP_STD:-$(ask_value "vasp_std executable" "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_std")}"
  VASP_NCL="${VASP_NCL:-$(ask_value "vasp_ncl executable" "/home/shahi/software/gnu/VASP/vasp.6.4.2/bin/vasp_ncl")}"
  VASPKIT="${VASPKIT:-$(ask_value "vaspkit executable" "/home/shahi/software/gnu/vaspkit.1.5.1.linux.x64/vaspkit.1.5.1/bin/vaspkit")}"
  if [[ -z "${VASPKIT_POSCAR_PREP:-}" ]]; then
    VASPKIT_POSCAR_PREP="$(ask_yes_no "Pause runners for VASPKIT POSCAR/primitive/standard-cell preparation?" "n")"
  fi
  if [[ -z "${VASPKIT_KMESH_PREP:-}" ]]; then
    VASPKIT_KMESH_PREP="$(ask_yes_no "Pause runners for VASPKIT KPOINTS mesh generation?" "n")"
  fi
  WANNIER90_EXE="${WANNIER90_EXE:-$(ask_value "wannier90.x executable" "/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x")}"
  POSTW90_EXE="${POSTW90_EXE:-$(ask_value "postw90.x executable" "/home/shahi/software/gnu/wannier90-3.1.0/postw90.x")}"

  set -- "$SOURCE_POSCAR_IN" "$TARGET_ROOT_IN" "$SYSTEM_NAME_IN"
fi

if [[ $# -lt 2 ]]; then
  usage
fi

SOURCE_POSCAR="$(realpath "$1")"
TARGET_ROOT="$(realpath "$2")"
SOURCE_DIR="$(dirname "$SOURCE_POSCAR")"
SYSTEM_NAME="${3:-$(basename "$TARGET_ROOT")}"
SYSTEM_NAME="${SYSTEM_NAME//_/ }"
WORKFLOW_DIR_NAME="${WORKFLOW_DIR_NAME:-bulk_pressure_workflow}"
WORKFLOW_ROOT="$TARGET_ROOT/$WORKFLOW_DIR_NAME"
VASP_ROOT_DEFAULT="/home/shahi/software/gnu/VASP/vasp.6.4.2"
VASP_STD_EXE="${VASP_STD:-${VASP_ROOT_DEFAULT}/bin/vasp_std}"
VASP_NCL_EXE="${VASP_NCL:-${VASP_ROOT_DEFAULT}/bin/vasp_ncl}"
VASP_GAM_EXE="${VASP_GAM:-${VASP_ROOT_DEFAULT}/bin/vasp_gam}"
VASPKIT_EXE="${VASPKIT:-/home/shahi/software/gnu/vaspkit.1.5.1.linux.x64/vaspkit.1.5.1/bin/vaspkit}"
VASPKIT_POSCAR_PREP="${VASPKIT_POSCAR_PREP:-0}"
VASPKIT_KMESH_PREP="${VASPKIT_KMESH_PREP:-0}"
if [[ -z "${WANNIER90_EXE:-}" ]]; then
  if command -v wannier90.x >/dev/null 2>&1; then
    WANNIER90_EXE="$(command -v wannier90.x)"
  elif [[ -x /home/shahi/software/gnu/wannier90-3.1.0/wannier90.x ]]; then
    WANNIER90_EXE="/home/shahi/software/gnu/wannier90-3.1.0/wannier90.x"
  else
    WANNIER90_EXE=""
  fi
fi
if [[ -z "${POSTW90_EXE:-}" ]]; then
  if command -v postw90.x >/dev/null 2>&1; then
    POSTW90_EXE="$(command -v postw90.x)"
  elif [[ -x /home/shahi/software/gnu/wannier90-3.1.0/postw90.x ]]; then
    POSTW90_EXE="/home/shahi/software/gnu/wannier90-3.1.0/postw90.x"
  else
    POSTW90_EXE=""
  fi
fi

PRESSURES_GPA="${PRESSURES_GPA:-0 2 4 6}"
PIPELINES="${PIPELINES:-pbe pbe_soc pbe_mbj pbe_mbj_soc}"
RELAX_MESH="${RELAX_MESH:-auto}"
SCF_MESH="${SCF_MESH:-auto}"
DOS_MESH="${DOS_MESH:-auto}"
BAND_MESH="${BAND_MESH:-auto}"

ENCUT="${ENCUT:-520}"
NBANDS="${NBANDS:-160}"
NEDOS="${NEDOS:-3000}"
EMIN_DOS="${EMIN_DOS:--8}"
EMAX_DOS="${EMAX_DOS:-8}"
IVDW="${IVDW:-12}"
CONVERGENCE_MODE="${CONVERGENCE_MODE:-0}"
CONV_PIPELINE="${CONV_PIPELINE:-pbe_mbj_soc}"
CONV_ENCUTS="${CONV_ENCUTS:-420 520 620}"
CONV_DOS_MESHES="${CONV_DOS_MESHES:-11x11x7 15x15x9 19x19x11}"
CONV_NBANDS="${CONV_NBANDS:-128 160 192}"
WANNIER_MODE="${WANNIER_MODE:-0}"
WANNIER_PIPELINES="${WANNIER_PIPELINES:-pbe_mbj_soc}"
WANNIER_NUM_WANN="${WANNIER_NUM_WANN:-40}"
WANNIER_PROJECTIONS="${WANNIER_PROJECTIONS:-Zr:d;Te:p}"
WANNIER_DIS_WIN="${WANNIER_DIS_WIN:--8 8}"
WANNIER_DIS_FROZ="${WANNIER_DIS_FROZ:--2 2}"
WANNIER_BANDS_POINTS="${WANNIER_BANDS_POINTS:-120}"
WANNIER_DOS_KMESH="${WANNIER_DOS_KMESH:-60 60 40}"
WANNIER_MESH="${WANNIER_MESH:-auto}"
KPATH_SOURCE="${KPATH_SOURCE:-}"
if [[ -z "$KPATH_SOURCE" && -f "$SOURCE_DIR/KPATH.in" ]]; then
  KPATH_SOURCE="$SOURCE_DIR/KPATH.in"
fi
POTCAR_SOURCE="${POTCAR_SOURCE:-}"
if [[ -z "$POTCAR_SOURCE" && -f "$SOURCE_DIR/POTCAR" ]]; then
  POTCAR_SOURCE="$SOURCE_DIR/POTCAR"
fi
COPY_POTCAR="${COPY_POTCAR:-auto}"

if [[ ! -f "$SOURCE_POSCAR" ]]; then
  echo "ERROR: source POSCAR not found: $SOURCE_POSCAR" >&2
  exit 2
fi

VASP_NIONS="$(poscar_total_atoms "$SOURCE_POSCAR")"
if [[ -z "$VASP_NIONS" || ! "$VASP_NIONS" =~ ^[0-9]+$ || "$VASP_NIONS" -le 0 ]]; then
  echo "ERROR: could not determine atom count from POSCAR for SOC MAGMOM: $SOURCE_POSCAR" >&2
  exit 2
fi
SOC_MAGMOM="${SOC_MAGMOM:-${VASP_SOC_MAGMOM:-$((3 * VASP_NIONS))*0}}"

if [[ -z "$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not found. Set \$VASPKIT or add vaspkit to PATH." >&2
  exit 2
fi
if [[ ! -x "$VASP_STD_EXE" ]]; then
  echo "ERROR: vasp_std not executable: $VASP_STD_EXE" >&2
  exit 2
fi
if [[ ! -x "$VASP_NCL_EXE" ]]; then
  echo "ERROR: vasp_ncl not executable: $VASP_NCL_EXE" >&2
  exit 2
fi
if [[ "$WANNIER_MODE" == "1" && -z "$WANNIER90_EXE" ]]; then
  echo "ERROR: WANNIER_MODE=1 but wannier90.x was not found. Set WANNIER90_EXE." >&2
  exit 2
fi

if ! [[ "$ENCUT" =~ ^[0-9]+$ && "$NBANDS" =~ ^[0-9]+$ && "$NEDOS" =~ ^[0-9]+$ ]]; then
  echo "ERROR: ENCUT, NBANDS, and NEDOS must be integers." >&2
  exit 2
fi

detect_cores() {
  local n
  n="$(nproc 2>/dev/null || echo 1)"
  [[ -z "$n" ]] && n=1
  printf '%s\n' "$n"
}

detect_mem_gb() {
  local m
  m="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo 8)"
  [[ -z "$m" ]] && m=8
  printf '%s\n' "$m"
}

recommend_meshes() {
  local cores="$1"
  local mem_gb="$2"
  if (( cores <= 2 )); then
    if (( mem_gb < 16 )); then
      printf '%s\n' "7 7 5|9 9 5|11 11 7|9 9 5"
    else
      printf '%s\n' "9 9 5|11 11 7|15 15 9|11 11 7"
    fi
  elif (( cores <= 8 )); then
    if (( mem_gb < 32 )); then
      printf '%s\n' "9 9 5|11 11 7|17 17 9|11 11 7"
    else
      printf '%s\n' "11 11 7|13 13 9|19 19 11|13 13 9"
    fi
  else
    if (( mem_gb < 64 )); then
      printf '%s\n' "11 11 7|13 13 9|21 21 11|13 13 9"
    else
      printf '%s\n' "13 13 9|15 15 11|25 25 15|15 15 11"
    fi
  fi
}

recommend_parallel_tags() {
  local cores="$1"
  if (( cores <= 1 )); then
    printf '%s\n' "|"
  elif (( cores <= 4 )); then
    printf '%s\n' "2|1"
  elif (( cores <= 16 )); then
    printf '%s\n' "4|2"
  else
    printf '%s\n' "4|4"
  fi
}

parse_mesh() {
  local value="$1"
  read -r a b c <<< "$value"
  if [[ -z "${a:-}" || -z "${b:-}" || -z "${c:-}" ]]; then
    echo "ERROR: invalid mesh '$value'" >&2
    exit 2
  fi
  printf '%s %s %s\n' "$a" "$b" "$c"
}

validate_pipeline() {
  case "$1" in
    pbe|pbe_soc|pbe_mbj|pbe_mbj_soc) ;;
    *)
      echo "ERROR: unknown pipeline '$1'" >&2
      exit 2
      ;;
  esac
}

pipeline_label() {
  case "$1" in
    pbe) printf 'PBE' ;;
    pbe_soc) printf 'PBE+SOC' ;;
    pbe_mbj) printf 'PBE+mBJ' ;;
    pbe_mbj_soc) printf 'PBE+mBJ+SOC' ;;
  esac
}

pipeline_suffix() {
  case "$1" in
    pbe) printf 'pbe' ;;
    pbe_soc) printf 'pbe_soc' ;;
    pbe_mbj) printf 'pbe_mbj' ;;
    pbe_mbj_soc) printf 'pbe_mbj_soc' ;;
  esac
}

pipeline_binary() {
  case "$1" in
    pbe|pbe_mbj) printf '%s\n' "$VASP_STD_EXE" ;;
    pbe_soc|pbe_mbj_soc) printf '%s\n' "$VASP_NCL_EXE" ;;
  esac
}

pipeline_needs_soc() {
  case "$1" in
    pbe_soc|pbe_mbj_soc) printf '1' ;;
    *) printf '0' ;;
  esac
}

pipeline_needs_mbj() {
  case "$1" in
    pbe_mbj|pbe_mbj_soc) printf '1' ;;
    *) printf '0' ;;
  esac
}

pipeline_parent_for_seed() {
  case "$1" in
    pbe) printf '' ;;
    pbe_soc) printf 'pbe' ;;
    pbe_mbj) printf 'pbe' ;;
    pbe_mbj_soc) printf 'pbe_mbj' ;;
  esac
}

CORES_DETECTED="$(detect_cores)"
MEM_GB_DETECTED="$(detect_mem_gb)"
IFS='|' read -r AUTO_RELAX_MESH AUTO_SCF_MESH AUTO_DOS_MESH AUTO_BAND_MESH <<< "$(recommend_meshes "$CORES_DETECTED" "$MEM_GB_DETECTED")"
IFS='|' read -r AUTO_NCORE AUTO_KPAR <<< "$(recommend_parallel_tags "$CORES_DETECTED")"

[[ "$RELAX_MESH" == "auto" ]] && RELAX_MESH="$AUTO_RELAX_MESH"
[[ "$SCF_MESH" == "auto" ]] && SCF_MESH="$AUTO_SCF_MESH"
[[ "$DOS_MESH" == "auto" ]] && DOS_MESH="$AUTO_DOS_MESH"
[[ "$BAND_MESH" == "auto" ]] && BAND_MESH="$AUTO_BAND_MESH"
[[ "$WANNIER_MESH" == "auto" ]] && WANNIER_MESH="$SCF_MESH"

NCORE_TAG="${NCORE_TAG:-$AUTO_NCORE}"
KPAR_TAG="${KPAR_TAG:-$AUTO_KPAR}"

read -r RELAX_KX RELAX_KY RELAX_KZ <<< "$(parse_mesh "$RELAX_MESH")"
read -r SCF_KX SCF_KY SCF_KZ <<< "$(parse_mesh "$SCF_MESH")"
read -r DOS_KX DOS_KY DOS_KZ <<< "$(parse_mesh "$DOS_MESH")"
read -r BAND_KX BAND_KY BAND_KZ <<< "$(parse_mesh "$BAND_MESH")"
read -r WANNIER_KX WANNIER_KY WANNIER_KZ <<< "$(parse_mesh "$WANNIER_MESH")"

for pipeline in $PIPELINES; do
  validate_pipeline "$pipeline"
done
if [[ "$WANNIER_MODE" == "1" ]]; then
  for pipeline in $WANNIER_PIPELINES; do
    validate_pipeline "$pipeline"
  done
fi

mkdir -p "$WORKFLOW_ROOT"

write_mesh_kpoints() {
  local path="$1"
  local title="$2"
  local kx="$3"
  local ky="$4"
  local kz="$5"
  cat > "$path" <<EOF
$title
0
Gamma
${kx} ${ky} ${kz}
0 0 0
EOF
}

copy_potcar_if_available() {
  local target_dir="$1"
  case "$COPY_POTCAR" in
    0|n|N|no|NO|false|FALSE) return 0 ;;
  esac
  if [[ -n "$POTCAR_SOURCE" && -f "$POTCAR_SOURCE" ]]; then
    cp "$POTCAR_SOURCE" "$target_dir/POTCAR"
  fi
}

write_band_kpoints_opt() {
  local path="$1"
  if [[ -n "$KPATH_SOURCE" && -f "$KPATH_SOURCE" ]]; then
    cp "$KPATH_SOURCE" "$path"
    return 0
  fi
  cat > "$path" <<'EOF'
Line-mode k-path placeholder for band run
40
Line-mode
Reciprocal
0.000000 0.000000 0.000000 ! Replace automatically with VASPKIT output
0.500000 0.000000 0.000000

0.500000 0.000000 0.000000
0.500000 0.500000 0.000000
EOF
}

write_wannier_kpoint_path() {
  if [[ -n "$KPATH_SOURCE" && -f "$KPATH_SOURCE" ]]; then
    awk '
      function isnum(x) { return x ~ /^[-+]?[0-9]*\.?[0-9]+([eEdD][-+]?[0-9]+)?$/ }
      function label(x) { return x == "GAMMA" ? "G" : x }
      NF >= 4 && isnum($1) && isnum($2) && isnum($3) {
        n += 1
        x[n] = $1; y[n] = $2; z[n] = $3; l[n] = label($4)
      }
      END {
        print "begin kpoint_path"
        for (i = 1; i < n; i += 2) {
          printf "%s %.6f %.6f %.6f %s %.6f %.6f %.6f\n", l[i], x[i], y[i], z[i], l[i+1], x[i+1], y[i+1], z[i+1]
        }
        print "end kpoint_path"
      }
    ' "$KPATH_SOURCE"
    return 0
  fi
  cat <<'EOF'
begin kpoint_path
G 0.000000 0.000000 0.000000 X 0.500000 0.000000 0.000000
X 0.500000 0.000000 0.000000 M 0.500000 0.500000 0.000000
M 0.500000 0.500000 0.000000 G 0.000000 0.000000 0.000000
end kpoint_path
EOF
}

write_wannier_structure_block() {
  local poscar="$1"
  [[ -f "$poscar" ]] || return 0
  awk '
    NR == 2 { scale = $1 + 0.0 }
    NR >= 3 && NR <= 5 {
      lat[NR - 2] = sprintf("  %.16f %.16f %.16f", $1 * scale, $2 * scale, $3 * scale)
    }
    NR == 6 {
      nsym = NF
      for (i = 1; i <= NF; i++) symbols[i] = $i
    }
    NR == 7 {
      total = 0
      for (i = 1; i <= NF; i++) {
        counts[i] = int($i)
        total += counts[i]
      }
    }
    NR == 8 {
      low = tolower($1)
      if (low ~ /^s/) {
        selective = 1
        next
      }
      mode = low
      start = 9
      next
    }
    selective && NR == 9 {
      mode = tolower($1)
      start = 10
      next
    }
    start > 0 && NR >= start && n < total {
      n++
      pos[n] = sprintf("  %.16f %.16f %.16f", $1, $2, $3)
    }
    END {
      print "begin unit_cell_cart"
      print "Ang"
      for (i = 1; i <= 3; i++) print lat[i]
      print "end unit_cell_cart"
      print ""
      if (mode ~ /^(d|k)/) {
        print "begin atoms_frac"
      } else {
        print "begin atoms_cart"
      }
      idx = 0
      for (i = 1; i <= nsym; i++) {
        for (j = 1; j <= counts[i]; j++) {
          idx++
          print symbols[i] pos[idx]
        }
      }
      if (mode ~ /^(d|k)/) {
        print "end atoms_frac"
      } else {
        print "end atoms_cart"
      }
      print ""
    }
  ' "$poscar"
}

write_wannier_uniform_kpoints_block() {
  awk -v kx="$WANNIER_KX" -v ky="$WANNIER_KY" -v kz="$WANNIER_KZ" '
    function gamma_value(i, n, v) {
      v = i / n
      if (v > 0.5) v -= 1.0
      return v
    }
    BEGIN {
      print "begin kpoints"
      for (iz = 0; iz < kz; iz++) {
        z = gamma_value(iz, kz)
        for (iy = 0; iy < ky; iy++) {
          y = gamma_value(iy, ky)
          for (ix = 0; ix < kx; ix++) {
            x = gamma_value(ix, kx)
            printf "  %.16f %.16f %.16f\n", x, y, z
          }
        }
      }
      print "end kpoints"
      print ""
    }
  '
}

write_relax_incar() {
  local path="$1"
  local label="$2"
  local pstress="$3"
  cat > "$path" <<EOF
SYSTEM = ${SYSTEM_NAME} bulk relax ${label}
ENCUT = ${ENCUT}
PREC = Accurate
EDIFF = 1E-6
EDIFFG = -0.01
IBRION = 2
NSW = 120
ISIF = 3
POTIM = 0.5
ISMEAR = 0
SIGMA = 0.05
ISPIN = 1
NELM = 120
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
IVDW = ${IVDW}
PSTRESS = ${pstress}
LWAVE = .TRUE.
LCHARG = .TRUE.
EOF
  if [[ -n "$NCORE_TAG" ]]; then
    cat >> "$path" <<EOF
NCORE = ${NCORE_TAG}
EOF
  fi
  if [[ -n "$KPAR_TAG" ]]; then
    cat >> "$path" <<EOF
KPAR = ${KPAR_TAG}
EOF
  fi
}

write_electronic_incar() {
  local path="$1"
  local mode="$2"
  local phase="$3"
  local label="$4"
  local with_soc with_mbj title istart icharg lwave lcharg nelm

  with_soc="$(pipeline_needs_soc "$mode")"
  with_mbj="$(pipeline_needs_mbj "$mode")"

  case "$phase" in
    scf)
      title="SCF"
      istart=0
      icharg=2
      lwave=".TRUE."
      lcharg=".TRUE."
      nelm=150
      ;;
    dos)
      title="DOS"
      istart=1
      icharg=11
      lwave=".FALSE."
      lcharg=".FALSE."
      nelm=120
      ;;
    band)
      title="BAND"
      istart=1
      icharg=11
      lwave=".FALSE."
      lcharg=".FALSE."
      nelm=120
      ;;
    *)
      echo "ERROR: unknown phase '$phase'" >&2
      exit 2
      ;;
  esac

  cat > "$path" <<EOF
SYSTEM = ${SYSTEM_NAME} bulk ${title} $(pipeline_label "$mode") ${label}
ENCUT = ${ENCUT}
PREC = Accurate
EDIFF = 1E-7
IBRION = -1
NSW = 0
ISMEAR = 0
SIGMA = 0.05
NELM = ${nelm}
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
EOF

  if [[ "$with_mbj" == "1" ]]; then
    cat >> "$path" <<'EOF'
LMAXTAU = 6
METAGGA = MBJ
EOF
  fi

  if [[ "$with_soc" == "1" ]]; then
    cat >> "$path" <<EOF
LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS = 0 0 1
MAGMOM = ${SOC_MAGMOM}
ISYM = -1
GGA_COMPAT = .FALSE.
EOF
  fi

  cat >> "$path" <<EOF
LORBIT = 11
ISTART = ${istart}
ICHARG = ${icharg}
LWAVE = ${lwave}
LCHARG = ${lcharg}
EOF
  if [[ -n "$NCORE_TAG" ]]; then
    cat >> "$path" <<EOF
NCORE = ${NCORE_TAG}
EOF
  fi
  if [[ -n "$KPAR_TAG" ]]; then
    cat >> "$path" <<EOF
KPAR = ${KPAR_TAG}
EOF
  fi

  if [[ "$phase" == "dos" ]]; then
    cat >> "$path" <<EOF
NEDOS = ${NEDOS}
EMIN = ${EMIN_DOS}
EMAX = ${EMAX_DOS}
EOF
  fi

  if [[ "$phase" == "band" ]]; then
    cat >> "$path" <<EOF
NBANDS = ${NBANDS}
EOF
  fi
}

write_run_script() {
  local path="$1"
  local binary="$2"
  cat > "$path" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
NP="\${NPROCS:-\${DFT_NPROCS:-4}}"
export OMP_NUM_THREADS="\${OMP_NUM_THREADS:-\${DFT_OMP_NUM_THREADS:-1}}"
export OPENBLAS_NUM_THREADS="\${OPENBLAS_NUM_THREADS:-1}"
export GOTO_NUM_THREADS="\${GOTO_NUM_THREADS:-1}"
export MKL_NUM_THREADS="\${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="\${BLIS_NUM_THREADS:-1}"
export PATH="/home/shahi/software/gnu/openmpi-5.0.6/bin:\${PATH}"
export LD_LIBRARY_PATH="/home/shahi/software/gnu/elpa-release_2024_05_001/lib:/home/shahi/software/gnu/openmpi-5.0.6/lib:\${LD_LIBRARY_PATH:-}"
RANKFILE="\${VASP_RANKFILE:-\${DFT_RANKFILE:-}}"
_MPIRUN="\${DFT_MPIRUN:-mpirun}"
if [[ -n "\$RANKFILE" && -f "\$RANKFILE" ]]; then
  \${_MPIRUN} -np "\$NP" --map-by "rankfile:file=\$RANKFILE" ${binary} > vasp.out 2>&1
else
  \${_MPIRUN} -np "\$NP" --bind-to core --map-by core ${binary} > vasp.out 2>&1
fi
EOF
  chmod +x "$path"
}

normalize_mesh_token() {
  local token="$1"
  printf '%s\n' "${token//x/ }"
}

write_wannier_win() {
  local path="$1"
  local with_soc="$2"
  local poscar="${3:-}"
  local dis_min dis_max froz_min froz_max proj
  read -r dis_min dis_max <<< "$WANNIER_DIS_WIN"
  read -r froz_min froz_max <<< "$WANNIER_DIS_FROZ"
cat > "$path" <<EOF
num_wann = ${WANNIER_NUM_WANN}
num_bands = ${NBANDS}
mp_grid = ${WANNIER_KX} ${WANNIER_KY} ${WANNIER_KZ}
$(write_wannier_structure_block "$poscar")
$(write_wannier_uniform_kpoints_block)
num_iter = 300
dis_num_iter = 300
dis_win_min = ${dis_min}
dis_win_max = ${dis_max}
dis_froz_min = ${froz_min}
dis_froz_max = ${froz_max}
guiding_centres = true
bands_plot = true
bands_num_points = ${WANNIER_BANDS_POINTS}
bands_plot_format = gnuplot
dos = true
dos_energy_min = ${EMIN_DOS}
dos_energy_max = ${EMAX_DOS}
dos_energy_step = 0.01
dos_kmesh = ${WANNIER_DOS_KMESH}
dos_adpt_smr = true
$(write_wannier_kpoint_path)
begin projections
EOF
  IFS=';' read -r -a proj_items <<< "$WANNIER_PROJECTIONS"
  for proj in "${proj_items[@]}"; do
    [[ -n "$proj" ]] && printf '%s\n' "$proj" >> "$path"
  done
  cat >> "$path" <<EOF
end projections
EOF
  if [[ "$with_soc" == "1" ]]; then
    cat >> "$path" <<'EOF'
spinors = true
EOF
  fi
}

write_wannier_incar() {
  local path="$1"
  local mode="$2"
  local label="$3"
  local with_soc with_mbj
  with_soc="$(pipeline_needs_soc "$mode")"
  with_mbj="$(pipeline_needs_mbj "$mode")"

  cat > "$path" <<EOF
SYSTEM = ${SYSTEM_NAME} bulk Wannier90 $(pipeline_label "$mode") ${label}
ENCUT = ${ENCUT}
PREC = Accurate
EDIFF = 1E-7
IBRION = -1
NSW = 0
ISMEAR = 0
SIGMA = 0.05
NELM = 120
NELMIN = 6
ALGO = Normal
LREAL = .FALSE.
ADDGRID = .TRUE.
LASPH = .TRUE.
LMAXMIX = 4
LORBIT = 11
NBANDS = ${NBANDS}
NUM_WANN = ${WANNIER_NUM_WANN}
LWANNIER90 = .TRUE.
LWANNIER90_RUN = .FALSE.
LWRITE_MMN_AMN = .TRUE.
LWRITE_UNK = .FALSE.
ISTART = 0
ICHARG = 11
LWAVE = .FALSE.
LCHARG = .FALSE.
EOF

  if [[ "$with_mbj" == "1" ]]; then
    cat >> "$path" <<'EOF'
LMAXTAU = 6
METAGGA = MBJ
EOF
  fi

  if [[ "$with_soc" == "1" ]]; then
    cat >> "$path" <<EOF
LSORBIT = .TRUE.
LNONCOLLINEAR = .TRUE.
SAXIS = 0 0 1
MAGMOM = ${SOC_MAGMOM}
ISYM = -1
GGA_COMPAT = .FALSE.
EOF
  fi

  # VASP's Wannier90 interface uses PEAD internally and refuses NCORE != 1.
  # Keep electronic SCF/DOS/BAND parallel tags unchanged, but force Wannier
  # interface INCARs to NCORE=1 for robust LWANNIER90 runs.
  cat >> "$path" <<'EOF'
NCORE = 1
EOF
  if [[ -n "$KPAR_TAG" ]]; then
    cat >> "$path" <<EOF
KPAR = ${KPAR_TAG}
EOF
  fi
}

for p_gpa in $PRESSURES_GPA; do
  if [[ "$p_gpa" == *.* ]]; then
    label="P${p_gpa//./p}"
  else
    label="P${p_gpa}"
  fi
  pstress="$(awk "BEGIN { printf \"%.6g\", 10.0 * (${p_gpa}) }")"

  case_dir="$WORKFLOW_ROOT/$label"
  relax_dir="$case_dir/01_relax"
  mkdir -p "$relax_dir"
  cp "$SOURCE_POSCAR" "$relax_dir/POSCAR"
  copy_potcar_if_available "$relax_dir"
  write_relax_incar "$relax_dir/INCAR" "$label" "$pstress"
  write_mesh_kpoints "$relax_dir/KPOINTS" "RELAX mesh for ${label}" "$RELAX_KX" "$RELAX_KY" "$RELAX_KZ"
  write_run_script "$relax_dir/run.sh" "$VASP_STD_EXE"

  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    binary="$(pipeline_binary "$pipeline")"
    scf_dir="$case_dir/02_scf_${suffix}"
    dos_dir="$case_dir/03_dos_${suffix}"
    band_dir="$case_dir/04_band_${suffix}"

    mkdir -p "$scf_dir" "$dos_dir" "$band_dir"
    cp "$SOURCE_POSCAR" "$scf_dir/POSCAR"
    cp "$SOURCE_POSCAR" "$dos_dir/POSCAR"
    cp "$SOURCE_POSCAR" "$band_dir/POSCAR"
    copy_potcar_if_available "$scf_dir"
    copy_potcar_if_available "$dos_dir"
    copy_potcar_if_available "$band_dir"

    write_electronic_incar "$scf_dir/INCAR" "$pipeline" "scf" "$label"
    write_electronic_incar "$dos_dir/INCAR" "$pipeline" "dos" "$label"
    write_electronic_incar "$band_dir/INCAR" "$pipeline" "band" "$label"

    write_mesh_kpoints "$scf_dir/KPOINTS" "SCF mesh for ${label}" "$SCF_KX" "$SCF_KY" "$SCF_KZ"
    write_mesh_kpoints "$dos_dir/KPOINTS" "DOS mesh for ${label}" "$DOS_KX" "$DOS_KY" "$DOS_KZ"
    write_mesh_kpoints "$band_dir/KPOINTS" "Regular mesh retained for band workflow" "$BAND_KX" "$BAND_KY" "$BAND_KZ"
    cp "$band_dir/KPOINTS" "$band_dir/KPOINTS.mesh"

    write_band_kpoints_opt "$band_dir/KPOINTS_OPT"

    write_run_script "$scf_dir/run.sh" "$binary"
    write_run_script "$dos_dir/run.sh" "$binary"
    write_run_script "$band_dir/run.sh" "$binary"
  done

  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      binary="$(pipeline_binary "$pipeline")"
      wannier_dir="$case_dir/05_wannier_${suffix}"
      mkdir -p "$wannier_dir"
      cp "$SOURCE_POSCAR" "$wannier_dir/POSCAR"
      copy_potcar_if_available "$wannier_dir"
      write_wannier_incar "$wannier_dir/INCAR" "$pipeline" "$label"
      write_mesh_kpoints "$wannier_dir/KPOINTS" "Wannier uniform mesh for ${label}" "$WANNIER_KX" "$WANNIER_KY" "$WANNIER_KZ"
      write_wannier_win "$wannier_dir/wannier90.win" "$(pipeline_needs_soc "$pipeline")" "$wannier_dir/POSCAR"
      write_run_script "$wannier_dir/run_vasp_wannier.sh" "$binary"
cat > "$wannier_dir/run_wannier90.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"
if [[ -f /home/shahi/bin/dft_tools/core_affinity.sh ]]; then
  source /home/shahi/bin/dft_tools/core_affinity.sh
  dft_configure_core_affinity
fi
WANNIER90_EXE="${WANNIER90_EXE}"
POSTW90_EXE="${POSTW90_EXE}"

if [[ ! -x "\$WANNIER90_EXE" ]]; then
  echo "ERROR: wannier90 executable not found: \$WANNIER90_EXE" >&2
  exit 2
fi

"\$WANNIER90_EXE" wannier90 | tee wannier90.run.log

if [[ -n "\${POSTW90_CMD:-}" ]]; then
  bash -lc "\$POSTW90_CMD wannier90" | tee postw90.run.log
elif [[ -n "\$POSTW90_EXE" && -x "\$POSTW90_EXE" ]]; then
  "\$POSTW90_EXE" wannier90 | tee postw90.run.log
else
  echo "postw90.x not found or not executable; skipped postw90 DOS/kpath post-processing."
fi
EOF
      chmod +x "$wannier_dir/run_wannier90.sh"
    done
  fi

  cat > "$case_dir/generate_potcar_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

echo "Launching VASPKIT in 01_relax to generate POTCAR for ${SYSTEM_NAME}."
echo "Use the POTCAR-generation menu in VASPKIT for this POSCAR."
( cd 01_relax && "\$VASPKIT_EXE" )

if [[ ! -f 01_relax/POTCAR ]]; then
  echo "ERROR: POTCAR was not generated in 01_relax." >&2
  exit 2
fi
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/generate_potcar_vaspkit.sh" <<EOF
cp 01_relax/POTCAR 02_scf_${suffix}/POTCAR
cp 01_relax/POTCAR 03_dos_${suffix}/POTCAR
cp 01_relax/POTCAR 04_band_${suffix}/POTCAR
EOF
  done
  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/generate_potcar_vaspkit.sh" <<EOF
cp 01_relax/POTCAR 05_wannier_${suffix}/POTCAR
EOF
    done
  fi
  cat >> "$case_dir/generate_potcar_vaspkit.sh" <<'EOF'
echo "Copied POTCAR into all generated step folders."
EOF
  chmod +x "$case_dir/generate_potcar_vaspkit.sh"

  cat > "$case_dir/prepare_poscar_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

echo "Launching VASPKIT in 01_relax for POSCAR/structure preparation."
echo "Useful VASPKIT tasks here include standard cell, primitive cell, reformat POSCAR, and symmetry inspection."
echo "After VASPKIT exits, this helper can sync the selected POSCAR into all generated folders."
( cd 01_relax && "\$VASPKIT_EXE" )

candidate=""
for name in PRIMCELL.vasp PRIMCELL.POSCAR POSCAR.primitive POSCAR_primitive POSCAR.prim STANDARD_CELL.vasp POSCAR.standard POSCAR_std REFORMATTED.vasp POSCAR.new POSCAR; do
  if [[ -f "01_relax/\$name" ]]; then
    candidate="\$name"
    break
  fi
done

if [[ -z "\$candidate" ]]; then
  echo "ERROR: no POSCAR-like candidate found in 01_relax after VASPKIT." >&2
  exit 2
fi

echo "Selected candidate: 01_relax/\$candidate"
read -r -p "Sync this structure into all generated folders? (y/N): " answer || true
case "\${answer:-n}" in
  y|Y|yes|YES) ;;
  *)
    echo "No files changed."
    exit 0
    ;;
esac

master="01_relax/\$candidate"
if [[ "\$candidate" != "POSCAR" ]]; then
  [[ -f 01_relax/POSCAR.before_vaspkit_structure ]] || cp 01_relax/POSCAR 01_relax/POSCAR.before_vaspkit_structure
  cp "\$master" 01_relax/POSCAR
  master="01_relax/POSCAR"
fi

sync_poscar() {
  local dir="\$1"
  [[ -d "\$dir" ]] || return 0
  [[ -f "\$dir/POSCAR.before_vaspkit_structure" ]] || cp "\$dir/POSCAR" "\$dir/POSCAR.before_vaspkit_structure"
  cp "\$master" "\$dir/POSCAR"
}

sync_poscar 01_relax
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/prepare_poscar_vaspkit.sh" <<EOF
sync_poscar 02_scf_${suffix}
sync_poscar 03_dos_${suffix}
sync_poscar 04_band_${suffix}
EOF
  done
  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/prepare_poscar_vaspkit.sh" <<EOF
sync_poscar 05_wannier_${suffix}
EOF
    done
  fi
  cat >> "$case_dir/prepare_poscar_vaspkit.sh" <<'EOF'
echo "Synced VASPKIT-prepared POSCAR into all generated step folders."
echo "Backups were kept as POSCAR.before_vaspkit_structure."
EOF
  chmod +x "$case_dir/prepare_poscar_vaspkit.sh"

  cat > "$case_dir/generate_kmesh_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

if [[ \$# -lt 1 || \$# -gt 2 ]]; then
  echo "Usage: bash generate_kmesh_vaspkit.sh <relax|scf|dos|band|wannier> [pipeline]" >&2
  echo "Available pipelines: ${PIPELINES}" >&2
  echo "Available Wannier pipelines: ${WANNIER_PIPELINES}" >&2
  exit 2
fi

stage="\$1"
pipeline="\${2:-}"
target_dir=""
case "\$stage" in
  relax)
    target_dir="01_relax"
    ;;
  scf|dos|band)
    if [[ -z "\$pipeline" ]]; then
      echo "ERROR: pipeline is required for \$stage." >&2
      exit 2
    fi
    case "\$pipeline" in
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/generate_kmesh_vaspkit.sh" <<EOF
      ${pipeline})
        case "\$stage" in
          scf) target_dir="02_scf_${suffix}" ;;
          dos) target_dir="03_dos_${suffix}" ;;
          band) target_dir="04_band_${suffix}" ;;
        esac
        ;;
EOF
  done
  cat >> "$case_dir/generate_kmesh_vaspkit.sh" <<'EOF'
      *)
        echo "Unknown pipeline: $pipeline" >&2
        exit 2
        ;;
    esac
    ;;
  wannier)
    if [[ -z "$pipeline" ]]; then
      echo "ERROR: pipeline is required for wannier." >&2
      exit 2
    fi
    case "$pipeline" in
EOF
  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/generate_kmesh_vaspkit.sh" <<EOF
      ${pipeline})
        target_dir="05_wannier_${suffix}"
        ;;
EOF
    done
  fi
  cat >> "$case_dir/generate_kmesh_vaspkit.sh" <<'EOF'
      *)
        echo "Unknown Wannier pipeline: $pipeline" >&2
        exit 2
        ;;
    esac
    ;;
  *)
    echo "Unknown stage: $stage" >&2
    exit 2
    ;;
esac

if [[ ! -d "$target_dir" ]]; then
  echo "ERROR: target directory not found: $target_dir" >&2
  exit 2
fi

if [[ -f 01_relax/CONTCAR && "$stage" != "relax" ]]; then
  cp 01_relax/CONTCAR "$target_dir/POSCAR"
fi

echo "Launching VASPKIT in $target_dir for $stage KPOINTS/KPATH preparation."
case "$stage" in
  band)
    echo "Use VASPKIT's band-path/KPATH generator. This helper will place the result in KPOINTS_OPT."
    cp "$target_dir/KPOINTS.mesh" "$target_dir/KPOINTS"
    ;;
  *)
    echo "Use VASPKIT's KPOINTS generation menu for the current POSCAR."
    ;;
esac

[[ -f "$target_dir/KPOINTS.before_vaspkit" ]] || cp "$target_dir/KPOINTS" "$target_dir/KPOINTS.before_vaspkit"
if [[ "$stage" == "band" ]]; then
  rm -f "$target_dir/KPOINTS" "$target_dir/KPOINT.in" "$target_dir/KPOINTS.in" "$target_dir/KPATH.in"
fi
( cd "$target_dir" && "$VASPKIT_EXE" )

if [[ "$stage" == "band" ]]; then
  candidate=""
  for name in KPOINTS KPOINT.in KPOINTS.in KPATH.in; do
    if [[ -f "$target_dir/$name" ]]; then
      candidate="$name"
      break
    fi
  done
  if [[ -z "$candidate" ]]; then
    echo "ERROR: VASPKIT did not create a band k-path file." >&2
    exit 2
  fi
  cp "$target_dir/$candidate" "$target_dir/KPOINTS_OPT"
  cp "$target_dir/KPOINTS.mesh" "$target_dir/KPOINTS"
  if [[ -f "$target_dir/PRIMCELL.vasp" ]]; then
    cp "$target_dir/PRIMCELL.vasp" "$target_dir/POSCAR"
    echo "Copied PRIMCELL.vasp -> POSCAR in $target_dir."
  fi
  echo "Updated $target_dir/KPOINTS_OPT from $candidate and restored mesh KPOINTS."
else
  if [[ ! -f "$target_dir/KPOINTS" ]]; then
    echo "ERROR: KPOINTS was not found after VASPKIT." >&2
    exit 2
  fi
  echo "Updated $target_dir/KPOINTS. Previous file is KPOINTS.before_vaspkit."
fi
EOF
  chmod +x "$case_dir/generate_kmesh_vaspkit.sh"

  cat > "$case_dir/run_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

if [[ \$# -eq 0 ]]; then
  echo "Usage: bash run_vaspkit.sh <folder> [purpose]"
  echo
  echo "Available folders:"
  for d in 01_relax 02_scf_* 03_dos_* 04_band_* 05_wannier_* 90_convergence_*/*; do
    [[ -d "\$d" ]] || continue
    echo "  - \$d"
  done
  echo
  echo "Examples:"
  echo "  bash run_vaspkit.sh 01_relax poscar"
  echo "  bash run_vaspkit.sh 02_scf_pbe_mbj_soc kmesh"
  echo "  bash run_vaspkit.sh 04_band_pbe_mbj_soc kpath"
  echo "  bash run_vaspkit.sh 03_dos_pbe_mbj_soc analysis"
  echo
  echo "Dedicated helpers:"
  echo "  bash prepare_poscar_vaspkit.sh"
  echo "  bash generate_kmesh_vaspkit.sh relax"
  echo "  bash generate_kmesh_vaspkit.sh dos pbe_mbj_soc"
  echo "  bash generate_band_kpath_vaspkit.sh pbe_mbj_soc"
  exit 0
fi

folder="\$1"
purpose="\${2:-auto}"
if [[ ! -d "\$folder" ]]; then
  echo "ERROR: folder not found: \$folder" >&2
  exit 2
fi

echo "Launching VASPKIT in: \$(pwd)/\$folder"
case "\$purpose" in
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
    echo "Purpose: \$purpose"
    ;;
esac
case "\$folder" in
  01_relax)
    echo "Tip: use VASPKIT's POSCAR, POTCAR, or KPOINTS mesh menus as needed."
    ;;
  02_scf_*|90_convergence_*/*)
    echo "Tip: use VASPKIT's KPOINTS mesh menu, POTCAR menu, or analysis utilities as needed."
    ;;
  04_band_*)
    echo "Tip: generate a standard band-structure KPATH/KPOINTS."
    echo "After VASPKIT exits this helper will try to promote KPATH/KPOINTS outputs."
    ;;
  03_dos_*)
    echo "Tip: use VASPKIT DOS/PDOS analysis menus after VASP DOS is complete."
    ;;
  05_wannier_*)
    echo "Tip: use VASPKIT only for inspection/post-processing here; Wannier input is generated separately."
    ;;
esac

if [[ "\$purpose" == "kpath" && "\$folder" == 04_band_* && -f "\$folder/KPOINTS.mesh" ]]; then
  [[ -f "\$folder/KPOINTS.before_vaspkit" ]] || cp "\$folder/KPOINTS" "\$folder/KPOINTS.before_vaspkit"
  rm -f "\$folder/KPOINTS" "\$folder/KPOINT.in" "\$folder/KPOINTS.in" "\$folder/KPATH.in"
fi

( cd "\$folder" && "\$VASPKIT_EXE" )

case "\$folder" in
  04_band_*)
    if [[ -f "\$folder/KPOINTS.mesh" ]]; then
      candidate=""
      for name in KPOINT.in KPOINTS.in KPATH.in; do
        if [[ -f "\$folder/\$name" ]]; then
          candidate="\$name"
          break
        fi
      done
      if [[ -z "\$candidate" && "\$purpose" == "kpath" && -f "\$folder/KPOINTS" ]]; then
        candidate="KPOINTS"
      fi
      if [[ -n "\$candidate" ]]; then
        cp "\$folder/\$candidate" "\$folder/KPOINTS_OPT"
        cp "\$folder/KPOINTS.mesh" "\$folder/KPOINTS"
        echo "Updated \$folder/KPOINTS_OPT from \$candidate and restored mesh KPOINTS."
      fi
      if [[ -f "\$folder/PRIMCELL.vasp" ]]; then
        cp "\$folder/PRIMCELL.vasp" "\$folder/POSCAR"
        echo "Copied PRIMCELL.vasp -> POSCAR in \$folder."
      fi
    fi
    ;;
esac
EOF
  chmod +x "$case_dir/run_vaspkit.sh"

  cat > "$case_dir/prepare_followup.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
copy_if_present() {
  local src="$1"
  local dst="$2"
  if [[ -f "$src" ]]; then
    cp "$src" "$dst"
  else
    echo "Skip missing source: $src"
  fi
}
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/prepare_followup.sh" <<EOF
copy_if_present 01_relax/CONTCAR 02_scf_${suffix}/POSCAR
copy_if_present 01_relax/CONTCAR 03_dos_${suffix}/POSCAR
copy_if_present 01_relax/CONTCAR 04_band_${suffix}/POSCAR
copy_if_present 02_scf_${suffix}/CHGCAR 03_dos_${suffix}/
copy_if_present 02_scf_${suffix}/CHGCAR 04_band_${suffix}/
if [[ -f 02_scf_${suffix}/WAVECAR ]]; then
  copy_if_present 02_scf_${suffix}/WAVECAR 03_dos_${suffix}/
  copy_if_present 02_scf_${suffix}/WAVECAR 04_band_${suffix}/
fi
EOF
  done
  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/prepare_followup.sh" <<EOF
copy_if_present 01_relax/CONTCAR 05_wannier_${suffix}/POSCAR
copy_if_present 02_scf_${suffix}/CHGCAR 05_wannier_${suffix}/
if [[ -f 02_scf_${suffix}/WAVECAR ]]; then
  copy_if_present 02_scf_${suffix}/WAVECAR 05_wannier_${suffix}/
fi
EOF
    done
  fi
  for pipeline in $PIPELINES; do
    parent="$(pipeline_parent_for_seed "$pipeline")"
    if [[ -n "$parent" ]]; then
      suffix="$(pipeline_suffix "$pipeline")"
      parent_suffix="$(pipeline_suffix "$parent")"
      cat >> "$case_dir/prepare_followup.sh" <<EOF
if [[ -f 02_scf_${parent_suffix}/CHGCAR ]]; then
  copy_if_present 02_scf_${parent_suffix}/CHGCAR 02_scf_${suffix}/
fi
if [[ -f 02_scf_${parent_suffix}/WAVECAR ]]; then
  copy_if_present 02_scf_${parent_suffix}/WAVECAR 02_scf_${suffix}/
fi
EOF
    fi
  done
  cat >> "$case_dir/prepare_followup.sh" <<'EOF'
echo "Updated POSCAR/CHGCAR/WAVECAR for all generated pipelines."
EOF
  chmod +x "$case_dir/prepare_followup.sh"

  cat > "$case_dir/generate_band_kpath_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

if [[ \$# -ne 1 ]]; then
  echo "Usage: bash generate_band_kpath_vaspkit.sh <pipeline>" >&2
  echo "Available pipelines: ${PIPELINES}" >&2
  exit 2
fi

pipeline="\$1"
case "\$pipeline" in
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/generate_band_kpath_vaspkit.sh" <<EOF
  ${pipeline})
    band_dir="04_band_${suffix}"
    ;;
EOF
  done
  cat >> "$case_dir/generate_band_kpath_vaspkit.sh" <<'EOF'
  *)
    echo "Unknown pipeline: $pipeline" >&2
    exit 2
    ;;
esac

if [[ -f 01_relax/CONTCAR ]]; then
  cp 01_relax/CONTCAR "${band_dir}/POSCAR"
fi

cd "${band_dir}"
cp KPOINTS.mesh KPOINTS

if [[ "${DFT_FORCE_KPATH:-0}" != "1" && -s KPOINTS_OPT ]] && ! grep -qi "placeholder" KPOINTS_OPT; then
  echo "KPOINTS_OPT already exists in ${band_dir}; skipping VASPKIT. Set DFT_FORCE_KPATH=1 to regenerate."
  exit 0
fi

echo "Launching VASPKIT in ${band_dir}."
echo "Generate the standard band-structure k-path from the relaxed POSCAR."
rm -f KPOINTS KPOINT.in KPOINTS.in KPATH.in
"$VASPKIT_EXE"

candidate=""
for name in KPOINTS KPOINT.in KPOINTS.in KPATH.in; do
  if [[ -f "$name" ]]; then
    candidate="$name"
    break
  fi
done

if [[ -z "$candidate" ]]; then
  echo "ERROR: VASPKIT did not create a k-path file." >&2
  exit 2
fi

cp "$candidate" KPOINTS_OPT
cp KPOINTS.mesh KPOINTS

if [[ -f PRIMCELL.vasp ]]; then
  cp PRIMCELL.vasp POSCAR
  echo "Copied PRIMCELL.vasp -> POSCAR for the band step."
fi

echo "Updated KPOINTS_OPT from VASPKIT and restored the regular mesh in KPOINTS."
EOF
  chmod +x "$case_dir/generate_band_kpath_vaspkit.sh"

  cat > "$case_dir/run_sequence.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

if [[ ! -f 01_relax/POTCAR ]]; then
  echo "[0] Generate POTCAR with VASPKIT"
  bash generate_potcar_vaspkit.sh
fi

if [[ "\${VASPKIT_POSCAR_PREP:-$VASPKIT_POSCAR_PREP}" == "1" ]]; then
  echo "[0a] Optional POSCAR preparation with VASPKIT"
  bash prepare_poscar_vaspkit.sh
fi

if [[ "\${VASPKIT_KMESH_PREP:-$VASPKIT_KMESH_PREP}" == "1" ]]; then
  echo "[0b] Optional relax KPOINTS generation with VASPKIT"
  bash generate_kmesh_vaspkit.sh relax
fi

step_complete() {
  local dir="\$1"
  shift
  if [[ "\${DFT_FORCE_RERUN:-0}" == "1" ]]; then
    return 1
  fi
  local f
  for f in "\$@"; do
    [[ -s "\$dir/\$f" ]] || return 1
  done
  if [[ -s "\$dir/OUTCAR" ]]; then
    grep -q "General timing and accounting" "\$dir/OUTCAR" || return 1
  fi
  return 0
}

run_vasp_step() {
  local label="\$1"
  local dir="\$2"
  shift 2
  if step_complete "\$dir" "\$@"; then
    echo "\${label} already complete in \${dir}; skipping"
  else
    echo "\${label}"
    ( cd "\$dir" && bash run.sh )
  fi
}

run_vasp_step "[1] RELAX" "01_relax" CONTCAR OUTCAR

echo "[2] Sync relaxed geometry"
bash prepare_followup.sh

for pipeline in ${PIPELINES}; do
  if [[ "\${VASPKIT_KMESH_PREP:-$VASPKIT_KMESH_PREP}" == "1" ]]; then
    echo "[2a] Optional SCF KPOINTS generation with VASPKIT for \$pipeline"
    bash generate_kmesh_vaspkit.sh scf "\$pipeline"
  fi
  echo "[3] SCF for \$pipeline"
  (
    case "\$pipeline" in
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/run_sequence.sh" <<EOF
      ${pipeline}) cd 02_scf_${suffix} ;;
EOF
  done
  cat >> "$case_dir/run_sequence.sh" <<'EOF'
    esac
    if step_complete "." CHGCAR WAVECAR OUTCAR; then
      echo "SCF for $pipeline already complete; skipping"
    else
      bash run.sh
    fi
  )
done

echo "[4] Sync CHGCAR/WAVECAR for DOS/BAND"
bash prepare_followup.sh

echo "[5] Generate KPOINTS_OPT as needed"
echo "Use: bash generate_band_kpath_vaspkit.sh <pipeline>"
echo "Available:"
EOF
  for pipeline in $PIPELINES; do
    cat >> "$case_dir/run_sequence.sh" <<EOF
echo "  - ${pipeline}"
EOF
  done
  cat >> "$case_dir/run_sequence.sh" <<'EOF'

echo "[6] Run desired DOS/BAND folders manually."
EOF
  chmod +x "$case_dir/run_sequence.sh"

  cat > "$case_dir/run_everything.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

if [[ \$# -ne 1 ]]; then
  echo "Usage: bash run_everything.sh <pipeline>" >&2
  echo "Available pipelines: ${PIPELINES}" >&2
  exit 2
fi

pipeline="\$1"
case "\$pipeline" in
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/run_everything.sh" <<EOF
  ${pipeline})
    scf_dir="02_scf_${suffix}"
    dos_dir="03_dos_${suffix}"
    band_dir="04_band_${suffix}"
    ;;
EOF
  done
  cat >> "$case_dir/run_everything.sh" <<'EOF'
  *)
    echo "Unknown pipeline: $pipeline" >&2
    exit 2
    ;;
esac

DFT_NOTIFY_SCRIPT="${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"
notify_dft_exit() {
  local rc=$?
  if [[ "${DFT_NOTIFY:-0}" == "1" ]]; then
    if [[ "$rc" -eq 0 ]]; then
      "$DFT_NOTIFY_SCRIPT" success "VASP direct workflow completed: ${pipeline}" "Folder: $(pwd)" || true
    else
      "$DFT_NOTIFY_SCRIPT" failed "VASP direct workflow failed: ${pipeline}" "Folder: $(pwd)
Exit code: $rc
Check the last active step output and vasp.out/OUTCAR files." || true
    fi
  fi
  exit "$rc"
}
trap notify_dft_exit EXIT

step_complete() {
  local dir="$1"
  shift
  if [[ "${DFT_FORCE_RERUN:-0}" == "1" ]]; then
    return 1
  fi
  local f
  for f in "$@"; do
    [[ -s "$dir/$f" ]] || return 1
  done
  if [[ -s "$dir/OUTCAR" ]]; then
    grep -q "General timing and accounting" "$dir/OUTCAR" || return 1
  fi
  return 0
}

run_vasp_step() {
  local label="$1"
  local dir="$2"
  shift 2
  if step_complete "$dir" "$@"; then
    echo "${label} already complete in ${dir}; skipping"
  else
    echo "${label}"
    ( cd "$dir" && bash run.sh )
  fi
}

if [[ ! -f 01_relax/POTCAR ]]; then
  echo "[0/6] Generate POTCAR with VASPKIT"
  bash generate_potcar_vaspkit.sh
fi

if [[ "${VASPKIT_POSCAR_PREP:-0}" == "1" ]]; then
  echo "[0a/6] Optional POSCAR preparation with VASPKIT"
  bash prepare_poscar_vaspkit.sh
fi

if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
  echo "[0b/6] Optional relax KPOINTS generation with VASPKIT"
  bash generate_kmesh_vaspkit.sh relax
fi

run_vasp_step "[1/6] RELAX" "01_relax" CONTCAR OUTCAR

echo "[2/6] Sync relaxed geometry and seed files"
bash prepare_followup.sh

if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
  echo "[2a/6] Optional SCF KPOINTS generation with VASPKIT for $pipeline"
  bash generate_kmesh_vaspkit.sh scf "$pipeline"
fi

run_vasp_step "[3/6] SCF for $pipeline" "$scf_dir" CHGCAR WAVECAR OUTCAR

echo "[4/6] Sync CHGCAR/WAVECAR for DOS/BAND"
bash prepare_followup.sh

if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
  echo "[4a/6] Optional DOS KPOINTS generation with VASPKIT for $pipeline"
  bash generate_kmesh_vaspkit.sh dos "$pipeline"
fi

echo "[5/6] Generate KPOINTS_OPT with VASPKIT for $pipeline"
bash generate_band_kpath_vaspkit.sh "$pipeline"

if [[ -s "$band_dir/KPOINTS_OPT" ]]; then
  cp "$band_dir/KPOINTS_OPT" "$band_dir/KPOINTS"
  echo "[5/6] Copied KPOINTS_OPT -> KPOINTS for $pipeline band run"
fi

echo "[6/6] DOS and BAND for $pipeline"
run_vasp_step "[6/6] DOS for $pipeline" "$dos_dir" DOSCAR OUTCAR
run_vasp_step "[6/6] BAND for $pipeline" "$band_dir" EIGENVAL OUTCAR
EOF
  chmod +x "$case_dir/run_everything.sh"

  if [[ "$WANNIER_MODE" == "1" ]]; then
    cat > "$case_dir/run_wannier.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

if [[ \$# -ne 1 ]]; then
  echo "Usage: bash run_wannier.sh <pipeline>" >&2
  echo "Available Wannier pipelines: ${WANNIER_PIPELINES}" >&2
  exit 2
fi

pipeline="\$1"
case "\$pipeline" in
EOF
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/run_wannier.sh" <<EOF
  ${pipeline})
    scf_dir="02_scf_${suffix}"
    wannier_dir="05_wannier_${suffix}"
    ;;
EOF
    done
    cat >> "$case_dir/run_wannier.sh" <<'EOF'
  *)
    echo "Unknown Wannier pipeline: $pipeline" >&2
    exit 2
    ;;
esac

DFT_NOTIFY_SCRIPT="${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"
notify_dft_exit() {
  local rc=$?
  if [[ "${DFT_NOTIFY:-0}" == "1" ]]; then
    if [[ "$rc" -eq 0 ]]; then
      "$DFT_NOTIFY_SCRIPT" success "VASP Wannier workflow completed: ${pipeline}" "Folder: $(pwd)" || true
    else
      "$DFT_NOTIFY_SCRIPT" failed "VASP Wannier workflow failed: ${pipeline}" "Folder: $(pwd)
Exit code: $rc
Check VASP Wannier, wannier90, and postw90 outputs." || true
    fi
  fi
  exit "$rc"
}
trap notify_dft_exit EXIT

step_complete() {
  local dir="$1"
  shift
  if [[ "${DFT_FORCE_RERUN:-0}" == "1" ]]; then
    return 1
  fi
  local f
  for f in "$@"; do
    [[ -s "$dir/$f" ]] || return 1
  done
  if [[ -s "$dir/OUTCAR" ]]; then
    grep -q "General timing and accounting" "$dir/OUTCAR" || return 1
  fi
  return 0
}

read_wannier_efermi() {
  local outcar="$1"
  awk '/E-fermi/ { ef = $3 } END { if (ef == "") exit 1; print ef }' "$outcar"
}

update_wannier_windows() {
  local dir="$1"
  local win="$dir/wannier90.win"
  [[ -f "$win" ]] || return 0

  local reference="${WANNIER_WINDOW_REFERENCE:-fermi}"
  local dis_win="${WANNIER_DIS_WIN_REL:--8 8}"
  local dis_froz="${WANNIER_DIS_FROZ_REL:--2 2}"
  local dis_min dis_max froz_min froz_max ef tmp
  read -r dis_min dis_max <<< "$dis_win"
  read -r froz_min froz_max <<< "$dis_froz"

  if [[ "$reference" == "fermi" ]]; then
    ef=""
    if [[ -f "$dir/OUTCAR" ]]; then
      ef="$(read_wannier_efermi "$dir/OUTCAR" || true)"
    fi
    if [[ -n "$ef" ]]; then
      dis_min="$(awk -v ef="$ef" -v x="$dis_min" 'BEGIN { printf "%.8f", ef + x }')"
      dis_max="$(awk -v ef="$ef" -v x="$dis_max" 'BEGIN { printf "%.8f", ef + x }')"
      froz_min="$(awk -v ef="$ef" -v x="$froz_min" 'BEGIN { printf "%.8f", ef + x }')"
      froz_max="$(awk -v ef="$ef" -v x="$froz_max" 'BEGIN { printf "%.8f", ef + x }')"
      echo "Updated Wannier windows around E-fermi=$ef eV: dis=[$dis_min,$dis_max], frozen=[$froz_min,$froz_max]"
    else
      echo "WARNING: could not read E-fermi from $dir/OUTCAR; leaving relative Wannier windows unchanged." >&2
    fi
  fi

  tmp="$(mktemp)"
  awk -v dis_min="$dis_min" -v dis_max="$dis_max" -v froz_min="$froz_min" -v froz_max="$froz_max" '
    /^[[:space:]]*dis_win_min[[:space:]]*=/ { next }
    /^[[:space:]]*dis_win_max[[:space:]]*=/ { next }
    /^[[:space:]]*dis_froz_min[[:space:]]*=/ { next }
    /^[[:space:]]*dis_froz_max[[:space:]]*=/ { next }
    /^[[:space:]]*dis_num_iter[[:space:]]*=/ {
      print
      print "dis_win_min = " dis_min
      print "dis_win_max = " dis_max
      print "dis_froz_min = " froz_min
      print "dis_froz_max = " froz_max
      inserted = 1
      next
    }
    { print }
    END {
      if (!inserted) {
        print "dis_win_min = " dis_min
        print "dis_win_max = " dis_max
        print "dis_froz_min = " froz_min
        print "dis_froz_max = " froz_max
      }
    }
  ' "$win" > "$tmp"
  mv "$tmp" "$win"
}

if [[ ! -f 01_relax/POTCAR ]]; then
  echo "[0/5] Generate POTCAR with VASPKIT"
  bash generate_potcar_vaspkit.sh
fi

if [[ "${VASPKIT_POSCAR_PREP:-0}" == "1" ]]; then
  echo "[0a/5] Optional POSCAR preparation with VASPKIT"
  bash prepare_poscar_vaspkit.sh
fi

if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
  echo "[0b/5] Optional relax KPOINTS generation with VASPKIT"
  bash generate_kmesh_vaspkit.sh relax
fi

if ! step_complete 01_relax CONTCAR OUTCAR; then
  echo "[1/5] RELAX"
  ( cd 01_relax && bash run.sh )
else
  echo "[1/5] RELAX already complete; skipping"
fi

echo "[2/5] Sync relaxed geometry and seed files"
bash prepare_followup.sh

if ! step_complete "$scf_dir" CHGCAR WAVECAR OUTCAR; then
  if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
    echo "[2a/5] Optional SCF KPOINTS generation with VASPKIT for $pipeline"
    bash generate_kmesh_vaspkit.sh scf "$pipeline"
  fi
  echo "[3/5] SCF for $pipeline"
  ( cd "$scf_dir" && bash run.sh )
  bash prepare_followup.sh
else
  echo "[3/5] SCF for $pipeline already complete; skipping"
fi

if [[ "${VASPKIT_KMESH_PREP:-0}" == "1" ]]; then
  echo "[3a/5] Optional Wannier KPOINTS generation with VASPKIT for $pipeline"
  bash generate_kmesh_vaspkit.sh wannier "$pipeline"
fi

if step_complete "$wannier_dir" wannier90.amn wannier90.mmn wannier90.eig OUTCAR; then
  echo "[4/5] VASP Wannier interface for $pipeline already complete; skipping"
else
  echo "[4/5] VASP Wannier interface for $pipeline"
  ( cd "$wannier_dir" && bash run_vasp_wannier.sh )
fi

echo "[4a/5] Refresh Wannier energy windows"
update_wannier_windows "$wannier_dir"

if [[ "${DFT_FORCE_RERUN:-0}" != "1" && "${DFT_FORCE_WANNIER90:-0}" != "1" && -s "$wannier_dir/wannier90.wout" && -s "$wannier_dir/wannier90_band.dat" ]]; then
  echo "[5/5] Wannier90/postw90 for $pipeline already complete; skipping"
else
  echo "[5/5] Wannier90/postw90 for $pipeline"
  ( cd "$wannier_dir" && bash run_wannier90.sh )
fi
EOF
    chmod +x "$case_dir/run_wannier.sh"
  fi

  cat > "$case_dir/README_case.txt" <<EOF
${SYSTEM_NAME} bulk pressure workflow ${label}

Pressure:
- ${label} = ${p_gpa} GPa
- PSTRESS = ${pstress} kB in 01_relax

Generated pipelines:
EOF
  for pipeline in $PIPELINES; do
    cat >> "$case_dir/README_case.txt" <<EOF
- ${pipeline}: $(pipeline_label "$pipeline")
EOF
  done
  cat >> "$case_dir/README_case.txt" <<EOF

Folders:
- 01_relax
EOF
  for pipeline in $PIPELINES; do
    suffix="$(pipeline_suffix "$pipeline")"
    cat >> "$case_dir/README_case.txt" <<EOF
- 02_scf_${suffix}
- 03_dos_${suffix}
- 04_band_${suffix}
EOF
  done
  if [[ "$WANNIER_MODE" == "1" ]]; then
    for pipeline in $WANNIER_PIPELINES; do
      suffix="$(pipeline_suffix "$pipeline")"
      cat >> "$case_dir/README_case.txt" <<EOF
- 05_wannier_${suffix}
EOF
    done
  fi
  cat >> "$case_dir/README_case.txt" <<EOF

Automation helpers:
- generate_potcar_vaspkit.sh
- prepare_poscar_vaspkit.sh
- generate_kmesh_vaspkit.sh <relax|scf|dos|band|wannier> [pipeline]
- run_vaspkit.sh <folder>
- prepare_followup.sh
- generate_band_kpath_vaspkit.sh <pipeline>
- run_sequence.sh
- run_everything.sh <pipeline>
$(if [[ "$WANNIER_MODE" == "1" ]]; then echo "- run_wannier.sh <pipeline>"; fi)

Chosen k-meshes:
- RELAX: ${RELAX_KX}x${RELAX_KY}x${RELAX_KZ}
- SCF:   ${SCF_KX}x${SCF_KY}x${SCF_KZ}
- DOS:   ${DOS_KX}x${DOS_KY}x${DOS_KZ}
- BAND regular mesh: ${BAND_KX}x${BAND_KY}x${BAND_KZ}

Recommended seeding:
- pbe starts from relaxed geometry
- pbe_soc is seeded from pbe when available
- pbe_mbj is seeded from pbe when available
- pbe_mbj_soc is seeded from pbe_mbj when available
EOF

  if [[ "$CONVERGENCE_MODE" == "1" ]]; then
    conv_suffix="$(pipeline_suffix "$CONV_PIPELINE")"
    conv_root="$case_dir/90_convergence_${conv_suffix}"
    mkdir -p "$conv_root"

    for encut_value in $CONV_ENCUTS; do
      test_dir="$conv_root/encut_${encut_value}"
      mkdir -p "$test_dir"
      cp "$case_dir/02_scf_${conv_suffix}/POSCAR" "$test_dir/POSCAR"
      cp "$case_dir/02_scf_${conv_suffix}/KPOINTS" "$test_dir/KPOINTS"
      cp "$case_dir/02_scf_${conv_suffix}/INCAR" "$test_dir/INCAR"
      sed -i "s/^ENCUT = .*/ENCUT = ${encut_value}/" "$test_dir/INCAR"
      write_run_script "$test_dir/run.sh" "$(pipeline_binary "$CONV_PIPELINE")"
    done

    for mesh_token in $CONV_DOS_MESHES; do
      mesh_label="${mesh_token// /_}"
      mesh_label="${mesh_label//x/_}"
      read -r mkx mky mkz <<< "$(normalize_mesh_token "$mesh_token")"
      test_dir="$conv_root/dosmesh_${mesh_label}"
      mkdir -p "$test_dir"
      cp "$case_dir/03_dos_${conv_suffix}/POSCAR" "$test_dir/POSCAR"
      cp "$case_dir/03_dos_${conv_suffix}/INCAR" "$test_dir/INCAR"
      write_mesh_kpoints "$test_dir/KPOINTS" "DOS convergence mesh ${mesh_token}" "$mkx" "$mky" "$mkz"
      write_run_script "$test_dir/run.sh" "$(pipeline_binary "$CONV_PIPELINE")"
    done

    for nbands_value in $CONV_NBANDS; do
      test_dir="$conv_root/nbands_${nbands_value}"
      mkdir -p "$test_dir"
      cp "$case_dir/04_band_${conv_suffix}/POSCAR" "$test_dir/POSCAR"
      cp "$case_dir/04_band_${conv_suffix}/INCAR" "$test_dir/INCAR"
      cp "$case_dir/04_band_${conv_suffix}/KPOINTS" "$test_dir/KPOINTS"
      cp "$case_dir/04_band_${conv_suffix}/KPOINTS_OPT" "$test_dir/KPOINTS_OPT"
      sed -i "s/^NBANDS = .*/NBANDS = ${nbands_value}/" "$test_dir/INCAR"
      write_run_script "$test_dir/run.sh" "$(pipeline_binary "$CONV_PIPELINE")"
    done

    cat > "$conv_root/generate_potcar_vaspkit.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

VASPKIT_EXE="${VASPKIT_EXE}"
if [[ ! -x "\$VASPKIT_EXE" ]]; then
  echo "ERROR: vaspkit not executable: \$VASPKIT_EXE" >&2
  exit 2
fi

seed_dir=""
for d in encut_* dosmesh_* nbands_*; do
  if [[ -d "\$d" ]]; then
    seed_dir="\$d"
    break
  fi
done

if [[ -z "\$seed_dir" ]]; then
  echo "ERROR: no convergence test directory found." >&2
  exit 2
fi

echo "Launching VASPKIT in \$seed_dir to generate POTCAR for convergence tests."
( cd "\$seed_dir" && "\$VASPKIT_EXE" )

if [[ ! -f "\$seed_dir/POTCAR" ]]; then
  echo "ERROR: POTCAR was not generated in \$seed_dir." >&2
  exit 2
fi

for d in encut_* dosmesh_* nbands_*; do
  [[ -d "\$d" ]] || continue
  cp "\$seed_dir/POTCAR" "\$d/POTCAR"
done

echo "Copied POTCAR into all convergence-test folders."
EOF
    chmod +x "$conv_root/generate_potcar_vaspkit.sh"

    cat > "$conv_root/run_convergence.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:-list}"

ensure_potcar() {
  local missing=0
  for d in encut_* dosmesh_* nbands_*; do
    [[ -d "$d" ]] || continue
    if [[ ! -f "$d/POTCAR" ]]; then
      missing=1
      break
    fi
  done
  if [[ "$missing" -eq 1 ]]; then
    echo "POTCAR missing in one or more convergence folders."
    echo "Run: bash generate_potcar_vaspkit.sh"
    exit 2
  fi
}

run_group() {
  local pattern="$1"
  local label="$2"
  echo "Running ${label} convergence tests"
  for d in $pattern; do
    [[ -d "$d" ]] || continue
    echo "==> $d"
    ( cd "$d" && bash run.sh )
  done
}

case "$mode" in
  list)
    echo "Usage: bash run_convergence.sh [encut|dos|nbands|all|list]"
    echo
    echo "ENCUT tests:"
    for d in encut_*; do
      [[ -d "$d" ]] || continue
      echo "  - $d"
    done
    echo
    echo "DOS mesh tests:"
    for d in dosmesh_*; do
      [[ -d "$d" ]] || continue
      echo "  - $d"
    done
    echo
    echo "NBANDS tests:"
    for d in nbands_*; do
      [[ -d "$d" ]] || continue
      echo "  - $d"
    done
    ;;
  encut)
    ensure_potcar
    run_group "encut_*" "ENCUT"
    ;;
  dos)
    ensure_potcar
    run_group "dosmesh_*" "DOS mesh"
    ;;
  nbands)
    ensure_potcar
    run_group "nbands_*" "NBANDS"
    ;;
  all)
    ensure_potcar
    run_group "encut_*" "ENCUT"
    run_group "dosmesh_*" "DOS mesh"
    run_group "nbands_*" "NBANDS"
    ;;
  *)
    echo "Unknown mode: $mode" >&2
    echo "Use: bash run_convergence.sh [encut|dos|nbands|all|list]" >&2
    exit 2
    ;;
esac
EOF
    chmod +x "$conv_root/run_convergence.sh"

    cat >> "$case_dir/README_case.txt" <<EOF

Convergence folders:
- 90_convergence_${conv_suffix}/encut_*
- 90_convergence_${conv_suffix}/dosmesh_*
- 90_convergence_${conv_suffix}/nbands_*
- 90_convergence_${conv_suffix}/generate_potcar_vaspkit.sh
- 90_convergence_${conv_suffix}/run_convergence.sh
EOF
  fi
done

cat > "$WORKFLOW_ROOT/run_all_pressures.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

if [[ \$# -ne 1 ]]; then
  echo "Usage: bash run_all_pressures.sh <pipeline>" >&2
  echo "Available pipelines: ${PIPELINES}" >&2
  exit 2
fi

pipeline="\$1"
DFT_NOTIFY_SCRIPT="\${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"
notify_dft_exit() {
  local rc=\$?
  if [[ "\${DFT_NOTIFY:-0}" == "1" ]]; then
    if [[ "\$rc" -eq 0 ]]; then
      "\$DFT_NOTIFY_SCRIPT" success "VASP all-pressure direct workflow completed: \${pipeline}" "Folder: \$(pwd)" || true
    else
      "\$DFT_NOTIFY_SCRIPT" failed "VASP all-pressure direct workflow failed: \${pipeline}" "Folder: \$(pwd)
Exit code: \$rc" || true
    fi
  fi
  exit "\$rc"
}
trap notify_dft_exit EXIT
for case_dir in P*; do
  [[ -d "\$case_dir" ]] || continue
  if [[ ! -x "\$case_dir/run_everything.sh" ]]; then
    continue
  fi
  echo "==> \$case_dir: DOS/BAND workflow for \$pipeline"
  ( cd "\$case_dir" && bash run_everything.sh "\$pipeline" )
done
EOF
chmod +x "$WORKFLOW_ROOT/run_all_pressures.sh"

if [[ "$WANNIER_MODE" == "1" ]]; then
  cat > "$WORKFLOW_ROOT/run_all_pressures_wannier.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$(dirname "\$0")"

if [[ \$# -ne 1 ]]; then
  echo "Usage: bash run_all_pressures_wannier.sh <pipeline>" >&2
  echo "Available Wannier pipelines: ${WANNIER_PIPELINES}" >&2
  exit 2
fi

pipeline="\$1"
DFT_NOTIFY_SCRIPT="\${DFT_NOTIFY_SCRIPT:-/home/shahi/bin/dft_tools/notify.sh}"
notify_dft_exit() {
  local rc=\$?
  if [[ "\${DFT_NOTIFY:-0}" == "1" ]]; then
    if [[ "\$rc" -eq 0 ]]; then
      "\$DFT_NOTIFY_SCRIPT" success "VASP all-pressure Wannier workflow completed: \${pipeline}" "Folder: \$(pwd)" || true
    else
      "\$DFT_NOTIFY_SCRIPT" failed "VASP all-pressure Wannier workflow failed: \${pipeline}" "Folder: \$(pwd)
Exit code: \$rc" || true
    fi
  fi
  exit "\$rc"
}
trap notify_dft_exit EXIT
for case_dir in P*; do
  [[ -d "\$case_dir" ]] || continue
  if [[ ! -x "\$case_dir/run_wannier.sh" ]]; then
    continue
  fi
  echo "==> \$case_dir: Wannier workflow for \$pipeline"
  ( cd "\$case_dir" && bash run_wannier.sh "\$pipeline" )
done
EOF
  chmod +x "$WORKFLOW_ROOT/run_all_pressures_wannier.sh"
fi

cat > "$WORKFLOW_ROOT/README.md" <<EOF
# ${SYSTEM_NAME} Bulk Pressure Workflow

Generated from:
- POSCAR: $SOURCE_POSCAR

Pressure cases:
$(for p_gpa in $PRESSURES_GPA; do if [[ "$p_gpa" == *.* ]]; then echo "- P${p_gpa//./p}"; else echo "- P${p_gpa}"; fi; done)

Pipelines:
EOF
for pipeline in $PIPELINES; do
  cat >> "$WORKFLOW_ROOT/README.md" <<EOF
- ${pipeline}: $(pipeline_label "$pipeline")
EOF
done
cat >> "$WORKFLOW_ROOT/README.md" <<EOF

Default settings:
- ENCUT=${ENCUT}
- NBANDS=${NBANDS}
- NEDOS=${NEDOS}
- IVDW=${IVDW}
- RELAX_MESH=${RELAX_KX}x${RELAX_KY}x${RELAX_KZ}
- SCF_MESH=${SCF_KX}x${SCF_KY}x${SCF_KZ}
- DOS_MESH=${DOS_KX}x${DOS_KY}x${DOS_KZ}
- BAND_MESH=${BAND_KX}x${BAND_KY}x${BAND_KZ}
- DETECTED_CORES=${CORES_DETECTED}
- DETECTED_MEM_GB=${MEM_GB_DETECTED}
- NCORE_TAG=${NCORE_TAG:-unset}
- KPAR_TAG=${KPAR_TAG:-unset}
- VASPKIT_POSCAR_PREP=${VASPKIT_POSCAR_PREP}
- VASPKIT_KMESH_PREP=${VASPKIT_KMESH_PREP}
- CONVERGENCE_MODE=${CONVERGENCE_MODE}
- CONV_PIPELINE=${CONV_PIPELINE}

Workflow helpers per pressure folder:
- generate_potcar_vaspkit.sh
- prepare_poscar_vaspkit.sh
- generate_kmesh_vaspkit.sh <relax|scf|dos|band|wannier> [pipeline]
- run_vaspkit.sh <folder>
- prepare_followup.sh
- generate_band_kpath_vaspkit.sh <pipeline>
- run_sequence.sh
- run_everything.sh <pipeline>
$(if [[ "$WANNIER_MODE" == "1" ]]; then echo "- run_wannier.sh <pipeline>"; fi)

Top-level runners:
- bash run_all_pressures.sh <pipeline>
$(if [[ "$WANNIER_MODE" == "1" ]]; then echo "- bash run_all_pressures_wannier.sh <pipeline>"; fi)

Email notifications:
- Configure: DFT notify_test --setup
- Test: DFT notify_test --test
- Enable per run: DFT_NOTIFY=1 bash run_everything.sh <pipeline>
- Helper: /home/shahi/bin/dft_tools/notify.sh

VASPKIT executable used:
- ${VASPKIT_EXE}

VASP executables used:
- std: ${VASP_STD_EXE}
- ncl: ${VASP_NCL_EXE}

Wannier settings:
- WANNIER_MODE=${WANNIER_MODE}
- WANNIER_PIPELINES=${WANNIER_PIPELINES}
- WANNIER_NUM_WANN=${WANNIER_NUM_WANN}
- WANNIER_PROJECTIONS=${WANNIER_PROJECTIONS}
- WANNIER90_EXE=${WANNIER90_EXE:-unset}
- POSTW90_EXE=${POSTW90_EXE:-unset}
EOF

cat > "$WORKFLOW_ROOT/HOW_TO_RUN_WANNIER.md" <<EOF
# Step-By-Step VASP + Wannier90 DOS/Band Workflow

This workflow was generated for \`${SYSTEM_NAME}\` pressure calculations from:

\`${SOURCE_POSCAR}\`

It uses:

- VASP standard: \`${VASP_STD_EXE}\`
- VASP noncollinear/SOC: \`${VASP_NCL_EXE}\`
- VASPKIT: \`${VASPKIT_EXE}\`
- Wannier90: \`${WANNIER90_EXE:-not found}\`
- postw90: \`${POSTW90_EXE:-not found}\`

## 1. Choose The Physics Pipeline

Available VASP pipelines are:

- \`pbe\`: PBE only
- \`pbe_soc\`: PBE + SOC
- \`pbe_mbj\`: PBE + mBJ
- \`pbe_mbj_soc\`: PBE + mBJ + SOC

For heavy-element or SOC-sensitive materials, start with \`pbe_mbj_soc\`, then compare against \`pbe_soc\` and \`pbe\` to understand the SOC and mBJ effects.

## 2. Generate POTCAR

For one pressure folder:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash generate_potcar_vaspkit.sh
\`\`\`

VASPKIT opens interactively. Use the POTCAR generation menu for the POSCAR species order. The script copies the resulting POTCAR into all VASP and Wannier folders for that pressure.

Use VASPKIT for POSCAR/primitive/standard-cell preparation when needed:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash prepare_poscar_vaspkit.sh
\`\`\`

Use VASPKIT for KPOINTS mesh generation when you do not want the automatic mesh:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash generate_kmesh_vaspkit.sh relax
bash generate_kmesh_vaspkit.sh scf pbe_mbj_soc
bash generate_kmesh_vaspkit.sh dos pbe_mbj_soc
bash generate_kmesh_vaspkit.sh wannier pbe_mbj_soc
\`\`\`

For band calculations, use the dedicated KPATH helper:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash generate_band_kpath_vaspkit.sh pbe_mbj_soc
\`\`\`

You can also open VASPKIT interactively in any generated folder:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash run_vaspkit.sh 01_relax poscar
bash run_vaspkit.sh 02_scf_pbe_mbj_soc kmesh
bash run_vaspkit.sh 04_band_pbe_mbj_soc kpath
bash run_vaspkit.sh 03_dos_pbe_mbj_soc analysis
\`\`\`

If you want the runners to stop for VASPKIT at POSCAR or KPOINTS stages:

\`\`\`bash
VASPKIT_POSCAR_PREP=1 VASPKIT_KMESH_PREP=1 bash run_everything.sh pbe_mbj_soc
\`\`\`

## 3. Run One Pressure With Direct VASP DOS/Band

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash run_everything.sh pbe_mbj_soc
\`\`\`

This runs relaxation, SCF, VASPKIT k-path generation, DOS, and direct VASP band calculation for the selected pipeline.

## 4. Run One Pressure With Wannier90

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
bash run_wannier.sh pbe_mbj_soc
\`\`\`

The runner performs this sequence:

1. Relax the structure if \`01_relax/CONTCAR\` is missing.
2. Copy relaxed geometry into follow-up folders.
3. Run the selected SCF folder if \`CHGCAR\` is missing.
4. Run VASP with \`LWANNIER90=.TRUE.\` and \`LWRITE_MMN_AMN=.TRUE.\` in \`05_wannier_<pipeline>\`.
5. Run \`wannier90.x wannier90\` and then \`postw90.x wannier90\` when available.

## 5. Run All Pressures

Direct VASP DOS/band:

\`\`\`bash
cd ${WORKFLOW_ROOT}
bash run_all_pressures.sh pbe_mbj_soc
\`\`\`

Wannier90 DOS/band:

\`\`\`bash
cd ${WORKFLOW_ROOT}
bash run_all_pressures_wannier.sh pbe_mbj_soc
\`\`\`

## 5A. Email Notifications

Configure and test SMTP email notification:

\`\`\`bash
DFT notify_test --setup
DFT notify_test --test
\`\`\`

Enable notification for one run:

\`\`\`bash
cd ${WORKFLOW_ROOT}/P0
DFT_NOTIFY=1 bash run_everything.sh pbe_mbj_soc
DFT_NOTIFY=1 bash run_wannier.sh pbe_mbj_soc
\`\`\`

The runner sends success or failure email at exit. Notifications use \`/home/shahi/bin/dft_tools/notify.sh\` and \`~/.notify_email.conf\`.

## 6. Check The Wannier Input Before Production

Open:

\`\`\`bash
${WORKFLOW_ROOT}/P0/05_wannier_pbe_mbj_soc/wannier90.win
\`\`\`

The generated default projections are:

\`\`\`text
${WANNIER_PROJECTIONS}
\`\`\`

The generated \`num_wann=${WANNIER_NUM_WANN}\` must match the number of Wannier functions implied by your chosen projections and cell size. If your POSCAR has a different formula-unit count or you want a different orbital model, update \`WANNIER_NUM_WANN\` and \`WANNIER_PROJECTIONS\` before regenerating.

The generated \`begin kpoint_path\` block is only a safe placeholder. For final publication-quality Wannier bands, replace it with the material's correct high-symmetry path from VASPKIT/seekpath and compare the Wannier-interpolated band against the direct VASP band.

## 7. Required Validation

Before trusting the Wannier DOS/band:

- Confirm VASP SCF is converged with no serious warnings in \`OSZICAR\` and \`OUTCAR\`.
- Confirm \`wannier90.wout\` shows convergence of spread/minimization.
- Compare Wannier band with direct VASP band near the Fermi level.
- If the Wannier band misses important bands, increase \`NBANDS\`, widen \`WANNIER_DIS_WIN\`, or improve projections.

## 8. Regenerate Workflow With Different Settings

Example:

\`\`\`bash
cd /home/shahi/bin
CONVERGENCE_MODE=1 \\
WANNIER_MODE=1 \\
WANNIER_PIPELINES="pbe_mbj_soc" \\
WANNIER_NUM_WANN=${WANNIER_NUM_WANN} \\
WANNIER_PROJECTIONS="${WANNIER_PROJECTIONS}" \\
PIPELINES="pbe pbe_soc pbe_mbj pbe_mbj_soc" \\
PRESSURES_GPA="0 2 4 6" \\
VASP/setup_bulk_pressure_mbj_soc.sh \\
  ${SOURCE_POSCAR} \\
  ${TARGET_ROOT} \\
  "${SYSTEM_NAME}"
\`\`\`

Primary references used for the implementation:

- VASP Wiki: \`LWANNIER90\`, \`LWRITE_MMN_AMN\`, and \`WANNIER90_WIN\`
- Wannier90 documentation: \`wannier90.win\` parameters and \`postw90\` DOS/band post-processing
EOF

echo "Created workflow at: $WORKFLOW_ROOT"
