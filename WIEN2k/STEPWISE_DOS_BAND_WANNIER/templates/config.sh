# ============================================================================
# config.sh — editable defaults for the stepwise WIEN2k DOS/band/Wannier
# workflow installed into a case folder.
#
# Edit this file for each material before the Wannier step.
# All values can also be overridden via environment variables.
# ============================================================================

export WIENROOT="${WIENROOT:-/home/shahi/software/gnu/WIEN2k}"
export PATH="$WIENROOT:$PATH"
export SCRATCH="${SCRATCH:-$PWD}"

if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
    source /home/shahi/bin/dft_tools/core_affinity.sh
    dft_configure_core_affinity
fi

if [ -z "${CASE:-}" ]; then
    if [ -f "$(basename "$PWD").struct" ]; then
        CASE="$(basename "$PWD")"
    else
        set +f
        for _struct in ./*.struct; do
            if [ -f "$_struct" ]; then
                CASE="$(basename "${_struct%.struct}")"
                break
            fi
        done
        unset _struct
        set -f
    fi
fi

DFT_WIEN2K_NPROCS="${DFT_WIEN2K_NPROCS:-${WIEN2K_NPROCS:-${DFT_NPROCS:-4}}}"
DFT_WIEN2K_AUTO_MACHINES="${DFT_WIEN2K_AUTO_MACHINES:-1}"
ensure_dft_machines() {
    local i
    [ "${DFT_WIEN2K_AUTO_MACHINES}" = "1" ] || return 0
    [ -f .machines ] && return 0
    : > .machines
    for ((i = 0; i < DFT_WIEN2K_NPROCS; i++)); do
        printf '1:localhost\n' >> .machines
    done
    printf 'granularity:1\nextrafine:1\n' >> .machines
}
ensure_dft_machines

# ── Phase selection ─────────────────────────────────────────────────────────
ENABLE_SOC="${ENABLE_SOC:-0}"
PHASE="${PHASE:-pbe}"
SOC_DIRECTION="${SOC_DIRECTION:-0 0 1}"
SOC_FORCE_REINIT="${SOC_FORCE_REINIT:-0}"
SOC_POSTPROC_SERIAL="${SOC_POSTPROC_SERIAL:-0}"

# ── init_lapw ───────────────────────────────────────────────────────────────
VXC="${VXC:-13}"
ECUT="${ECUT:--6.0}"
RKMAX="${RKMAX:-8.0}"
NUMK="${NUMK:-3000}"
FERMIT="${FERMIT:-0.0037}"
PREC="${PREC:-2}"

# ── SCF convergence ─────────────────────────────────────────────────────────
PBE_EC="${PBE_EC:-0.00001}"
PBE_CC="${PBE_CC:-0.0001}"
PBE_ITER="${PBE_ITER:-120}"

# ── DOS / band plot windows ────────────────────────────────────────────────
DOS_NUMK="${DOS_NUMK:-20000}"
DOS_KSHIFT="${DOS_KSHIFT:-1}"
PLOT_EMIN="${PLOT_EMIN:--4.0}"
PLOT_EMAX="${PLOT_EMAX:-3.0}"

# ── Save directory names ────────────────────────────────────────────────────
SCALAR_SAVE_DIR="${SCALAR_SAVE_DIR:-${CASE}_pbe_save}"
SOC_SAVE_DIR="${SOC_SAVE_DIR:-${CASE}_pbe_soc_save}"
SOURCE_SAVE_DIR="${SOURCE_SAVE_DIR:-${SCALAR_SAVE_DIR}}"

# ── Wannier general settings ───────────────────────────────────────────────
WANN_SUBDIR_SUFFIX_SCALAR="${WANN_SUBDIR_SUFFIX_SCALAR:-pbe_w2w_nohdlo}"
WANN_SUBDIR_SUFFIX_SOC="${WANN_SUBDIR_SUFFIX_SOC:-pbe_soc_w2w_nohdlo}"
if [ -z "${WANN_SUBDIR_SUFFIX:-}" ]; then
    if [ "$ENABLE_SOC" = "1" ]; then
        WANN_SUBDIR_SUFFIX="${WANN_SUBDIR_SUFFIX_SOC}"
    else
        WANN_SUBDIR_SUFFIX="${WANN_SUBDIR_SUFFIX_SCALAR}"
    fi
fi

WANN_FORCE_NOHDLO="${WANN_FORCE_NOHDLO:-1}"
WANN_PREP_PREC="${WANN_PREP_PREC:-2}"
WANN_PREP_NUMK="${WANN_PREP_NUMK:-$NUMK}"
WANN_KX="${WANN_KX:-12}"
WANN_KY="${WANN_KY:-12}"
WANN_KZ="${WANN_KZ:-4}"

WANN_EMIN_SCALAR="${WANN_EMIN_SCALAR:--6.0}"
WANN_EMAX_SCALAR="${WANN_EMAX_SCALAR:-4.0}"
WANN_EMIN_SOC="${WANN_EMIN_SOC:--6.0}"
WANN_EMAX_SOC="${WANN_EMAX_SOC:-4.0}"
if [ -z "${WANN_EMIN:-}" ]; then
    if [ "$ENABLE_SOC" = "1" ]; then
        WANN_EMIN="${WANN_EMIN_SOC}"
    else
        WANN_EMIN="${WANN_EMIN_SCALAR}"
    fi
fi
if [ -z "${WANN_EMAX:-}" ]; then
    if [ "$ENABLE_SOC" = "1" ]; then
        WANN_EMAX="${WANN_EMAX_SOC}"
    else
        WANN_EMAX="${WANN_EMAX_SCALAR}"
    fi
fi

WANN_DIS_FROZ_MIN="${WANN_DIS_FROZ_MIN:--2.0}"
WANN_DIS_FROZ_MAX="${WANN_DIS_FROZ_MAX:-2.0}"

# Leave WANN_PROJ empty until you set the correct projections for your system.
# Examples:
#   WANN_PROJ="Te:p Zr:d"
#   WANN_PROJ="Bi:p Se:p"
#   WANN_PROJ="Ti:d O:p"
WANN_PROJ_SCALAR="${WANN_PROJ_SCALAR:-}"
WANN_PROJ_SOC="${WANN_PROJ_SOC:-$WANN_PROJ_SCALAR}"
WANN_SOC_DUPLICATE_PROJECTIONS="${WANN_SOC_DUPLICATE_PROJECTIONS:-1}"
if [ -z "${WANN_PROJ:-}" ]; then
    if [ "$ENABLE_SOC" = "1" ]; then
        WANN_PROJ="${WANN_PROJ_SOC}"
    else
        WANN_PROJ="${WANN_PROJ_SCALAR}"
    fi
fi

WANN_NUM_ITER="${WANN_NUM_ITER:-200}"
WANN_DIS_NUM_ITER="${WANN_DIS_NUM_ITER:-200}"
WANN_CONV_TOL="${WANN_CONV_TOL:-1.0e-7}"
WANN_DOS_KMESH="${WANN_DOS_KMESH:-48 18 18}"

POSTW90_MPI_NP="${POSTW90_MPI_NP:-${DFT_NPROCS:-4}}"
POSTW90_MPI_BIN="${POSTW90_MPI_BIN:-/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x}"
POSTW90_MPI_LAUNCHER="${POSTW90_MPI_LAUNCHER:-/home/shahi/software/gnu/openmpi-5.0.6/bin/mpirun}"
POSTW90_MPI_EXTRA_ARGS="${POSTW90_MPI_EXTRA_ARGS:-${DFT_MPIRUN_EXTRA_ARGS:-}}"
WANN_SOC_JOINVEC="${WANN_SOC_JOINVEC:-1}"

WANN_MAX_AVG_SPREAD="${WANN_MAX_AVG_SPREAD:-8.0}"
WANN_MAX_IMRE_RATIO="${WANN_MAX_IMRE_RATIO:-0.02}"
