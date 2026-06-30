#!/usr/bin/env bash

if [[ -n "${DFT_CORE_AFFINITY_SH_LOADED:-}" ]]; then
  return 0
fi
DFT_CORE_AFFINITY_SH_LOADED=1

dft_configure_core_affinity() {
  local policy
  policy="${DFT_CORE_POLICY:-ecore8x1}"
  case "$policy" in
    off|none|disable|disabled|0)
      return 0
      ;;
  esac

  local default_ranks default_omp
  case "$policy" in
    ecore8|ecore8x1)
      default_ranks=8
      default_omp=1
      ;;
    *)
      default_ranks=4
      default_omp=2
      ;;
  esac

  local ranks omp rankfile start_slot i slot_start slot_end cpuset
  if [[ "${DFT_RESPECT_EXISTING_NPROCS:-0}" == "1" ]]; then
    ranks="${DFT_NPROCS:-${NPROCS:-$default_ranks}}"
  else
    ranks="${DFT_NPROCS:-$default_ranks}"
  fi
  # Use the DFT policy value by default. Generic shell OMP_NUM_THREADS is often
  # left behind by older runs and should not silently undo the DFT policy.
  if [[ "${DFT_RESPECT_EXISTING_OMP:-0}" == "1" ]]; then
    omp="${DFT_OMP_NUM_THREADS:-${OMP_NUM_THREADS:-$default_omp}}"
  else
    omp="${DFT_OMP_NUM_THREADS:-$default_omp}"
  fi
  start_slot="${DFT_OPENMPI_ECORE_SLOT_START:-8}"
  rankfile="${DFT_RANKFILE:-/tmp/dft_openmpi_ecore_rankfile_${USER:-user}_${ranks}x${omp}}"

  export DFT_NPROCS="$ranks"
  export NPROCS="$ranks"
  export NP="$ranks"
  export QE_NPROCS="${QE_NPROCS:-$ranks}"
  export WIEN2K_NPROCS="${WIEN2K_NPROCS:-$ranks}"
  export POSTW90_MPI_NP="${POSTW90_MPI_NP:-$ranks}"

  export DFT_OMP_NUM_THREADS="$omp"
  export OMP_NUM_THREADS="$omp"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export GOTO_NUM_THREADS="${GOTO_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
  export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
  export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
  export OMP_PLACES="${OMP_PLACES:-cores}"

  : > "$rankfile"
  for ((i = 0; i < ranks; i++)); do
    slot_start="$((start_slot + i * omp))"
    slot_end="$((slot_start + omp - 1))"
    if ((omp > 1)); then
      printf 'rank %d=localhost slot=%d-%d\n' "$i" "$slot_start" "$slot_end" >> "$rankfile"
    else
      printf 'rank %d=localhost slot=%d\n' "$i" "$slot_start" >> "$rankfile"
    fi
  done

  cpuset=""
  for ((i = 0; i < ranks * omp; i++)); do
    if [[ -n "$cpuset" ]]; then
      cpuset+=","
    fi
    cpuset+="$((start_slot * 2 + i))"
  done

  export DFT_RANKFILE="$rankfile"
  if [[ "${DFT_RESPECT_EXISTING_RANKFILE:-0}" == "1" ]]; then
    export VASP_RANKFILE="${VASP_RANKFILE:-$rankfile}"
    export QE_RANKFILE="${QE_RANKFILE:-$rankfile}"
    export WANNIER_RANKFILE="${WANNIER_RANKFILE:-$rankfile}"
  else
    export VASP_RANKFILE="$rankfile"
    export QE_RANKFILE="$rankfile"
    export WANNIER_RANKFILE="$rankfile"
  fi
  export DFT_CPUSET="$cpuset"
  export VASP_CPUSET="$cpuset"

  export DFT_MPIRUN="${DFT_MPIRUN:-mpirun}"
  export DFT_MPIRUN_EXTRA_ARGS="${DFT_MPIRUN_EXTRA_ARGS:---map-by rankfile:file=$rankfile}"
  export QE_LAUNCH="${QE_LAUNCH:-$DFT_MPIRUN -np $ranks $DFT_MPIRUN_EXTRA_ARGS}"
  export DFT_VASP_LAUNCH="${DFT_VASP_LAUNCH:-$DFT_MPIRUN -np $ranks $DFT_MPIRUN_EXTRA_ARGS}"

  if [[ -z "${POSTW90_CMD:-}" ]]; then
    local postw90_candidate postw90_candidates=()
    if [[ -n "${POSTW90_BIN:-}" ]]; then
      postw90_candidates+=("$POSTW90_BIN")
    fi
    if [[ -n "${DFT_WANNIER90_MPI_ROOT:-}" ]]; then
      postw90_candidates+=("$DFT_WANNIER90_MPI_ROOT/postw90.x")
    fi
    postw90_candidates+=(
      "$HOME/software/gnu/wannier90-3.1.0-mpi/postw90.x"
      "/home/shahi/software/gnu/wannier90-3.1.0-mpi/postw90.x"
    )
    for postw90_candidate in "${postw90_candidates[@]}"; do
      if [[ -x "$postw90_candidate" ]]; then
        export POSTW90_CMD="OMP_NUM_THREADS=$omp $DFT_MPIRUN -np $ranks $DFT_MPIRUN_EXTRA_ARGS $postw90_candidate"
        break
      fi
    done
  fi
}
