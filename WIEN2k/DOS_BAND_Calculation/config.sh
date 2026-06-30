# ============================================================================
# config.sh — numeric defaults for the phase-mode workflow.
#
# Defaults only — the activation toggles (vdW choice, relaxation, DOS, band,
# phases) are NOT set here; they are queried interactively by run_all.sh.
#
# Override any value via env var: NUMK=2000 bash run_all.sh
# ============================================================================

if [ -f /home/shahi/bin/dft_tools/core_affinity.sh ]; then
    source /home/shahi/bin/dft_tools/core_affinity.sh
    dft_configure_core_affinity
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

# ── init_lapw  (Step 1) ─────────────────────────────────────────────────────
VXC="${VXC:-13}"             # 13 = PBE
ECUT="${ECUT:--6.0}"         # core/valence separation (Ry)
RKMAX="${RKMAX:-8.0}"        # basis size (RKmax)
NUMK="${NUMK:-1000}"         # SCF k-points in full BZ
FERMIT="${FERMIT:-0.0037}"   # Fermi-Dirac smearing (Ry)
PREC="${PREC:-2}"            # 1 = normal, 2 = high (HDLOs)

# ── Phase A: pre-relaxation PBE SCF (relax mode only) ───────────────────────
PRE_EC="${PRE_EC:-0.0001}"
PRE_CC="${PRE_CC:-0.001}"
PRE_ITER="${PRE_ITER:-60}"

# ── PBE atomic relaxation MSR1a (only if USE_RELAX=1) ───────────────────────
RELAX_FC="${RELAX_FC:-1.0}"      # force convergence (mRy/bohr)
RELAX_EC="${RELAX_EC:-0.0001}"
RELAX_CC="${RELAX_CC:-0.001}"
RELAX_ITER="${RELAX_ITER:-400}"

# ── Phase: PBE SCF (production) ─────────────────────────────────────────────
PBE_EC="${PBE_EC:-0.0001}"
PBE_CC="${PBE_CC:-0.001}"
PBE_ITER="${PBE_ITER:-80}"

# ── Phase: PBE+SOC SCF ──────────────────────────────────────────────────────
SOC_EC="${SOC_EC:-0.0001}"
SOC_CC="${SOC_CC:-0.0005}"
SOC_ITER="${SOC_ITER:-80}"

# ── Phase: any MBJ SCF (with or without SOC) ────────────────────────────────
MBJ_EC="${MBJ_EC:-0.0001}"       # MBJ rarely converges to <1e-5 in practice
MBJ_CC="${MBJ_CC:-0.0005}"
MBJ_ITER="${MBJ_ITER:-200}"

# ── DOS calculation ─────────────────────────────────────────────────────────
DOS_NUMK="${DOS_NUMK:-20000}"    # dense k-mesh for tetrahedron
DOS_KSHIFT="${DOS_KSHIFT:-1}"

# ── Plot ────────────────────────────────────────────────────────────────────
PLOT_EMIN="${PLOT_EMIN:--4.0}"   # eV vs EF
PLOT_EMAX="${PLOT_EMAX:-3.0}"
