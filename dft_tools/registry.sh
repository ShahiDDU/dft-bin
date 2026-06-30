#!/usr/bin/env bash

if [[ -n "${DFT_REGISTRY_SH_LOADED:-}" ]]; then
  return 0
fi
DFT_REGISTRY_SH_LOADED=1

DFT_BIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DFT_PYTHON="${PYTHON:-python3}"

DFT_QE_ENV="${DFT_QE_ENV:-qe-env}"
DFT_VASP_ENV="${DFT_VASP_ENV:-vaspkit}"
DFT_WIEN_ENV="${DFT_WIEN_ENV:-btp2}"
DFT_BTP2_ENV="${DFT_BTP2_ENV:-btp2-src}"
DFT_WIEN_BTP2_ENV="${DFT_WIEN_BTP2_ENV:-$DFT_BTP2_ENV}"
DFT_PHONOPY_ENV="${DFT_PHONOPY_ENV:-phonopy}"
DFT_PHONO3PY_ENV="${DFT_PHONO3PY_ENV:-phono3py}"
DFT_AMSET_ENV="${DFT_AMSET_ENV:-amset}"

declare -Ag DFT_TOOL_PATHS=()
declare -Ag DFT_TOOL_GROUPS=()
declare -Ag DFT_TOOL_ENVS=()
declare -Ag DFT_TOOL_DESCRIPTIONS=()
declare -Ag DFT_GROUP_LABELS=()
declare -Ag DFT_GROUP_ENVS=()
declare -Ag DFT_GROUP_TOOL_LISTS=()

dft_register_tool() {
  local key="$1"
  local group="$2"
  local env_name="$3"
  local rel_path="$4"
  local description="$5"

  DFT_TOOL_PATHS["$key"]="$DFT_BIN_DIR/$rel_path"
  DFT_TOOL_GROUPS["$key"]="$group"
  DFT_TOOL_ENVS["$key"]="$env_name"
  DFT_TOOL_DESCRIPTIONS["$key"]="$description"
}

dft_init_registry() {
  DFT_GROUP_LABELS[qe]="Quantum Espresso"
  DFT_GROUP_LABELS[vasp]="VASP"
  DFT_GROUP_LABELS[wien2k]="WIEN2k"
  DFT_GROUP_LABELS[shared]="Shared"

  DFT_GROUP_ENVS[qe]="$DFT_QE_ENV"
  DFT_GROUP_ENVS[vasp]="$DFT_VASP_ENV"
  DFT_GROUP_ENVS[wien2k]="$DFT_WIEN_ENV"
  DFT_GROUP_ENVS[shared]=""

  dft_register_tool "qe" "qe" "" "QE/QE_Menu.py" "Unified general QE menu: input builder, relax input generator, updater, runner, convergence, extraction, fat bands, optimization, VCA, effective mass, plotting, GUI, LDOS, SCF/k-mesh, PWgui"
  dft_register_tool "qe_input_workflow" "qe" "$DFT_QE_ENV" "QE/QE.py" "Build QE relax/vc-relax, SCF, DOS/PDOS, and band inputs with QE doc explorer"
  dft_register_tool "qe_relax_input_generator" "qe" "$DFT_QE_ENV" "WIEN2k/opt.py" "Generate QE relax/vc-relax pw.x input from a geometry/template file"
  dft_register_tool "qe_up" "qe" "$DFT_QE_ENV" "QE/QE_up.py" "QE upgraded workflow"
  dft_register_tool "run_qe" "qe" "$DFT_QE_ENV" "QE/RUN_QE.py" "Run QE calculations"
  dft_register_tool "convergence_test_qe" "qe" "$DFT_QE_ENV" "QE/convergence_qe.py" "QE convergence testing"
  dft_register_tool "extract_qe" "qe" "$DFT_QE_ENV" "QE/extract_qe.py" "Extract QE results"
  dft_register_tool "fatband" "qe" "$DFT_QE_ENV" "QE/fatband/fatband.py" "QE fatband analysis"
  dft_register_tool "QE_Wannier" "qe" "" "QE/Wannier_Menu.py" "Unified QE Wannier menu: driver, single-folder helper, pressure workflow"
  dft_register_tool "qe_wannier_driver" "qe" "$DFT_QE_ENV" "QE/Wannier/qe_wannier.py" "Interactive QE+Wannier90 workflow (setup, run, plot, pressure-sweep)"
  dft_register_tool "wannier" "qe" "$DFT_QE_ENV" "QE/Wannier/wannier_qe_single.py" "Wannier90 single-folder helper (legacy alias under QE_Wannier)"
  dft_register_tool "optimize_qe" "qe" "$DFT_QE_ENV" "QE/optimize/optimize_qe.py" "QE optimization helper"
  dft_register_tool "vca" "qe" "$DFT_QE_ENV" "QE/VCA/VCA.py" "Virtual crystal approximation"
  dft_register_tool "effmass" "qe" "$DFT_QE_ENV" "QE/effmass.py" "Effective mass analysis"
  dft_register_tool "plot_qe" "qe" "$DFT_QE_ENV" "QE/plot/plot.py" "QE plotting tools"
  dft_register_tool "qe_gui" "qe" "$DFT_QE_ENV" "QE/qe_nanolabo_gui.py" "QE GUI"
  dft_register_tool "pwgui" "qe" "" "QE/pwgui.sh" "Launch QE 7.5 PWgui input-builder GUI"
  dft_register_tool "ldos" "qe" "$DFT_QE_ENV" "LDOS.py" "QE LDOS and PDOS workflow"
  dft_register_tool "scf_qe" "qe" "$DFT_QE_ENV" "scf.py" "QE SCF and k-mesh helper"
  dft_register_tool "QE_BoltzTraP2" "qe" "" "QE/BoltzTraP2.py" "Unified QE BoltzTraP2 menu: calculate, .btj plot, doping plot, trace plot"
  dft_register_tool "qe_btp2_calculate" "qe" "$DFT_BTP2_ENV" "bpt2/btp2_calculate_generic_interactive.py" "Generic BoltzTraP2 interpolate/integrate/dope runner for completed QE outputs"
  dft_register_tool "qe_btp2_btj_plot" "qe" "$DFT_BTP2_ENV" "bpt2/btp2_native_plot_interactive.py" "Interactive native-style BoltzTraP2 plots from integrated .btj files"
  dft_register_tool "qe_btp2_doping_plot" "qe" "$DFT_BTP2_ENV" "bpt2/plot_doping_only_interactive.py" "BoltzTraP2 doping plots from existing .dope.trace outputs"
  dft_register_tool "qe_btp2_trace_plot" "qe" "$DFT_BTP2_ENV" "bpt2/plot_onsager_interactive.py" "BoltzTraP2 Onsager/transport plots from existing .trace outputs"

  dft_register_tool "vasp" "vasp" "" "VASP/VASP_Menu.py" "Unified general VASP menu: INCAR/workflow builder, INCAR merge, convergence, extraction, plotting, optimization, GUI, VASPKIT, pressure workflows"
  dft_register_tool "vasp_workflow_manager" "vasp" "$DFT_VASP_ENV" "VASP/VASP.py" "Build INCARs and bulk/slab SCF, DOS, band workflows; includes VASP tag explorer"
  dft_register_tool "merge" "vasp" "$DFT_VASP_ENV" "VASP/merge.py" "Create a new INCAR by merging INCAR.VASPKIT formatting with INCAR.VASP tag values"
  dft_register_tool "convergence_test_vasp" "vasp" "$DFT_VASP_ENV" "VASP/convergence_vasp.py" "Set up/run ENCUT and k-mesh SCF convergence sweeps with CSV and PNG summaries"
  dft_register_tool "extract_vasp" "vasp" "$DFT_VASP_ENV" "VASP/extract_vasp.py" "Parse OUTCAR, OSZICAR, or vasprun.xml for SCF energy, Fermi level, bands, and gap estimate"
  dft_register_tool "vasp_plot_menu" "vasp" "$DFT_VASP_ENV" "VASP/Plot/vasp_plot_menu.py" "Launch VASP plotting scripts from the current calculation folder"
  dft_register_tool "optimize_vasp" "vasp" "$DFT_VASP_ENV" "VASP/optimize_computer/optimize.py" "Launch VASP CPU, MPI, OpenMP, and runtime optimization helper scripts"
  dft_register_tool "vasp_gui" "vasp" "$DFT_VASP_ENV" "VASP/vasp_gui.py" "Desktop GUI for preparing, checking, and running local VASP workflow steps"
  dft_register_tool "vaspkit" "vasp" "$DFT_VASP_ENV" "VASP/run_vaspkit.sh" "Run VASPKIT in a target folder for POSCAR, POTCAR, KPOINTS, KPATH, or analysis tasks"
  dft_register_tool "vasp_bulk_pressure" "vasp" "$DFT_VASP_ENV" "VASP/setup_bulk_pressure_mbj_soc.sh" "Generate skip-safe pressure-series PBE, SOC, mBJ, DOS, band, and Wannier workflows"
  dft_register_tool "vasp_defect_workflow" "vasp" "$DFT_VASP_ENV" "VASP/vasp_defect_workflow.py" "Prepare/run skip-safe VASP defect workflows: non-SOC relax, SOC SCF, DOS, band, and transport eigenvalues"
  dft_register_tool "vasp_relax_dashboard" "vasp" "$DFT_VASP_ENV" "VASP/vasp_relax_dashboard.sh" "Launch a live VASP relaxation dashboard and write cell evolution snapshots"
  dft_register_tool "VASP_Wannier" "vasp" "" "VASP/Wannier_Menu.py" "Unified VASP Wannier menu: run, plot, topology/WCC, pressure workflow"
  dft_register_tool "vasp_wannier_run" "vasp" "$DFT_VASP_ENV" "VASP/Wannier/wannier_vasp.py" "Interactive VASP+Wannier90 workflow (setup, run, plot)"
  dft_register_tool "VASP_Wannier_Plot" "vasp" "$DFT_VASP_ENV" "VASP/Wannier/plot_wannier.py" "Wannier90 DOS/band/fat-band/overlay plot menu"
  dft_register_tool "VASP_Topology" "vasp" "$DFT_VASP_ENV" "VASP/Topology/topology_vasp.py" "Topology workflow: TRIM-NSCF, IrRep Z2/z4, WannierTools WCC+surface, postw90 AHC (each step has skip option, additive to VASP_Wannier)"
  dft_register_tool "Thermal_conductivity" "vasp" "" "VASP/Thermal_conductivity.py" "Unified VASP thermal conductivity menu: phonopy, phono3py backend, stepwise phono3py"
  dft_register_tool "vasp_phonopy_setup" "vasp" "$DFT_PHONOPY_ENV" "VASP/phonopy_vasp_setup.py" "Set up and optionally launch skip-safe VASP harmonic phonopy displacement workflows"
  dft_register_tool "vasp_thermal_conductivity" "vasp" "$DFT_PHONO3PY_ENV" "VASP/thermal_conductivity_vasp.py" "General staged VASP phono3py/ShengBTE lattice thermal conductivity workflow"
  dft_register_tool "Thermal_conductivity_phono3py" "vasp" "$DFT_PHONO3PY_ENV" "VASP/Thermal_conductivity_phono3py.py" "Interactive step-by-step VASP phono3py thermal conductivity workflow"
  dft_register_tool "VASP_BoltzTraP2" "vasp" "" "VASP/BoltzTraP2.py" "Unified VASP BoltzTraP2 menu: calculate, .btj plot, doping plot, trace plot"
  dft_register_tool "vasp_btp2_calculate" "vasp" "$DFT_BTP2_ENV" "bpt2/btp2_calculate_generic_interactive.py" "Generic BoltzTraP2 interpolate/integrate/dope runner for completed VASP outputs"
  dft_register_tool "vasp_btp2_btj_plot" "vasp" "$DFT_BTP2_ENV" "bpt2/btp2_native_plot_interactive.py" "Interactive native-style BoltzTraP2 plots from integrated .btj files"
  dft_register_tool "vasp_btp2_doping_plot" "vasp" "$DFT_BTP2_ENV" "bpt2/plot_doping_only_interactive.py" "BoltzTraP2 doping plots from existing .dope.trace outputs"
  dft_register_tool "vasp_btp2_trace_plot" "vasp" "$DFT_BTP2_ENV" "bpt2/plot_onsager_interactive.py" "BoltzTraP2 Onsager/transport plots from existing .trace outputs"
  dft_register_tool "VASP_AMSET" "vasp" "$DFT_AMSET_ENV" "VASP/AMSET.py" "Unified VASP AMSET menu: full-scattering setup, wavefunction extraction, AMSET run, plotting, deformation, POP frequency"

  dft_register_tool "wien2k" "wien2k" "" "WIEN2k/WIEN2k_Menu.py" "Unified general WIEN2k menu: case.struct builder, relax-input helper, phase DOS/band workflow"
  dft_register_tool "wien2k_structure_builder" "wien2k" "$DFT_WIEN_ENV" "wien2k.py" "Create WIEN2k case directory and generate case.struct from CIF via cif2struct"
  dft_register_tool "opt" "wien2k" "$DFT_WIEN_ENV" "WIEN2k/opt.py" "Generate QE relax/vc-relax pw.x input from a geometry/template file"
  dft_register_tool "struct" "wien2k" "$DFT_WIEN_ENV" "WIEN2k/Struct.py" "Create WIEN2k case directory and generate case.struct from CIF via cif2struct"
  dft_register_tool "dos_band_nonmagnetic" "wien2k" "$DFT_WIEN_ENV" "WIEN2k/DOS_BAND_Calculation/run_all.sh" "Run WIEN2k phase workflow for PBE, SOC, mBJ, DOS, and band calculations"
  dft_register_tool "WIEN2k_Wannier" "wien2k" "" "WIEN2k/Wannier.py" "Unified WIEN2k Wannier menu: stepwise scalar/SOC DOS-band-Wannier"
  dft_register_tool "wien2k_stepwise_wannier" "wien2k" "$DFT_WIEN_ENV" "WIEN2k/STEPWISE_DOS_BAND_WANNIER/install_workflow.sh" "Install stepwise WIEN2k scalar/SOC DOS-band-Wannier workflow into a case folder"
  dft_register_tool "WIEN2k_BoltzTraP2" "wien2k" "" "WIEN2k/BoltzTraP2.py" "Unified WIEN2k BoltzTraP2 menu: calculate, .btj plot, doping plot, trace plot"
  dft_register_tool "wien2k_btp2_calculate" "wien2k" "$DFT_WIEN_BTP2_ENV" "WIEN2k/btp2_calculate_interactive.py" "Interactive WIEN2k BoltzTraP2 calculation runner for .bt2, .trace, and .dope.trace"
  dft_register_tool "wien2k_btp2_btj_plot" "wien2k" "$DFT_WIEN_BTP2_ENV" "WIEN2k/btp2_native_plot_interactive.py" "Interactive native-style BoltzTraP2 plots from integrated .btj files"
  dft_register_tool "wien2k_btp2_doping_plot" "wien2k" "$DFT_WIEN_BTP2_ENV" "bpt2/plot_doping_only_interactive.py" "BoltzTraP2 doping plots from existing .dope.trace outputs"
  dft_register_tool "wien2k_btp2_trace_plot" "wien2k" "$DFT_WIEN_BTP2_ENV" "bpt2/plot_onsager_interactive.py" "BoltzTraP2 Onsager/transport plots from existing .trace outputs"

  dft_register_tool "DFT_Tools" "shared" "" "dft_tools/Shared_Menu.py" "Unified shared tools menu: BoltzTraP2 helper, transport plotting, Plotly browser app, email notifications"
  dft_register_tool "bpt2" "shared" "$DFT_BTP2_ENV" "bpt2/bpt2.py" "Create BoltzTraP2 config/scripts and postprocess transport outputs for VASP, QE, or WIEN2k"
  dft_register_tool "bpt2_plot_gnu" "shared" "$DFT_BTP2_ENV" "bpt2/bpt2_plot_gnu.py" "Plot BoltzTraP2 postprocessed .dat tables with matplotlib or export gnuplot scripts"
  dft_register_tool "bpt2_plot_plotly" "shared" "$DFT_BTP2_ENV" "bpt2/bpt2_plot_plotly.py" "Open Streamlit/Plotly browser app for interactive BoltzTraP2 transport plots"
  dft_register_tool "notify_test" "shared" "" "dft_tools/notify.sh" "Configure or test DFT email notifications and SMTP helper"

  dft_register_tool "qe_bulk_pressure" "qe" "$DFT_QE_ENV" "QE/Wannier/wannier_qe_pressure.py" "Generate QE pressure DOS/band/Wannier workflow (legacy alias for QE_Wannier menu 5)"

  DFT_GROUP_TOOL_LISTS[qe]="qe QE_Wannier QE_BoltzTraP2"
  DFT_GROUP_TOOL_LISTS[vasp]="vasp VASP_Wannier Thermal_conductivity VASP_BoltzTraP2 VASP_AMSET vasp_relax_dashboard"
  DFT_GROUP_TOOL_LISTS[wien2k]="wien2k WIEN2k_Wannier WIEN2k_BoltzTraP2"
  DFT_GROUP_TOOL_LISTS[shared]="DFT_Tools"
}

dft_init_registry

dft_has_tool() {
  [[ -n "${DFT_TOOL_PATHS[$1]:-}" ]]
}

dft_tool_path() {
  printf '%s\n' "${DFT_TOOL_PATHS[$1]:-}"
}

dft_tool_env() {
  printf '%s\n' "${DFT_TOOL_ENVS[$1]:-}"
}

dft_group_label() {
  printf '%s\n' "${DFT_GROUP_LABELS[$1]:-$1}"
}

dft_group_tools() {
  printf '%s\n' "${DFT_GROUP_TOOL_LISTS[$1]:-}"
}

dft_list_groups() {
  printf '%s\n' qe vasp wien2k shared
}
