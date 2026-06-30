#!/bin/bash
# ============================================================================
# Step 4: WIEN2k DOS + band structure reference for scalar and SOC runs.
#
# Scalar:
#   DOS  -> lapw1, lapw2 -qtl, tetra
#   band -> lapw1 -band, lapw2 -band -qtl, spaghetti
#
# SOC:
#   DOS  -> lapw1, lapwso, lapw2 -qtl -so, tetra -so
#   band -> lapw1 -band, lapwso -band, lapw2 -band -qtl -so, spaghetti -so
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(detect_case)}"
ENABLE_SOC="${ENABLE_SOC:-0}"
PHASE="${PHASE:-pbe}"
SAVE_DIR="${SAVE_DIR_OVERRIDE:-${CASE}_${PHASE}_save}"
SOC_POSTPROC_SERIAL="${SOC_POSTPROC_SERIAL:-1}"
ensure_state_file "$CASE"

if [ ! -f "${CASE}.scf" ] && [ ! -d "$SAVE_DIR" ]; then
    echo "ERROR: no SCF found. Run 03_scf_pbe.sh first."
    exit 1
fi
if [ ! -f "${CASE}.klist_band" ]; then
    echo "ERROR: ${CASE}.klist_band missing. User must provide this k-path."
    exit 1
fi

restore_save_dir() {
    local src="$1"
    echo "==> Restoring SCF state from ${src}/ into cwd"
    for f in "${src}/${CASE}".* ; do
        [ -f "$f" ] && cp -p "$f" "${CASE}.$(basename "$f" | sed "s/^${CASE}\.//")" 2>/dev/null || true
    done
}

if [ ! -f "${CASE}.clmsum" ] && [ -d "$SAVE_DIR" ]; then
    restore_save_dir "$SAVE_DIR"
fi

log_header "STEP 4a — DOS (${PHASE}; ${DOS_NUMK} k-pts, tetrahedron)"

[ -f "${CASE}.klist_scf" ] || run_logged "cp ${CASE}.klist ${CASE}.klist_scf"
[ -f "${CASE}.kgen_scf"  ] || run_logged "cp ${CASE}.kgen ${CASE}.kgen_scf"

log_cmd "printf '${DOS_NUMK}\\n${DOS_KSHIFT}\\n' | x kgen"
printf "%s\n%s\n" "${DOS_NUMK}" "${DOS_KSHIFT}" | x kgen
require_nonempty "${CASE}.klist" "${CASE}.kgen"
save_checkpoint "${PHASE}_dos_kmesh" "${CASE}.klist" "${CASE}.kgen"

if [ "$ENABLE_SOC" = "1" ]; then
    if [ "$SOC_POSTPROC_SERIAL" = "1" ]; then
        run_logged "x lapw1"
        require_nonempty "${CASE}.energy" "${CASE}.vector"
        save_checkpoint "${PHASE}_dos_lapw1" "${CASE}.energy" "${CASE}.vector" "${CASE}.output1"

        run_logged "x lapwso"
        require_nonempty "${CASE}.energyso" "${CASE}.vectorso"
        save_checkpoint "${PHASE}_dos_lapwso" "${CASE}.energyso" "${CASE}.vectorso" "${CASE}.outputso"

        run_logged "x lapw2 -qtl -so"
    else
        run_logged "x lapw1 -p"
        require_glob_nonempty "${CASE}.energy*"
        require_glob_nonempty "${CASE}.vector*"
        save_checkpoint "${PHASE}_dos_lapw1" "${CASE}.output1"

        run_logged "x lapwso -p"
        require_glob_nonempty "${CASE}.energyso*"
        require_glob_nonempty "${CASE}.vectorso*"
        save_checkpoint "${PHASE}_dos_lapwso" "${CASE}.outputso" "${CASE}.outputso_"*

        run_logged "x lapw2 -p -qtl -so"
    fi
else
    run_logged "x lapw1 -p"
    require_glob_nonempty "${CASE}.energy*"
    require_glob_nonempty "${CASE}.vector*"
    save_checkpoint "${PHASE}_dos_lapw1" "${CASE}.output1" "${CASE}.output1_"*
    run_logged "x lapw2 -p -qtl"
fi
save_checkpoint "${PHASE}_dos_lapw2" "${CASE}.qtl" "${CASE}.output2" "${CASE}.output2_"*

if [ -f ./gen_case_int.py ]; then
    run_logged "python3 ./gen_case_int.py ${CASE}"
fi

if [ "$ENABLE_SOC" = "1" ]; then
    run_logged "x tetra -so"
    [ -s "${CASE}.dos1ev" ] || run_logged "x tetra -so"
else
    run_logged "x tetra"
    [ -s "${CASE}.dos1ev" ] || run_logged "x tetra"
fi
require_nonempty "${CASE}.dos1ev"
save_checkpoint "${PHASE}_dos_done" "${CASE}.dos1ev" "${CASE}.int" "${CASE}.qtl" "${CASE}.dos_legend.txt"

run_logged "cp ${CASE}.klist_scf ${CASE}.klist"
run_logged "cp ${CASE}.kgen_scf ${CASE}.kgen"

log_header "STEP 4b — Band structure (${PHASE}; user-provided klist_band)"

[ -f "${CASE}.klist_scf" ] || run_logged "cp ${CASE}.klist ${CASE}.klist_scf"
run_logged "cp ${CASE}.klist_band ${CASE}.klist"

run_logged "rm -f ${CASE}.klist_[1-9]* ${CASE}.klist_band_[1-9]* 2>/dev/null || true"
run_logged "rm -f ${CASE}.energy ${CASE}.energy_[1-9]* 2>/dev/null || true"
run_logged "rm -f ${CASE}.output1 ${CASE}.output1_[1-9]* 2>/dev/null || true"
run_logged "rm -f ${CASE}.spaghetti_ene ${CASE}.spaghetti_ps ${CASE}.bands.agr ${CASE}.qtl 2>/dev/null || true"

if [ "$ENABLE_SOC" = "1" ]; then
    if [ "$SOC_POSTPROC_SERIAL" = "1" ]; then
        run_logged "x lapw1 -band"
        require_nonempty "${CASE}.energy" "${CASE}.vector"

        run_logged "x lapwso -band"
        require_nonempty "${CASE}.energyso" "${CASE}.vectorso"

        run_logged "x lapw2 -qtl -band -so"
    else
        run_logged "x lapw1 -p -band"
        require_glob_nonempty "${CASE}.energy*"
        require_glob_nonempty "${CASE}.vector*"

        run_logged "x lapwso -band -p"
        require_glob_nonempty "${CASE}.energyso*"
        require_glob_nonempty "${CASE}.vectorso*"

        run_logged "x lapw2 -p -qtl -band -so"
    fi
else
    run_logged "x lapw1 -p -band"
    require_glob_nonempty "${CASE}.energy*"
    require_glob_nonempty "${CASE}.vector*"
    run_logged "x lapw2 -p -qtl -band"
fi

EF=$(grep "EF=" "${CASE}.in1" 2>/dev/null | head -1 | sed 's/.*EF=//;s/ .*//' | cut -c1-15)
[ -z "$EF" ] && EF=$(grep ":FER" "${CASE}.scf" | tail -1 | awk '{print $NF}')
cat > "${CASE}.insp" <<EOF
### Figure configuration
 5.0   3.0
10.0  15.0   3.0
 1.0   4
 1.0   1    1
 1.1   2    4
### Data configuration
${PLOT_EMIN:--4.0}   ${PLOT_EMAX:-3.0}  2
1      ${EF}
1   999
0      1    0.2
EOF

if [ "$ENABLE_SOC" = "1" ]; then
    if [ "$SOC_POSTPROC_SERIAL" = "1" ]; then
        run_logged "x spaghetti -so"
    else
        run_logged "x spaghetti -so -p"
    fi
else
    run_logged "x spaghetti -p"
fi
require_nonempty "${CASE}.spaghetti_ene"
save_checkpoint "${PHASE}_band_done" "${CASE}.spaghetti_ene" "${CASE}.spaghetti_ps" "${CASE}.bands.agr" "${CASE}.insp"

KEXP=$(grep -cE "^[A-Z ]" "${CASE}.klist_band" || echo 0)
KGOT=$(awk '/^ *bandindex:[[:space:]]*1$/{f=1;n=0;next} /^ *bandindex:/{f=0} f && NF==5{n++} END{print n}' "${CASE}.spaghetti_ene" 2>/dev/null || echo 0)
if [ "$KGOT" -ne "$KEXP" ]; then
    echo "WARNING: spaghetti k-pt count mismatch (klist=${KEXP}, spaghetti=${KGOT})."
fi

run_logged "cp ${CASE}.klist_scf ${CASE}.klist"
log_note "Band file: $(ls -lh "${CASE}.spaghetti_ene" 2>/dev/null | awk '{print $5}')  ${KGOT} k-pts"

log_header "STEP 4c — Publication plot"
run_logged "python3 06_plot_dos_band.py ${CASE} ${PHASE}"
require_nonempty "${CASE}_${PHASE}_band_dos.pdf" "${CASE}_${PHASE}_band_dos.png"
save_checkpoint "${PHASE}_band_plot" "${CASE}_${PHASE}_band_dos.pdf" "${CASE}_${PHASE}_band_dos.png"

mkdir -p "$SAVE_DIR"
for f in "${CASE}".dos*ev \
         "${CASE}.qtl" "${CASE}.int" "${CASE}.dos_legend.txt" \
         "${CASE}.spaghetti_ene" "${CASE}.spaghetti_ps" "${CASE}.bands.agr" \
         "${CASE}.klist_band" "${CASE}.klist_scf" "${CASE}.kgen_scf" \
         "${CASE}.insp" "${CASE}.outputt" "${CASE}.inso" \
         "${CASE}.energy" "${CASE}.output1" \
         "${CASE}_${PHASE}_band_dos.pdf" "${CASE}_${PHASE}_band_dos.png"; do
    [ -f "$f" ] && cp -p "$f" "${SAVE_DIR}/" 2>/dev/null || true
done

echo ""
echo "STEP 4 complete -> ${SAVE_DIR}/ + ${CASE}_${PHASE}_band_dos.{pdf,png}"
if [ "$ENABLE_SOC" = "1" ]; then
    state_set_status "soc_dos_band" "completed"
else
    state_set_status "scalar_dos_band" "completed"
fi
