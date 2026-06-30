#!/bin/bash
# run_band_only.sh — execute band-only re-run inside a self-contained subfolder.
# Subfolder name MUST equal case name (i.e., basename of cwd = WIEN2k case name).
#
# Usage:
#   cd /path/to/SUBFOLDER
#   bash run_band_only.sh PHASE_KIND
#
# PHASE_KIND ∈ { pbe | pbe_soc | pbe_mbj | pbe_mbj_soc }
#
# Steps:
#   1. x lapw1 -p -band
#   2. (if SOC) x lapwso -p
#   3. x lapw2 -p -band -qtl [-so]
#   4. x spaghetti -p [-so]
#   5. python3 06_plot_dos_band.py CASE band_v2     (if 06 script + dos1ev present)
#   6. python3 07_plot_element_projected.py CASE band_v2

set -euo pipefail
cd "$(dirname "$0")"

KIND="${1:?usage: run_band_only.sh <pbe|pbe_soc|pbe_mbj|pbe_mbj_soc>}"
CASE=$(basename "$(pwd)")

echo "[$(date '+%H:%M:%S')] === Band-only run: $CASE  (phase=$KIND) ==="

case "$KIND" in
    pbe|pbe_mbj)
        SOC=0; SOC_FLAG=""; SO_OPT="" ;;
    pbe_soc|pbe_mbj_soc)
        SOC=1; SOC_FLAG="-so"; SO_OPT="-so" ;;
esac

# Pre-clean any stale per-process files from earlier failed runs
rm -f ${CASE}.energy ${CASE}.energy_* ${CASE}.vector ${CASE}.vector_* \
      ${CASE}.output1 ${CASE}.output1_* ${CASE}.klist_band_[1-9] \
      ${CASE}.spaghetti_ene ${CASE}.bands.agr ${CASE}.qtl ${CASE}.outputt ${CASE}.outputst \
      ${CASE}.output2 ${CASE}.output2_* 2>/dev/null

# 1. lapw1 -band
echo "[$(date '+%H:%M:%S')] x lapw1 -p -band"
x lapw1 -p -band

# 2. lapwso (if SOC)
if [ "$SOC" = "1" ]; then
    echo "[$(date '+%H:%M:%S')] x lapwso -p"
    x lapwso -p
fi

# 3. lapw2 -band -qtl
echo "[$(date '+%H:%M:%S')] x lapw2 -p -band -qtl ${SOC_FLAG}"
x lapw2 -p -band -qtl ${SOC_FLAG}

# 4. spaghetti — needs case.insp with proper EF. If insp is missing or has
#    placeholder x.xxxx, generate template once then sed-fix EF, then re-run.
EF=$(grep ":FER" ${CASE}.scf | tail -1 | awk -F'=' '{print $2}' | awk '{print $1}')
if [ -z "$EF" ]; then echo "WARN: could not extract EF from ${CASE}.scf"; EF="0.4"; fi
if [ ! -f "${CASE}.insp" ] || grep -q "x.xxxx" "${CASE}.insp"; then
    # First pass: trigger insp template generation (will abort with "edit this file")
    echo -e "0\n1\n" | x spaghetti -p ${SO_OPT} 2>&1 | tail -3 || true
    # Now sed-fix EF inline
    sed -i "s/x\.xxxx/${EF}/" "${CASE}.insp"
fi
echo "[$(date '+%H:%M:%S')] x spaghetti -p ${SO_OPT}  (EF=${EF} Ry)"
echo -e "0\n1\n" | x spaghetti -p ${SO_OPT}

[ -f "${CASE}.spaghetti_ene" ] || { echo "ERROR: ${CASE}.spaghetti_ene not generated"; exit 1; }

NK=$(awk '/bandindex/{c++; if(c==2)exit; next} c==1 && NF>=5{n++} END{print n}' ${CASE}.spaghetti_ene)
NB=$(grep -c "^bandindex" ${CASE}.spaghetti_ene)
echo "  → spaghetti_ene: ${NB} bands × ${NK} k-pts"

# 5. plot total band+DOS (label = "v2" so output filename becomes CASE_v2_band_dos.{pdf,png})
if [ -f "06_plot_dos_band.py" ] && [ -f "${CASE}.dos1ev" ]; then
    python3 06_plot_dos_band.py ${CASE} v2 || echo "  (plot 1 skipped due to error)"
fi

# 6. plot element-projected
if [ -f "07_plot_element_projected.py" ]; then
    python3 07_plot_element_projected.py ${CASE} v2 || echo "  (plot 2 skipped due to error)"
fi

echo "[$(date '+%H:%M:%S')] === DONE: $CASE / $KIND ==="
