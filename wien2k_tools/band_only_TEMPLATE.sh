#!/bin/bash
# Band-only re-run for ZrTe5_1Gpa PBE phase using new dense klist_band.
# Old _pbe/ save dir and old plots are NOT touched.
# Output goes to _pbe_v2/ + ZrTe5_1Gpa_pbe_v2_*.{pdf,png}.
set -euo pipefail
cd "$(dirname "$0")"

CASE=ZrTe5_1Gpa
PHASE=pbe
SAVE=${CASE}_${PHASE}            # source SCF state
V2DIR=${CASE}_${PHASE}_v2        # destination

[ -f ${CASE}.klist_band ] || { echo "ERROR: missing ${CASE}.klist_band"; exit 1; }
[ -d $SAVE ] || { echo "ERROR: missing $SAVE/"; exit 1; }

echo "[$(date '+%H:%M:%S')] === Band-only re-run: $CASE / $PHASE → $V2DIR/ ==="

# ── Restore PBE SCF state from save dir to cwd ──────────────────────────────
echo "  Restoring SCF state from $SAVE/ to cwd ..."
for ext in clmsum vsp vns in0 in1 in2 inc inm indftd3 struct scf; do
    if [ -f $SAVE/${CASE}.${ext} ]; then
        cp -p $SAVE/${CASE}.${ext} ${CASE}.${ext}
    fi
done

# Also restore the old DOS so the band+DOS plot has both panels
cp -p $SAVE/${CASE}.dos1ev   ${CASE}.dos1ev   2>/dev/null || true
cp -p $SAVE/${CASE}.dos2ev   ${CASE}.dos2ev   2>/dev/null || true
cp -p $SAVE/${CASE}.dos3ev   ${CASE}.dos3ev   2>/dev/null || true

# ── Band step ────────────────────────────────────────────────────────────────
echo "[$(date '+%H:%M:%S')] x lapw1 -p -band   (using new ${CASE}.klist_band)"
x lapw1 -p -band

echo "[$(date '+%H:%M:%S')] x lapw2 -p -band -qtl   (for element fat-bands)"
x lapw2 -p -band -qtl

echo "[$(date '+%H:%M:%S')] x spaghetti -p"
echo -e "0\n1\n" | x spaghetti -p   # answers default prompts: efermi=read from scf, plot all

# ── Plot (uses cwd state, writes ${CASE}_${PHASE}_v2_*.{pdf,png}) ───────────
echo "[$(date '+%H:%M:%S')] Plot total band+DOS (LABEL=pbe_v2)"
python3 06_plot_dos_band.py $CASE pbe_v2

echo "[$(date '+%H:%M:%S')] Plot element-projected band+DOS (LABEL=pbe_v2)"
python3 07_plot_element_projected.py $CASE pbe_v2

# ── Save new band outputs to _v2 dir ────────────────────────────────────────
echo "[$(date '+%H:%M:%S')] Saving new band outputs to $V2DIR/"
mkdir -p $V2DIR
for f in ${CASE}.spaghetti_ene ${CASE}.bands.agr ${CASE}.qtl \
         ${CASE}.outputt ${CASE}.outputst ${CASE}.output2 ${CASE}.energy \
         ${CASE}.klist_band ${CASE}.scf ${CASE}.struct; do
    [ -f $f ] && cp -p $f $V2DIR/$f
done

echo "[$(date '+%H:%M:%S')] === DONE ==="
echo ""
echo "New plots:"
ls -lh ${CASE}_pbe_v2_*.{pdf,png} 2>/dev/null
echo ""
echo "Old (untouched):"
ls -lh ${CASE}_pbe_band_dos.{pdf,png} ${CASE}_pbe_element_band_dos.{pdf,png} 2>/dev/null
