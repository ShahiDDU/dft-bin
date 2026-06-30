#!/bin/bash
# ============================================================================
# Step 8: ZrTe5 PBE / PBE+SOC Wannier workflow (wien2wannier + Wannier90).
#
# Scalar route:
#   x kgen -fbz
#   x lapw1 -p
#   init_w2w_lapw -b ...
#   x w2w -p
#   x wannier90
#
# SOC route:
#   x kgen -fbz
#   x lapw1 -p
#   x lapwso -p
#   init_w2w_lapw -b -so ...
#   x w2w -so -up -p
#   x w2w -so -dn -p
#   x wannier90 -so
#
# postw90 DOS is used for both routes.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
source ./_log_helper.sh
[ -f ./config.sh ] && source ./config.sh

CASE="${CASE:-$(detect_case)}"
ENABLE_SOC="${ENABLE_SOC:-0}"
PHASE="${PHASE:-pbe}"
SAVE_DIR="${SAVE_DIR_OVERRIDE:-${CASE}_${PHASE}_save}"
W2W_DIR="${WANN_SUBDIR:-${CASE}_${WANN_SUBDIR_SUFFIX:-pbe_w2w_nohdlo}}"
SOC_POSTPROC_SERIAL="${SOC_POSTPROC_SERIAL:-0}"
RESUME_EXISTING=0
POSTW90_CMD="${POSTW90_CMD:-}"
ensure_state_file "$CASE"
WANNIER_RUN_CMD="x wannier90"
if [ "$ENABLE_SOC" = "1" ]; then
    WANNIER_RUN_CMD="x wannier90 -so"
fi

NOTIFY="${HOME}/bin/notify_email.py"
notify_done() { [ -x "$NOTIFY" ] && python3 "$NOTIFY" "[Wannier] ${CASE} ${PHASE} — $1" "$2" || true; }

upsert_win_key() {
    local file="$1"
    local key="$2"
    local value="$3"
    python3 - "$file" "$key" "$value" <<'PY'
import pathlib
import re
import sys

path = pathlib.Path(sys.argv[1])
key = sys.argv[2]
value = sys.argv[3]
pattern = re.compile(rf"^\s*!?\s*{re.escape(key)}\s*=")
lines = path.read_text().splitlines()
matches = [i for i, line in enumerate(lines) if pattern.match(line)]
if matches:
    first = matches[0]
    lines[first] = f"{key:<18} = {value}"
    for idx in reversed(matches[1:]):
        del lines[idx]
else:
    lines.append(f"{key:<18} = {value}")
path.write_text("\n".join(lines) + "\n")
PY
}

fix_soc_spinor_projection_block() {
    local file="$1"
    [ "$ENABLE_SOC" = "1" ] || return 0
    [ -f "$file" ] || return 0
    python3 - "$file" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
lines = path.read_text().splitlines()

try:
    start = lines.index("begin projections")
    end = lines.index("end projections")
except ValueError:
    print("    No projections block found in .win; leaving file unchanged.")
    sys.exit(0)

block = lines[start + 1:end]
if len(block) % 2 != 0 or not block:
    print(f"    Projection block has {len(block)} lines; no SOC collapse applied.")
    sys.exit(0)

mid = len(block) // 2
first = block[:mid]
second = block[mid:]
if first != second:
    print("    Projection block halves differ; no SOC collapse applied.")
    sys.exit(0)

new_lines = lines[:start + 1] + first + lines[end:]
path.write_text("\n".join(new_lines) + "\n")
print(f"    Collapsed duplicated SOC projection block: {len(block)} -> {len(first)} lines.")
PY
}

ensure_outer_window_covers_num_wann() {
    local win_file="$1"
    local eig_file="$2"
    [ -f "$win_file" ] || return 0
    [ -f "$eig_file" ] || return 0
    python3 - "$win_file" "$eig_file" <<'PY'
import pathlib
import re
import sys
from collections import defaultdict

win_path = pathlib.Path(sys.argv[1])
eig_path = pathlib.Path(sys.argv[2])
lines = win_path.read_text().splitlines()

def read_key(name):
    pattern = re.compile(rf"^\s*!?\s*{re.escape(name)}\s*=\s*(.+?)\s*$")
    for line in lines:
        match = pattern.match(line)
        if match:
            return match.group(1).split("!")[0].strip()
    return None

num_wann_raw = read_key("num_wann")
lo_raw = read_key("dis_win_min")
hi_raw = read_key("dis_win_max")
if num_wann_raw is None or lo_raw is None or hi_raw is None:
    print("    Outer-window safeguard skipped (num_wann or dis_win_min/max missing).")
    sys.exit(0)

num_wann = int(float(num_wann_raw))
lo = float(lo_raw)
hi = float(hi_raw)

by_k = defaultdict(list)
with eig_path.open() as handle:
    for line in handle:
        parts = line.split()
        if len(parts) != 3:
            continue
        band = int(parts[0])
        kpt = int(parts[1])
        energy = float(parts[2])
        by_k[kpt].append((band, energy))

if not by_k:
    print("    Outer-window safeguard skipped (no eig data parsed).")
    sys.exit(0)

sorted_energies = []
for items in by_k.values():
    vals = sorted(energy for _, energy in items)
    if len(vals) < num_wann:
        print(f"    Outer-window safeguard skipped (only {len(vals)} bands for num_wann={num_wann}).")
        sys.exit(0)
    sorted_energies.append(vals)

counts = [sum(lo <= energy <= hi for energy in vals) for vals in sorted_energies]
min_count = min(counts)
if min_count >= num_wann:
    print(f"    Outer window already covers at least {num_wann} states at every k-point.")
    sys.exit(0)

need_lo = min(vals[0] for vals in sorted_energies)
need_hi = max(vals[num_wann - 1] for vals in sorted_energies)
margin = 0.05
new_lo = min(lo, need_lo - margin)
new_hi = max(hi, need_hi + margin)

def upsert(key, value):
    pattern = re.compile(rf"^\s*!?\s*{re.escape(key)}\s*=")
    for idx, line in enumerate(lines):
        if pattern.match(line):
            lines[idx] = f"{key:<18} = {value:.6f}"
            return
    lines.append(f"{key:<18} = {value:.6f}")

upsert("dis_win_min", new_lo)
upsert("dis_win_max", new_hi)
win_path.write_text("\n".join(lines) + "\n")
print(
    f"    Expanded dis_win window: [{lo:.6f}, {hi:.6f}] -> "
    f"[{new_lo:.6f}, {new_hi:.6f}] to cover >= {num_wann} states "
    f"at every k-point (previous min count {min_count})."
)
PY
}

restore_save_dir() {
    local src="$1"
    echo "==> Restoring SCF state from ${src}/ into cwd"
    for f in "${src}/${CASE}".* ; do
        [ -f "$f" ] && cp -p "$f" "${CASE}.$(basename "$f" | sed "s/^${CASE}\.//")" 2>/dev/null || true
    done
}

check_seedname_length() {
    local seed="$1"
    local maxlen="${WANN_SEEDNAME_MAXLEN:-60}"
    if [ "${#seed}" -gt "$maxlen" ]; then
        fail_step "Wannier seedname too long (${#seed} > ${maxlen}): ${seed}. Use a shorter WANN_SUBDIR basename."
    fi
}

if [ ! -d "$SAVE_DIR" ] || [ ! -f "${SAVE_DIR}/${CASE}.scf" ]; then
    echo "ERROR: ${SAVE_DIR}/ not found — run 03_scf_pbe.sh first."
    exit 1
fi
if [ -z "${WANN_PROJ// }" ]; then
    fail_step "WANN_PROJ is empty in config.sh. Set the material-specific Wannier projections before running step 8."
fi
if ! command -v init_w2w_lapw >/dev/null; then
    echo "ERROR: init_w2w_lapw not in PATH — check WIENROOT setup."
    exit 1
fi
if ! command -v wannier90 >/dev/null && ! command -v wannier90.x >/dev/null; then
    echo "WARNING: wannier90 not in PATH; relying on x wannier90 wrapper."
fi
if [ -z "$POSTW90_CMD" ]; then
    if [ -n "${POSTW90_MPI_BIN:-}" ] && [ -x "${POSTW90_MPI_BIN:-}" ] && \
       [ -n "${POSTW90_MPI_LAUNCHER:-}" ] && [ -x "${POSTW90_MPI_LAUNCHER:-}" ]; then
        POSTW90_MPI_EXTRA_ARGS="${POSTW90_MPI_EXTRA_ARGS:-${DFT_MPIRUN_EXTRA_ARGS:-}}"
        POSTW90_CMD="OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} ${POSTW90_MPI_LAUNCHER} -np ${POSTW90_MPI_NP:-${DFT_NPROCS:-4}} ${POSTW90_MPI_EXTRA_ARGS} ${POSTW90_MPI_BIN}"
    elif command -v postw90.x >/dev/null 2>&1; then
        POSTW90_CMD="$(command -v postw90.x)"
    elif command -v postw90 >/dev/null 2>&1; then
        POSTW90_CMD="$(command -v postw90)"
    elif [ -x /home/shahi/software/gnu/wannier90-3.1.0/postw90.x ]; then
        POSTW90_CMD="/home/shahi/software/gnu/wannier90-3.1.0/postw90.x"
    fi
fi
if [ -n "$POSTW90_CMD" ]; then
    echo "==> postw90 route: ${POSTW90_CMD}"
fi

if [ -d "$W2W_DIR" ] && [ -f "${W2W_DIR}/$(basename "$W2W_DIR").wout" ]; then
    if [ "${WANN_CLEAN:-0}" = "1" ]; then
        rm -rf "$W2W_DIR"
        echo "==> Removed existing ${W2W_DIR} (WANN_CLEAN=1)."
    else
        RESUME_EXISTING=1
        echo "==> ${W2W_DIR}/$(basename "$W2W_DIR").wout already exists; resuming post-processing."
    fi
fi

log_header "STEP 8 — Wannier (${PHASE})"
if [ "$RESUME_EXISTING" = "0" ]; then
    restore_save_dir "$SAVE_DIR"
    check_seedname_length "$(basename "$W2W_DIR")"

    echo "==> prepare_w2wdir ${W2W_DIR}"
    run_logged "prepare_w2wdir ${W2W_DIR}"
    [ -f .machines ] && run_logged "cp .machines ${W2W_DIR}/.machines"

    cd "$W2W_DIR"
    log_note "Now in $(pwd)"
    W2W_CASE="$(basename "$(pwd)")"
    echo "==> w2w sub-case: ${W2W_CASE}"

    if [ "${WANN_FORCE_NOHDLO:-1}" = "1" ]; then
        echo "==> Regenerating branch input with init_lapw -nodstart -nohdlo"
        INIT_LAPW_CMD="init_lapw -b -f ${W2W_CASE} -nodstart -nohdlo -vxc ${VXC} -ecut ${ECUT} -rkmax ${RKMAX} -numk ${WANN_PREP_NUMK:-$NUMK} -fermit ${FERMIT} -prec ${WANN_PREP_PREC:-$PREC}"
    else
        echo "==> Regenerating branch input with init_lapw -nodstart"
        INIT_LAPW_CMD="init_lapw -b -f ${W2W_CASE} -nodstart -vxc ${VXC} -ecut ${ECUT} -rkmax ${RKMAX} -numk ${WANN_PREP_NUMK:-$NUMK} -fermit ${FERMIT} -prec ${WANN_PREP_PREC:-$PREC}"
    fi
    run_logged "${INIT_LAPW_CMD}"

    if grep -q "CONT 2" "${W2W_CASE}.in1"; then
        echo "ERROR: ${W2W_CASE}.in1 still contains HDLO entries (CONT 2)."
        notify_done "FAIL" "HDLO removal failed in $(pwd)"
        exit 1
    fi
    save_checkpoint "${PHASE}_w2w_branch_init" "${W2W_CASE}.struct" "${W2W_CASE}.in1" "${W2W_CASE}.in2"

    if [ "$ENABLE_SOC" = "1" ] && [ -s "../${CASE}.inso" ]; then
        run_logged "cp -p ../${CASE}.inso ${W2W_CASE}.inso"
        require_nonempty "${W2W_CASE}.inso"
    fi

    echo "==> kgen -fbz (${WANN_KX}x${WANN_KY}x${WANN_KZ} full-BZ mesh)"
    log_cmd "printf '0\\n${WANN_KX} ${WANN_KY} ${WANN_KZ}\\n0\\n' | x kgen -fbz"
    printf "0\n%s %s %s\n0\n" "${WANN_KX}" "${WANN_KY}" "${WANN_KZ}" | x kgen -fbz || true
    require_nonempty "${W2W_CASE}.klist"
    NK_GOT=$(grep -cE "^[ A-Z0-9]" "${W2W_CASE}.klist" 2>/dev/null || echo 0)
    NK_EXP=$((WANN_KX * WANN_KY * WANN_KZ))
    echo "    klist k-pts: ${NK_GOT} (expected ~${NK_EXP} for FBZ)"
    save_checkpoint "${PHASE}_w2w_kmesh" "${W2W_CASE}.klist" "${W2W_CASE}.kgen"

    if [ "$ENABLE_SOC" = "1" ]; then
        if [ "$SOC_POSTPROC_SERIAL" = "1" ]; then
            run_logged "x lapw1"
            require_nonempty "${W2W_CASE}.energy" "${W2W_CASE}.vector"

            run_logged "x lapwso"
            require_nonempty "${W2W_CASE}.energyso" "${W2W_CASE}.vectorso"
        else
            run_logged "x lapw1 -p"
            require_glob_nonempty "${W2W_CASE}.energy*"
            require_glob_nonempty "${W2W_CASE}.vector*"

            run_logged "x lapwso -p"
            require_glob_nonempty "${W2W_CASE}.energyso*"
            require_glob_nonempty "${W2W_CASE}.vectorso*"
            if [ "${WANN_SOC_JOINVEC:-1}" = "1" ]; then
                echo "==> x joinvec -so"
                run_logged "x joinvec -so"
                echo "==> x joinvec -dn -so"
                run_logged "x joinvec -dn -so"
                require_nonempty "${W2W_CASE}.energyso" "${W2W_CASE}.vectorso"
                require_nonempty "${W2W_CASE}.energysodn" "${W2W_CASE}.vectorsodn"
            fi
        fi
    else
        run_logged "x lapw1 -p"
        require_glob_nonempty "${W2W_CASE}.energy*"
        require_glob_nonempty "${W2W_CASE}.vector*"
    fi
    save_checkpoint "${PHASE}_w2w_basis" "${W2W_CASE}.output1" "${W2W_CASE}.output1_"* "${W2W_CASE}.outputso" "${W2W_CASE}.outputso_"*

    echo "==> init_w2w_lapw -b ${PHASE}"
    echo "    Energy window: ${WANN_EMIN} .. ${WANN_EMAX} eV  (frozen ${WANN_DIS_FROZ_MIN} .. ${WANN_DIS_FROZ_MAX} eV)"
    echo "    Projections:   ${WANN_PROJ}"

    PROJ_FLAGS=""
    PROJ_LIST="${WANN_PROJ}"
    if [ "$ENABLE_SOC" = "1" ] && [ "${WANN_SOC_DUPLICATE_PROJECTIONS:-1}" = "1" ]; then
        echo "    SOC mode: duplicating the scalar orbital manifold in case.inwf for the final spinor WF target"
        PROJ_LIST="${WANN_PROJ} ${WANN_PROJ}"
    fi
    for proj in ${PROJ_LIST}; do
        PROJ_FLAGS="${PROJ_FLAGS} -proj ${proj}"
    done

    INIT_W2W_CMD="init_w2w_lapw -b"
    if [ "$ENABLE_SOC" = "1" ]; then
        INIT_W2W_CMD="${INIT_W2W_CMD} -so"
    fi
    INIT_W2W_CMD="${INIT_W2W_CMD} -s findbands -all ${WANN_EMIN} ${WANN_EMAX}${PROJ_FLAGS} -w90 write_hr T write_xyz T guiding_centres T"
    run_logged "${INIT_W2W_CMD}"

    if [ ! -s "${W2W_CASE}.inwf" ] || [ ! -s "${W2W_CASE}.win" ] || [ ! -s "${W2W_CASE}.nnkp" ]; then
        echo "ERROR: init_w2w_lapw did not produce inwf / win / nnkp."
        notify_done "FAIL" "init_w2w_lapw failed in $(pwd)"
        exit 1
    fi
    save_checkpoint "${PHASE}_w2w_inputs" "${W2W_CASE}.inwf" "${W2W_CASE}.win" "${W2W_CASE}.nnkp"

    for keyval in \
        "dis_win_min ${WANN_EMIN}" \
        "dis_win_max ${WANN_EMAX}" \
        "dis_froz_min ${WANN_DIS_FROZ_MIN}" \
        "dis_froz_max ${WANN_DIS_FROZ_MAX}" \
        "dis_num_iter ${WANN_DIS_NUM_ITER}" \
        "num_iter ${WANN_NUM_ITER}" \
        "conv_tol ${WANN_CONV_TOL}" \
        "guiding_centres T" \
        "write_hr T" \
        "write_xyz T"; do
        upsert_win_key "${W2W_CASE}.win" "${keyval%% *}" "${keyval#* }"
    done
    if [ "$ENABLE_SOC" = "1" ]; then
        upsert_win_key "${W2W_CASE}.win" "spinors" "true"
        fix_soc_spinor_projection_block "${W2W_CASE}.win"
    fi

    echo ""
    echo "==> case.inwf summary:"
    head -3 "${W2W_CASE}.inwf"
    NPROJ=$(awk 'NR==3 {print $2}' "${W2W_CASE}.inwf")
    echo "    Number of initial projections per channel: ${NPROJ}"
    if [ "$ENABLE_SOC" = "1" ]; then
        echo "    Final SOC spinor target after up/dn merge: $((NPROJ * 2))"
    fi

    if [ "$ENABLE_SOC" = "1" ]; then
        if [ "$SOC_POSTPROC_SERIAL" = "1" ] || [ "${WANN_SOC_JOINVEC:-1}" = "1" ]; then
            echo "==> x w2w -so -up"
            run_logged "x w2w -so -up"
            echo "==> x w2w -so -dn"
            run_logged "x w2w -so -dn"
        else
            echo "==> x w2w -so -up -p"
            run_logged "x w2w -so -up -p"
            echo "==> x w2w -so -dn -p"
            run_logged "x w2w -so -dn -p"
        fi
        for ext in mmnup mmndn amnup amndn; do
            if [ ! -s "${W2W_CASE}.${ext}" ]; then
                echo "ERROR: w2w did not produce ${W2W_CASE}.${ext}"
                notify_done "FAIL" "SOC w2w failed in $(pwd)"
                exit 1
            fi
        done
        if grep -Eq "NaN|Infinity" "${W2W_CASE}.amnup" "${W2W_CASE}.amndn"; then
            echo "ERROR: SOC AMN files contain NaN/Infinity."
            notify_done "FAIL" "Invalid SOC AMN generated in $(pwd)"
            exit 1
        fi
        save_checkpoint "${PHASE}_w2w_outputs" "${W2W_CASE}.mmnup" "${W2W_CASE}.mmndn" "${W2W_CASE}.amnup" "${W2W_CASE}.amndn"
    else
        echo "==> x w2w -p"
        run_logged "x w2w -p"
        for ext in mmn amn eig; do
            if [ ! -s "${W2W_CASE}.${ext}" ]; then
                echo "ERROR: w2w did not produce ${W2W_CASE}.${ext}"
                notify_done "FAIL" "w2w failed in $(pwd)"
                exit 1
            fi
        done
        if grep -Eq "NaN|Infinity" "${W2W_CASE}.amn"; then
            echo "ERROR: ${W2W_CASE}.amn contains NaN/Infinity after x w2w -p."
            notify_done "FAIL" "Invalid AMN generated in $(pwd)"
            exit 1
        fi
        save_checkpoint "${PHASE}_w2w_outputs" "${W2W_CASE}.mmn" "${W2W_CASE}.amn" "${W2W_CASE}.eig"
    fi

    echo "==> ${WANNIER_RUN_CMD}"
    ensure_outer_window_covers_num_wann "${W2W_CASE}.win" "${W2W_CASE}.eig"
    run_logged "${WANNIER_RUN_CMD}"
    if [ ! -s "${W2W_CASE}.wout" ]; then
        echo "ERROR: wannier90 produced no wout file."
        notify_done "FAIL" "wannier90 failed in $(pwd)"
        exit 1
    fi
    save_checkpoint "${PHASE}_wannier90" "${W2W_CASE}.wout" "${W2W_CASE}.win" "${W2W_CASE}.werr"
else
    cd "$W2W_DIR"
    log_note "Resuming in $(pwd)"
    W2W_CASE="$(basename "$(pwd)")"
    echo "==> w2w sub-case: ${W2W_CASE}"
    if [ ! -s "${W2W_CASE}.inwf" ] || [ ! -s "${W2W_CASE}.win" ] || [ ! -s "${W2W_CASE}.wout" ]; then
        echo "ERROR: resume requested but inwf/win/wout files are incomplete in ${W2W_DIR}."
        notify_done "FAIL" "Cannot resume Wannier post-processing in $(pwd)"
        exit 1
    fi
    NPROJ=$(awk 'NR==3 {print $2}' "${W2W_CASE}.inwf")
    echo "==> Reusing existing Wannier checkpoint and inputs."
fi

echo ""
echo "==> Health check (case.wout)"
AVG_SPREAD=$(awk '
    /Final State/ {f=1; n=0; s=0; next}
    f && /WF centre and spread/ {n++; s += $NF}
    f && /Sum of centres and spreads/ {f=0}
    END { if (n>0) printf "%.4f\n", s/n; else print "NA" }
' "${W2W_CASE}.wout")
echo "    Average final spread: ${AVG_SPREAD} Å²  (threshold ${WANN_MAX_AVG_SPREAD})"

IMRE=$(awk '/Imaginary\/Real|Im\/Re/ {val=$NF} END{if (val != "") print val}' "${W2W_CASE}.wout")
[ -z "${IMRE:-}" ] && IMRE="NA"
echo "    Im/Re ratio of H(R):  ${IMRE}  (threshold ${WANN_MAX_IMRE_RATIO})"

HEALTH_OK=1
if [ "$AVG_SPREAD" != "NA" ]; then
    awk -v s="$AVG_SPREAD" -v t="$WANN_MAX_AVG_SPREAD" 'BEGIN{exit !(s>t)}' && HEALTH_OK=0
fi
if [ "$IMRE" != "NA" ]; then
    awk -v r="$IMRE" -v t="$WANN_MAX_IMRE_RATIO" 'BEGIN{exit !(r>t)}' && HEALTH_OK=0
fi
if [ "$HEALTH_OK" = 0 ]; then
    echo "WARNING: Wannier health check failed. Inspect ${W2W_CASE}.wout."
    notify_done "WARN" "Wannier health check failed (spread=${AVG_SPREAD}, im/re=${IMRE})"
fi

log_header "STEP 8b — Wannier band interpolation"
if ! grep -q "^begin kpoint_path" "${W2W_CASE}.win"; then
    cat >> "${W2W_CASE}.win" <<EOF

! ── added by 08_wannier.sh: band & DOS interpolation ──────────────────────
! kpath_block built from ${CASE}.klist_band high-symmetry labels
EOF
    if [ -f ../gen_kpath_block.py ]; then
        python3 ../gen_kpath_block.py "../${CASE}.klist_band" "${W2W_CASE}.struct" \
            >> "${W2W_CASE}.win" || \
            echo "WARNING: gen_kpath_block.py failed; please add kpoint_path block manually"
    else
        echo "NOTE: gen_kpath_block.py not present — add kpoint_path block manually if needed."
    fi
fi

upsert_win_key "${W2W_CASE}.win" "bands_plot" ".true."
upsert_win_key "${W2W_CASE}.win" "bands_num_points" "100"
upsert_win_key "${W2W_CASE}.win" "bands_plot_format" "gnuplot"
if [ "$ENABLE_SOC" = "1" ]; then
    upsert_win_key "${W2W_CASE}.win" "spinors" "true"
    fix_soc_spinor_projection_block "${W2W_CASE}.win"
fi

echo "==> ${WANNIER_RUN_CMD} (re-run for band interpolation)"
ensure_outer_window_covers_num_wann "${W2W_CASE}.win" "${W2W_CASE}.eig"
run_logged "${WANNIER_RUN_CMD}"

if [ -f "${W2W_CASE}.werr" ] && grep -q "^ Error:" "${W2W_CASE}.werr"; then
    echo "ERROR: wannier90 interpolation rerun reported an error."
    notify_done "FAIL" "Wannier interpolation rerun failed in $(pwd)"
    exit 1
fi

ls -lh "${W2W_CASE}"_band.dat 2>/dev/null || echo "NOTE: band file may be named differently — check w2w dir."
if [ ! -s "${W2W_CASE}_band.dat" ]; then
    echo "ERROR: wannier90 interpolation did not produce the band data file."
    notify_done "FAIL" "Wannier band interpolation produced no band data in $(pwd)"
    exit 1
fi
save_checkpoint "${PHASE}_wannier_band" "${W2W_CASE}_band.dat" "${W2W_CASE}.wout" "${W2W_CASE}.win"

log_header "STEP 8c — Wannier DOS interpolation"
if [ -z "$POSTW90_CMD" ]; then
    echo "ERROR: postw90.x not found. DOS interpolation requires postw90.x."
    notify_done "FAIL" "postw90.x not found for DOS interpolation in $(pwd)"
    exit 1
fi

upsert_win_key "${W2W_CASE}.win" "dos" ".true."
upsert_win_key "${W2W_CASE}.win" "dos_task" "dos_plot"
upsert_win_key "${W2W_CASE}.win" "dos_kmesh" "${WANN_DOS_KMESH}"
upsert_win_key "${W2W_CASE}.win" "dos_energy_step" "0.01"
if [ "$ENABLE_SOC" = "1" ]; then
    upsert_win_key "${W2W_CASE}.win" "spinors" "true"
    fix_soc_spinor_projection_block "${W2W_CASE}.win"
fi

echo "==> ${POSTW90_CMD} ${W2W_CASE}"
run_logged "${POSTW90_CMD} ${W2W_CASE}"

ls -lh "${W2W_CASE}"-dos.dat "${W2W_CASE}"_dos.dat 2>/dev/null || echo "NOTE: DOS file may be named differently — check w2w dir."
if [ ! -s "${W2W_CASE}-dos.dat" ] && [ ! -s "${W2W_CASE}_dos.dat" ]; then
    echo "ERROR: postw90 DOS interpolation did not produce a DOS data file."
    notify_done "FAIL" "postw90 produced no DOS data in $(pwd)"
    exit 1
fi
save_checkpoint "${PHASE}_postw90_dos" "${W2W_CASE}.wpout" "${W2W_CASE}-dos.dat" "${W2W_CASE}_dos.dat"

cd ..
log_note "Wannier outputs in ${W2W_DIR}/ (${W2W_CASE}.wout, _band.dat, -dos.dat, _hr.dat)"

echo ""
echo "STEP 8 complete."
echo "  Wannier dir : ${W2W_DIR}/"
if [ "$ENABLE_SOC" = "1" ]; then
echo "  MLWFs       : ${NPROJ} per channel -> $((NPROJ * 2)) spinor WFs after merge"
else
echo "  MLWFs       : ${NPROJ}"
fi
echo "  Avg spread  : ${AVG_SPREAD} Å²"
echo "  Im/Re ratio : ${IMRE}"
echo ""
echo "Next: run 09_plot_wannier_compare.py to overlay Wannier vs WIEN2k bands+DOS"
if [ "$ENABLE_SOC" = "1" ]; then
    state_set_status "soc_wannier" "completed"
else
    state_set_status "scalar_wannier" "completed"
fi

notify_done "DONE" "Wannier step finished. ${NPROJ} MLWFs, avg spread ${AVG_SPREAD} Å², Im/Re ${IMRE}.
Next: python3 09_plot_wannier_compare.py"
