# ============================================================================
# Logging + workflow-state helper for the stepwise WIEN2k DOS/band/Wannier
# workflow installed into a calculation folder.
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGFILE="${LOGFILE:-$SCRIPT_DIR/COMMANDS_LOG.md}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$SCRIPT_DIR/.workflow_checkpoints}"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-$SCRIPT_DIR/wien2k_workflow_state.json}"

detect_case() {
    if [ -n "${CASE:-}" ] && [ -f "${CASE}.struct" ]; then
        printf '%s\n' "$CASE"
        return 0
    fi

    local pwd_case
    pwd_case="$(basename "$PWD")"
    if [ -f "${pwd_case}.struct" ]; then
        printf '%s\n' "$pwd_case"
        return 0
    fi

    local found=()
    while IFS= read -r f; do
        found+=("$f")
    done < <(find . -maxdepth 1 -type f -name '*.struct' -printf '%f\n' | sort)

    if [ "${#found[@]}" -eq 1 ]; then
        printf '%s\n' "${found[0]%.struct}"
        return 0
    fi

    echo "ERROR: could not detect WIEN2k case name. Set CASE or keep exactly one .struct file in the folder." >&2
    exit 1
}

ensure_state_file() {
    local case_name="${1:-$(detect_case)}"
    python3 - "$WORKFLOW_STATE_FILE" "$PWD" "$case_name" <<'PY'
import json, pathlib, sys, datetime
path = pathlib.Path(sys.argv[1])
cwd = sys.argv[2]
case = sys.argv[3]
today = datetime.date.today().isoformat()
if path.exists():
    try:
        data = json.loads(path.read_text())
    except Exception:
        data = {}
else:
    data = {}
data.setdefault("calculation_folder", cwd)
data.setdefault("case_name", case)
data.setdefault("recorded_on", today)
data.setdefault("recorded_by", "DFT stepwise WIEN2k workflow")
data.setdefault("status", {})
status = data["status"]
for key in [
    "workflow_install",
    "initialization",
    "scalar_scf",
    "scalar_dos_band",
    "scalar_wannier",
    "soc_scf",
    "soc_dos_band",
    "soc_wannier",
    "plots",
]:
    status.setdefault(key, "not_run")
path.write_text(json.dumps(data, indent=2) + "\n")
PY
}

state_set_status() {
    local key="$1"
    local value="$2"
    ensure_state_file "${CASE:-$(detect_case)}"
    python3 - "$WORKFLOW_STATE_FILE" "$key" "$value" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
key = sys.argv[2]
value = sys.argv[3]
data = json.loads(path.read_text())
data.setdefault("status", {})[key] = value
path.write_text(json.dumps(data, indent=2) + "\n")
PY
}

state_set_field() {
    local field="$1"
    local value="$2"
    ensure_state_file "${CASE:-$(detect_case)}"
    python3 - "$WORKFLOW_STATE_FILE" "$field" "$value" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
field = sys.argv[2]
value = sys.argv[3]
data = json.loads(path.read_text())
data[field] = value
path.write_text(json.dumps(data, indent=2) + "\n")
PY
}

log_header() {
    local title="$1"
    {
        echo ""
        echo "## $(date '+%Y-%m-%d %H:%M:%S')  —  $title"
        echo ""
    } >> "$LOGFILE"
}

log_cmd() {
    local cmd="$*"
    echo ">> $cmd"
    {
        echo '```bash'
        echo "$cmd"
        echo '```'
    } >> "$LOGFILE"
}

run_logged() {
    local cmd="$*"
    echo ">> $cmd"
    {
        echo '```bash'
        echo "$cmd"
        echo '```'
    } >> "$LOGFILE"
    set +e
    eval "$cmd"
    local rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        return 0
    fi
    {
        echo "**ERROR:** command failed with exit code ${rc}"
        echo ""
    } >> "$LOGFILE"
    exit "$rc"
}

fail_step() {
    local msg="$*"
    echo "ERROR: $msg" >&2
    {
        echo "**ERROR:** $msg"
        echo ""
    } >> "$LOGFILE"
    exit 1
}

require_nonempty() {
    local f
    for f in "$@"; do
        [ -s "$f" ] || fail_step "required file missing or empty: $f"
    done
}

require_glob_nonempty() {
    local pattern="$1"
    local found=0
    local f
    shopt -s nullglob
    for f in $pattern; do
        if [ -s "$f" ]; then
            found=1
            break
        fi
    done
    shopt -u nullglob
    [ "$found" = "1" ] || fail_step "no non-empty files matched pattern: $pattern"
}

require_empty_or_missing() {
    local f
    for f in "$@"; do
        [ ! -e "$f" ] && continue
        [ ! -s "$f" ] || fail_step "error file is non-empty: $f"
    done
}

save_checkpoint() {
    local label="$1"
    shift
    mkdir -p "$CHECKPOINT_ROOT"
    local stamp
    stamp="$(date '+%Y%m%d_%H%M%S')"
    local dest="${CHECKPOINT_ROOT}/${stamp}_${label}"
    mkdir -p "$dest"
    local f copied=0
    for f in "$@"; do
        [ -e "$f" ] || continue
        cp -p "$f" "$dest/" 2>/dev/null || true
        copied=1
    done
    {
        echo "Checkpoint: $dest"
        echo ""
    } >> "$LOGFILE"
    if [ "$copied" = "1" ]; then
        echo "==> checkpoint saved: $dest"
    else
        echo "==> checkpoint recorded: $dest"
    fi
}

log_note() {
    echo "$*" >> "$LOGFILE"
    echo "" >> "$LOGFILE"
}

log_block() {
    {
        echo '```'
        echo "$*"
        echo '```'
        echo ""
    } >> "$LOGFILE"
}
