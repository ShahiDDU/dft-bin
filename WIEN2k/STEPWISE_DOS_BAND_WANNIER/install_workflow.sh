#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_DIR="${SCRIPT_DIR}/templates"

TARGET_DIR="${1:-$PWD}"
TARGET_DIR="$(realpath "$TARGET_DIR")"

if [ ! -d "$TARGET_DIR" ]; then
    echo "ERROR: target directory does not exist: $TARGET_DIR" >&2
    exit 1
fi

cd "$TARGET_DIR"

struct_count="$(find . -maxdepth 1 -type f -name '*.struct' | wc -l)"
if [ "$struct_count" -eq 0 ]; then
    echo "ERROR: no .struct file found in $TARGET_DIR" >&2
    exit 1
fi

stamp="$(date '+%Y%m%d_%H%M%S')"
backup_dir="${TARGET_DIR}/.dft_stepwise_backup_${stamp}"
mkdir -p "$backup_dir"

files=(
    config.sh
    config.stepwise.template.sh
    _log_helper.sh
    01_init.sh
    03_scf_pbe.sh
    04_dos_band.sh
    06_plot_dos_band.py
    07_plot_element_projected.py
    08_wannier.sh
    09_plot_wannier_compare.py
    gen_case_int.py
    gen_kpath_block.py
    stepwise_runner.sh
    WORKFLOW_README.md
)

for f in "${files[@]}"; do
    if [ -e "$TARGET_DIR/$f" ]; then
        cp -p "$TARGET_DIR/$f" "$backup_dir/"
    fi
done

if [ -e "$TARGET_DIR/config.sh" ]; then
    cp -p "$TEMPLATE_DIR/config.sh" "$TARGET_DIR/config.stepwise.template.sh"
else
    cp -p "$TEMPLATE_DIR/config.sh" "$TARGET_DIR/config.sh"
fi
cp -p "$TEMPLATE_DIR/_log_helper.sh" "$TARGET_DIR/_log_helper.sh"
cp -p "$TEMPLATE_DIR/01_init.sh" "$TARGET_DIR/01_init.sh"
cp -p "$TEMPLATE_DIR/03_scf_pbe.sh" "$TARGET_DIR/03_scf_pbe.sh"
cp -p "$TEMPLATE_DIR/04_dos_band.sh" "$TARGET_DIR/04_dos_band.sh"
cp -p "$TEMPLATE_DIR/06_plot_dos_band.py" "$TARGET_DIR/06_plot_dos_band.py"
cp -p "$TEMPLATE_DIR/07_plot_element_projected.py" "$TARGET_DIR/07_plot_element_projected.py"
cp -p "$TEMPLATE_DIR/08_wannier.sh" "$TARGET_DIR/08_wannier.sh"
cp -p "$TEMPLATE_DIR/09_plot_wannier_compare.py" "$TARGET_DIR/09_plot_wannier_compare.py"
cp -p "$TEMPLATE_DIR/gen_case_int.py" "$TARGET_DIR/gen_case_int.py"
cp -p "$TEMPLATE_DIR/gen_kpath_block.py" "$TARGET_DIR/gen_kpath_block.py"
cp -p "$TEMPLATE_DIR/stepwise_runner.sh" "$TARGET_DIR/stepwise_runner.sh"
cp -p "$TEMPLATE_DIR/WORKFLOW_README.md" "$TARGET_DIR/WORKFLOW_README.md"

chmod +x \
    "$TARGET_DIR/01_init.sh" \
    "$TARGET_DIR/03_scf_pbe.sh" \
    "$TARGET_DIR/04_dos_band.sh" \
    "$TARGET_DIR/08_wannier.sh" \
    "$TARGET_DIR/stepwise_runner.sh"

python3 - "$TARGET_DIR" <<'PY'
import json, pathlib, datetime, sys
target = pathlib.Path(sys.argv[1])
structs = sorted(target.glob("*.struct"))
case = structs[0].stem if len(structs) == 1 else target.name
state = target / "wien2k_workflow_state.json"
if state.exists():
    try:
        data = json.loads(state.read_text())
    except Exception:
        data = {}
else:
    data = {}
data["calculation_folder"] = str(target)
data["case_name"] = case
data["recorded_on"] = datetime.date.today().isoformat()
data["recorded_by"] = "DFT stepwise WIEN2k workflow"
data.setdefault("status", {})
data["status"]["workflow_install"] = "completed"
for key in [
    "initialization",
    "scalar_scf",
    "scalar_dos_band",
    "scalar_wannier",
    "soc_scf",
    "soc_dos_band",
    "soc_wannier",
    "plots",
]:
    data["status"].setdefault(key, "not_run")
state.write_text(json.dumps(data, indent=2) + "\n")
PY

echo ""
echo "Installed stepwise WIEN2k DOS/band/Wannier workflow into:"
echo "  $TARGET_DIR"
echo ""
echo "Backup of overwritten workflow files:"
echo "  $backup_dir"
echo ""
echo "Next:"
if [ -e "$TARGET_DIR/config.stepwise.template.sh" ]; then
    echo "  1. Existing config.sh was preserved."
    echo "     Compare it with $TARGET_DIR/config.stepwise.template.sh"
    echo "     Required before Wannier: make sure WANN_PROJ is set for your material."
else
    echo "  1. Edit $TARGET_DIR/config.sh"
    echo "     Required before Wannier: set WANN_PROJ for your material."
fi
echo "  2. Run:"
echo "     cd $TARGET_DIR"
echo "     bash stepwise_runner.sh"
