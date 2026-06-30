#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
app="$script_dir/vasp_relax_dashboard_app.py"

port="${VASP_RELAX_DASHBOARD_PORT:-8507}"
address="${VASP_RELAX_DASHBOARD_ADDRESS:-0.0.0.0}"

args=()
snapshot=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      port="$2"
      shift 2
      ;;
    --address)
      address="$2"
      shift 2
      ;;
    --snapshot)
      snapshot=1
      args+=("$1")
      shift
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

if [[ "$snapshot" -eq 1 ]]; then
  exec python3 "$app" "${args[@]}"
fi

exec streamlit run "$app" \
  --server.address "$address" \
  --server.port "$port" \
  --server.headless true \
  --browser.gatherUsageStats false \
  -- "${args[@]}"
