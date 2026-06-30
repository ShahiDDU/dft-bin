#!/usr/bin/env bash
set -u

NOTIFY_EMAIL_PY="${DFT_NOTIFY_EMAIL_PY:-/home/shahi/bin/notify_email.py}"

usage() {
  cat <<'EOF'
Usage:
  dft_tools/notify.sh --setup
  dft_tools/notify.sh --test
  dft_tools/notify.sh <success|failed|problem|info> <summary> [detail]

Environment:
  DFT_NOTIFY=1          Enable notifications from workflow runners.
  DFT_NOTIFY_FORCE=1    Send even when DFT_NOTIFY is not set.

Email config:
  The SMTP helper reads ~/.notify_email.conf.
EOF
}

print_setup() {
  cat <<'EOF'
Create this file:

  ~/.notify_email.conf

With content like:

  smtp_host = smtp.gmail.com
  smtp_port = 587
  smtp_user = your.address@gmail.com
  smtp_pass = your-16-character-gmail-app-password
  to        = your.address@gmail.com
  from_name = DFT notification

Then secure it:

  chmod 600 ~/.notify_email.conf

For Gmail, use an App Password, not your normal login password.
Test:

  DFT notify_test --test

Enable notifications for a job:

  DFT_NOTIFY=1 bash run_everything.sh pbe_mbj_soc
EOF
}

send_email() {
  local status="$1"
  local summary="$2"
  local detail="${3:-}"
  local host cwd subject body

  host="$(hostname 2>/dev/null || echo unknown-host)"
  cwd="$(pwd)"
  subject="[DFT ${status}] ${summary}"
  body="Status: ${status}
Host: ${host}
Directory: ${cwd}
Time: $(date '+%Y-%m-%d %H:%M:%S %Z')

${detail}"

  if [[ ! -x "$NOTIFY_EMAIL_PY" ]]; then
    echo "DFT notification skipped: helper not executable: $NOTIFY_EMAIL_PY" >&2
    return 0
  fi

  "$NOTIFY_EMAIL_PY" "$subject" "$body"
}

if [[ $# -eq 0 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

case "${1:-}" in
  --setup)
    print_setup
    exit 0
    ;;
  --test)
    if [[ ! -x "$NOTIFY_EMAIL_PY" ]]; then
      echo "ERROR: helper not executable: $NOTIFY_EMAIL_PY" >&2
      exit 2
    fi
    "$NOTIFY_EMAIL_PY" --test
    exit $?
    ;;
esac

if [[ "${DFT_NOTIFY:-0}" != "1" && "${DFT_NOTIFY_FORCE:-0}" != "1" ]]; then
  exit 0
fi

if [[ $# -lt 2 ]]; then
  usage >&2
  exit 2
fi

status="$1"
summary="$2"
detail="${3:-}"

case "$status" in
  success|failed|problem|info) ;;
  *)
    echo "ERROR: invalid notification status: $status" >&2
    exit 2
    ;;
esac

send_email "$status" "$summary" "$detail" || {
  rc=$?
  echo "DFT notification failed with exit code $rc" >&2
  exit 0
}
