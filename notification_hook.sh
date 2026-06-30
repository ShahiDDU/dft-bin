#!/bin/bash
# notification_hook.sh — invoked by Claude Code's Notification hook.
# Reads JSON from stdin, emails the user via notify_email.py.

# Read JSON (with timeout so we don't block the hook chain)
read -t 5 json_input

# Try to extract fields with jq if available, else fallback
type_=$(echo "$json_input" | python3 -c "import sys,json; d=json.loads(sys.stdin.read() or '{}'); print(d.get('notification_type','permission/notification'))" 2>/dev/null || echo "permission/notification")
msg=$(echo "$json_input" | python3 -c "import sys,json; d=json.loads(sys.stdin.read() or '{}'); print(d.get('message') or d.get('title') or '(no message field)')" 2>/dev/null || echo "(parse failed)")
cwd_=$(echo "$json_input" | python3 -c "import sys,json; d=json.loads(sys.stdin.read() or '{}'); print(d.get('cwd','?'))" 2>/dev/null || echo "?")

subject="Claude needs attention: ${type_}"
body="Type: ${type_}
Message: ${msg}
Working dir: ${cwd_}

Open your terminal to respond.

Raw event JSON:
${json_input}"

# Fire-and-forget; never block Claude on email failure
/home/shahi/bin/notify_email.py "$subject" "$body" >/dev/null 2>&1 &

exit 0
