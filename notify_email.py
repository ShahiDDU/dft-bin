#!/usr/bin/env python3
"""
notify_email.py — send a short notification email via SMTP.

Reads SMTP credentials from ~/.notify_email.conf (one-time setup).
Designed to be called from Claude Code whenever a long task needs attention.

Usage:
  notify_email.py "subject" "body line 1" ["body line 2" ...]
  echo "body via stdin" | notify_email.py "subject"
  notify_email.py --test          # send a self-test email

Config file format (~/.notify_email.conf):
  smtp_host = smtp.gmail.com
  smtp_port = 587
  smtp_user = your.address@gmail.com
  smtp_pass = your-16-char-gmail-app-password
  to        = recipient@example.com   # usually same as smtp_user
  from_name = Claude on $(hostname)
"""
import sys, os, smtplib, ssl, socket, datetime
from email.message import EmailMessage

CONF = os.path.expanduser("~/.notify_email.conf")

def read_conf():
    if not os.path.isfile(CONF):
        sys.exit(f"ERROR: {CONF} not found.\n"
                 "  Create it with these lines (no quotes):\n"
                 "    smtp_host = smtp.gmail.com\n"
                 "    smtp_port = 587\n"
                 "    smtp_user = your.address@gmail.com\n"
                 "    smtp_pass = your-16-char-gmail-app-password\n"
                 "    to        = recipient@example.com\n"
                 "    from_name = Claude on host\n"
                 "  Then chmod 600 ~/.notify_email.conf")
    cfg = {}
    with open(CONF) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    for req in ("smtp_host", "smtp_port", "smtp_user", "smtp_pass", "to"):
        if req not in cfg:
            sys.exit(f"ERROR: {CONF} missing required key '{req}'.")
    return cfg


def send(subject, body):
    cfg = read_conf()
    msg = EmailMessage()
    sender = cfg.get("from_name", "Claude") + f" <{cfg['smtp_user']}>"
    msg["From"] = sender
    msg["To"]   = cfg["to"]
    msg["Subject"] = subject
    msg.set_content(body + f"\n\n— sent from {socket.gethostname()} at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    ctx = ssl.create_default_context()
    try:
        with smtplib.SMTP(cfg["smtp_host"], int(cfg["smtp_port"])) as s:
            s.starttls(context=ctx)
            s.login(cfg["smtp_user"], cfg["smtp_pass"])
            s.send_message(msg)
    except Exception as exc:
        sys.exit(f"ERROR: email send failed: {exc}")
    print(f"  email sent → {cfg['to']}  (subj: {subject!r})")


def main():
    args = sys.argv[1:]
    if args and args[0] == "--test":
        send("Claude email notification — test", "If you see this, the email helper is working correctly.\n"
             "Future workflow notifications will arrive here when terminal is unattended.")
        return
    if not args:
        sys.exit("Usage: notify_email.py 'subject' ['body line 1' ...] | echo body | ... 'subject'")
    subject = args[0]
    if len(args) > 1:
        body = "\n".join(args[1:])
    else:
        body = sys.stdin.read() if not sys.stdin.isatty() else ""
    if not body:
        body = subject
    send(subject, body)


if __name__ == "__main__":
    main()
