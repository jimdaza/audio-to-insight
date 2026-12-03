#!/usr/bin/env bash
# Prove that nothing secret or participant-related is staged. Run before any push.
set -uo pipefail
fail=0
echo "Checking the git index..."
for f in .env backup.env config/rclone.conf config/config.yaml; do
  if git ls-files --error-unmatch "$f" >/dev/null 2>&1; then
    echo "  STOP: $f is tracked. type: git rm --cached $f"; fail=1
  else
    echo "  ok:   $f excluded"
  fi
done
echo "Scanning staged content for secrets..."
if command -v gitleaks >/dev/null 2>&1; then
  gitleaks protect --staged --redact --config .gitleaks.toml \
    && echo "  ok:   gitleaks found nothing" || fail=1
else
  echo "  warn: gitleaks not installed. type: make hooks"
fi
[ $fail -eq 0 ] && echo "Clean." || { echo "NOT SAFE TO PUSH."; exit 1; }
