#!/bin/bash
# Write the phone's own dashboard login into a file ON THE PHONE, so Ris can read it without the
# password ever crossing a chat channel. Reads the value; does not change it.
#
# No yaml module in this container's system python, so the key is found by indentation instead:
# the `password:` line that sits under `basic_auth:` which sits under `dashboard:`.
set -u
CFG=/root/.hermes/config.yaml
OUT=/root/dashboard-login.txt

PW=$(awk '
  /^[a-zA-Z_]/      { top = $0; sub(/:.*/, "", top) }
  top == "dashboard" && /^  [a-zA-Z_]/ { sub2 = $0; sub(/:.*/, "", sub2); sub(/^ +/, "", sub2) }
  top == "dashboard" && sub2 == "basic_auth" && /^    password:/ {
      line = $0; sub(/^ *password: */, "", line)
      gsub(/^["\047]|["\047]$/, "", line)
      print line; exit
  }
' "$CFG")

if [ -z "$PW" ]; then
  echo "COULD NOT READ dashboard.basic_auth.password from $CFG"
  echo "--- the dashboard block, values masked ---"
  awk '/^dashboard:/{f=1} f&&/^[a-zA-Z_]/&&!/^dashboard:/{f=0} f' "$CFG" \
    | sed -E 's/(password[^:]*:).*/\1 <present>/'
  exit 1
fi

umask 077
{
  echo "Hermes app - dashboard login"
  echo
  echo "  username:    ris"
  echo "  password:    $PW"
  echo
  echo "  server URL:  http://100.117.70.40:9119/   (from anywhere on the tailnet)"
  echo "               http://127.0.0.1:9119/       (on this phone itself)"
  echo
  echo "  source:      $CFG  ->  dashboard.basic_auth.password"
  echo
  echo "Change it any time with:"
  echo "  hermes config set dashboard.basic_auth.password \"your-new-one\""
} > "$OUT"
chmod 600 "$OUT"

echo "written to $OUT"
echo "password length: ${#PW} characters"
ls -l "$OUT"
