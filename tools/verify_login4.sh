#!/bin/bash
# The endpoint needs a `provider` field (422 said so). The value is the one the form declares:
# data-provider="basic". Never print the password.
set -u
CFG=/root/.hermes/config.yaml
BASE=http://127.0.0.1:9119
JAR=$(mktemp)
OUT=/tmp/authcheck.json

PW=$(awk '
  /^[a-zA-Z_]/          { top = $0; sub(/:.*/, "", top) }
  top == "dashboard" && /^  [a-zA-Z_]/ { sec = $0; sub(/:.*/, "", sec); sub(/^ +/, "", sec) }
  top == "dashboard" && sec == "basic_auth" && /^    password:/ {
      line = $0; sub(/^ *password: */, "", line); gsub(/^["\047]|["\047]$/, "", line); print line; exit
  }
' "$CFG")
[ -z "$PW" ] && { echo "could not read the password"; exit 1; }

# write the json body with python so nothing is echoed
python3 - "$OUT" "$PW" <<'PY'
import json, sys
json.dump({"provider": "basic", "username": "ris", "password": sys.argv[2]}, open(sys.argv[1], "w"))
PY

echo "--- POST /auth/password-login  {provider: basic} ---"
curl -s -D /tmp/h -o /tmp/b -w 'http=%{http_code}\n' --max-time 12 -c "$JAR" \
  -X POST "$BASE/auth/password-login" -H 'Content-Type: application/json' --data @"$OUT"
echo "set-cookie headers: $(grep -ci set-cookie /tmp/h)"
echo "response body: $(head -c 200 /tmp/b)"
rm -f "$OUT"

echo
echo "--- API calls carrying the session cookie ---"
for path in /api/sessions /api/audio/voice-live/status; do
  printf '%-40s %s\n' "$path" "$(curl -s -o /tmp/o -w '%{http_code}' --max-time 12 -b "$JAR" "$BASE$path")"
done
echo
echo "--- what the call button reads ---"
curl -s --max-time 12 -b "$JAR" "$BASE/api/audio/voice-live/status" | head -c 700
echo
rm -f "$JAR"
