#!/bin/bash
# KinetiFlow phone app: double-click this file in Finder to start it.
#
# It starts the server in LAN mode (HTTPS if the mkcert certificate is set up, otherwise plain HTTP,
# which fully supports the phone camera app), opens the Mac page with the QR code, and keeps the
# Mac awake while the server runs (caffeinate). Close this window or press Control-C to stop.

cd "$(dirname "$0")/.." || exit 1
PY=".venv-review/bin/python"

pause() { echo; read -r -p "Press Return to close this window." _; }

if [ ! -x "$PY" ]; then
  echo "The Python environment .venv-review was not found in $(pwd)."
  echo "See phone_capture/PHONE_APP.md, one-time setup."
  pause; exit 1
fi

# HTTPS is possible when mkcert and its certificate authority exist (same check the server uses).
if "$PY" -c 'import sys; sys.path.insert(0, "phone_capture"); import lan
m = lan.find_mkcert(); lan.ca_certificate(m) if m else sys.exit(1)' 2>/dev/null; then
  MODE=(--lan)
  echo "Starting the KinetiFlow phone app over HTTPS…"
else
  MODE=(--lan --http)
  echo "Starting the KinetiFlow phone app over plain HTTP (the certificate is not set up)."
  echo "The phone camera app path works fully; in-app recording would need HTTPS."
fi
echo

"$PY" phone_capture/server.py "${MODE[@]}" --open "$@" &
SERVER=$!
# Keep the display and the Mac awake for as long as the server runs, then let it sleep again.
caffeinate -dims -w "$SERVER" &
trap 'kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; echo; echo "Server stopped."; exit 0' INT TERM HUP
wait "$SERVER"
STATUS=$?
echo
if [ "$STATUS" -ne 0 ]; then
  echo "The server stopped with an error (see the message above)."
else
  echo "Server stopped."
fi
pause
