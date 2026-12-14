#!/bin/bash
# KinetiFlow phone app: double-click this file in Finder to start it.
#
# It starts the server in LAN mode over plain HTTP (record with the phone's camera app, then upload),
# starts the SHT40 logger, opens the Mac page with the QR code, and keeps the Mac awake while the
# server runs (caffeinate). Close this window or press Control-C to stop.

cd "$(dirname "$0")/.." || exit 1
pause() { echo; read -r -p "Press Return to close this window." _; }

PY=""
for candidate in .venv/bin/python .venv-review/bin/python; do
  if [ -x "$candidate" ]; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
  echo "No Python environment (.venv) found in $(pwd)."
  echo "See the setup steps in README.md."
  pause; exit 1
fi

# Plain HTTP, always: the phone records with its own camera app and uploads the file, which needs
# no certificate (no "connection is not private" warning on the phone). The access token in the QR
# code is still required on every request. HTTPS (`server.py --lan`) is only needed for in-app
# recording.
MODE=(--lan --http)
echo "Starting the KinetiFlow phone upload page…"
echo

# SHT40 temperature/humidity logger (ESP32 on USB). It waits quietly if the board is not plugged in,
# and exits at once if another window already runs it. Readings go to data/env_logs/.
"$PY" scripts/sht40_logger.py &
LOGGER=$!

"$PY" phone_capture/server.py "${MODE[@]}" --open "$@" &
SERVER=$!
# Keep the display and the Mac awake for as long as the server runs, then let it sleep again.
caffeinate -dims -w "$SERVER" &
trap 'kill "$LOGGER" 2>/dev/null; kill "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; echo; echo "Server stopped."; exit 0' INT TERM HUP
wait "$SERVER"
STATUS=$?
kill "$LOGGER" 2>/dev/null
echo
if [ "$STATUS" -ne 0 ]; then
  echo "The server stopped with an error (see the message above)."
else
  echo "Server stopped."
fi
pause
