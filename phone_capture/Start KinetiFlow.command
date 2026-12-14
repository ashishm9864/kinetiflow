#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
PY=""
for candidate in .venv/bin/python .venv-review/bin/python; do
  [[ -x $candidate ]] && { PY=$candidate; break; }
done
if [[ -z $PY ]]; then
  print "No Python environment found (.venv). See the setup steps in README.md."
  read "?Press Return to close."
  exit 1
fi
if $PY -c 'import sys, urllib.request; page=urllib.request.urlopen("http://127.0.0.1:8765",timeout=1).read(); sys.exit(0 if b"KinetiFlow" in page else 1)' >/dev/null 2>&1; then
  open "http://127.0.0.1:8765"
  exit 0
fi
$PY phone_capture/server.py --open
