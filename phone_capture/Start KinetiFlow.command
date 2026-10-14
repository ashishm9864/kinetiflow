#!/bin/zsh
cd "$(dirname "$0")/.." || exit 1
if [[ ! -x .venv-review/bin/python ]]; then
  print "The tested Python environment is missing. See phone_capture/README.md."
  read "?Press Return to close."
  exit 1
fi
if .venv-review/bin/python -c 'import sys, urllib.request; page=urllib.request.urlopen("http://127.0.0.1:8765",timeout=1).read(); sys.exit(0 if b"KinetiFlow" in page else 1)' >/dev/null 2>&1; then
  open "http://127.0.0.1:8765"
  exit 0
fi
.venv-review/bin/python phone_capture/server.py --open
