#!/bin/bash
# Keep the local app/backend together and restart after unexpected process failures.
set -u
HERE="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA_DIR="${2:-$HERE/data}"
cd "$HERE"
mkdir -p "$DATA_DIR"
export JARVIS_DATA_DIR="$DATA_DIR"
# A crash after STABLE_S seconds is a one-off; quicker failures in a row mean it cannot start.
STABLE_S="${JARVIS_STABLE_S:-120}"
RETRY_S="${JARVIS_RETRY_S:-5}"
MAX_FAILURES=3
failures=0
while true; do
  started=$SECONDS
  .venv/bin/python jarvis.py --app
  status=$?
  [[ $status -eq 0 ]] && exit 0
  (( SECONDS - started >= STABLE_S )) && failures=0
  failures=$((failures + 1))
  if (( failures >= MAX_FAILURES )); then
    echo "[JARVIS] Giving up after $failures failed starts in a row (exit code $status)."
    osascript -e 'on run argv' \
      -e 'display alert "JARVIS could not start" message (item 1 of argv) as critical' \
      -e 'end run' "Check that Ollama is open, then start JARVIS again. Details are in $DATA_DIR/app.log"
    exit 1
  fi
  sleep $((RETRY_S * failures))
done
