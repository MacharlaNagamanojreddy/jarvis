#!/bin/bash
# Double-click to start JARVIS with the dashboard.
# First time only: right-click this file -> Open -> Open (macOS asks once because it was downloaded).
cd "$(dirname "$0")" || exit 1
if [ ! -d .venv ]; then
  echo "No .venv found. Run the setup steps in README.md first."; read -r -p "Press Enter to close"; exit 1
fi
source .venv/bin/activate
python jarvis.py --app
echo; read -r -p "JARVIS stopped. Press Enter to close this window."
