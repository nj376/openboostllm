#!/bin/sh
# OpenBoostLLM : lanceur Linux / Linux launcher
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  msg="Python 3 est nécessaire : installez le paquet python3 (par exemple : sudo apt install python3).
Python 3 is required: install the python3 package (for example: sudo apt install python3)."
  if command -v zenity >/dev/null 2>&1; then zenity --error --title=OpenBoostLLM --text="$msg"
  elif command -v kdialog >/dev/null 2>&1; then kdialog --error "$msg"
  else echo "$msg"; fi
  exit 1
fi
python3 openboostllm.py --prepare || exit 1
exec python3 openboostllm.py "$@"
