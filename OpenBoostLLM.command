#!/bin/bash
# OpenBoostLLM : lanceur macOS (double-clic) / macOS launcher (double-click)
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if ! command -v python3 >/dev/null 2>&1; then
  osascript -e 'display dialog "Python 3 est nécessaire : macOS va proposer d’installer les outils de développement.\n\nPython 3 is required: macOS will offer to install the developer tools." buttons {"OK"} default button 1 with title "OpenBoostLLM"'
  xcode-select --install >/dev/null 2>&1
  exit 1
fi
# 1. vérifications et éventuelle question au premier lancement, dans cette fenêtre
python3 openboostllm.py --prepare || exit 1
# 2. OpenBoostLLM se détache et ferme cette fenêtre du Terminal
OBL_CLOSE_TERMINAL=1 python3 openboostllm.py "$@"
exit 0
