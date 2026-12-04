#!/usr/bin/env bash
# One-command rerun of the copyright-trap validation. Run from validation/.
# Needs: pip install -r requirements.txt, and Dotlet at commit 7dff85b on PYTHONPATH,
# e.g. DOTLET_SRC=/path/to/dotlet/src bash traps/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${DOTLET_SRC:-../../dotlet/src}:."
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
python traps/score_traps.py     # ~2 h on 4 CPU cores; resumable
python traps/analyze_traps.py   # ~15 min; writes traps/results/trap_results.json
