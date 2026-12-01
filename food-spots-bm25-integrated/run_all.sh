#!/usr/bin/env bash
# Reproduce everything: classification + clustering experiment, figures, and the data file the browser loads.
set -e
python3 analysis/experiment.py > /dev/null
python3 analysis/experiment2.py > /dev/null
python3 analysis/figs.py > /dev/null
python3 analysis/export.py

python3 analysis/explorer.py
python3 analysis/bm25.py
