#!/usr/bin/env bash
# Reproduce everything: classification + clustering experiment, figures, and the data file the browser loads.
set -e
python3 analysis/experiment.py > /dev/null
python3 analysis/experiment2.py > /dev/null
python3 analysis/figs.py > /dev/null
if [[ "${REBUILD_BROWSER:-0}" == 1 ]]; then
  python3 analysis/export.py
else
  echo 'Skipping browser export to preserve final annotations and coordinates.'
fi

python3 analysis/explorer.py
if [[ "${REBUILD_BROWSER:-0}" == 1 ]]; then
  python3 analysis/bm25.py
fi
