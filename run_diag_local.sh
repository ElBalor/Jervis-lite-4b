#!/bin/bash
set -euo pipefail

# This is a local helper for the Kaggle diagnostic.
# It does not run on Kaggle. It only helps you test diag_run.py
# after you copy the Kaggle run artifacts to this machine.

RUN_DIR="${1:-/kaggle/working/dataset/jervis-run}"

if [ ! -d "$RUN_DIR" ]; then
  echo "usage: $0 /path/to/kaggle/run/dir"
  exit 1
fi

cd "$(dirname "$0")/Jervis-lite-4b"

python - <<PY
import sys, pathlib, runpy
sys.path.insert(0, str(pathlib.Path(".").resolve()))
runtime = pathlib.Path(__file__).resolve().parent / "Jervis-lite-4b"
import diag_run
diag_run.RUN_DIR = pathlib.Path(runtime) / "kaggle" / "run_local_copy"
diag_run.RUN_LOG = diag_run.RUN_DIR / "train.log"
diag_run.LAST_PT = diag_run.RUN_DIR / "last.pt"
diag_run.BAD_BATCH_PT = diag_run.RUN_DIR / "diag" / "bad_batch.pt"
runpy.run_module(diag_run, run_name="__main__")
PY
