#!/usr/bin/env bash
# Run the small local checks for the new NaN guards.
# This is not a full training run. It only exercises the guards and the
# early-logit-check style path.
set -euo pipefail
cd "$(dirname "$0")"
python scripts/test_born_nan_guards.py
python scripts/test_early_nan_check.py
