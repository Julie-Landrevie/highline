#!/usr/bin/env bash
# Clean-environment test: clones the PUBLIC repository, new venv, fast mode, tests.
# Usage: bash scripts/clean_env_test.sh   (takes a few minutes)
set -e
T="$(mktemp -d)"
echo "Test folder: $T"
cd "$T"
git clone --depth 1 https://github.com/Julie-Landrevie/highline.git
cd highline
PY=python3.11; command -v $PY >/dev/null || PY=python3
echo "Python used: $($PY --version)"
$PY -m venv .venv && . .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
python -m pip install --quiet -e .
echo "--- reproduce --mode fast ---"
time python reproduce.py --mode fast
echo "--- pytest ---"
python -m pytest -q
echo "--- outputs ---"
ls out | head -20
echo "TEST FINISHED: note the time, the memory (activity monitor) and the size of the downloaded data"
