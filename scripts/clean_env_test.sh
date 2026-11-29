#!/usr/bin/env bash
# Test en environnement propre : clone le depot PUBLIC, nouveau venv, mode fast, tests.
# Usage : bash scripts/clean_env_test.sh   (compter quelques minutes)
set -e
T="$(mktemp -d)"
echo "Dossier de test : $T"
cd "$T"
git clone --depth 1 https://github.com/Julie-Landrevie/highline.git
cd highline
PY=python3.11; command -v $PY >/dev/null || PY=python3
echo "Python utilise : $($PY --version)"
$PY -m venv .venv && . .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
python -m pip install --quiet -e .
echo "--- reproduce --mode fast ---"
time python reproduce.py --mode fast
echo "--- pytest ---"
python -m pytest -q
echo "--- sorties ---"
ls out | head -20
echo "TEST TERMINE : noter le temps, la memoire (Moniteur d'activite) et la taille des donnees telechargees"
