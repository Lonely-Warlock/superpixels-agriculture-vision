#!/usr/bin/env bash
# Prepara um ambiente virtual e abre a interface no navegador (macOS / Linux).
# Uso: ./run_mac.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3 não encontrado. No Mac: instale pelo python.org ou 'brew install python'." >&2
  exit 1
fi

if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "É preciso Python 3.10 ou mais recente (encontrado: $("$PY" --version 2>&1))." >&2
  echo "No Mac: 'brew install python@3.12' e rode PYTHON=python3.12 ./run_mac.sh" >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Criando ambiente virtual em .venv ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.deps_ok ] || [ requirements.txt -nt .venv/.deps_ok ]; then
  echo "Instalando dependências (só na primeira vez) ..."
  python -m pip install --upgrade pip >/dev/null
  python -m pip install -r requirements.txt
  touch .venv/.deps_ok
fi

exec streamlit run app.py "$@"
