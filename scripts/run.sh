#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ ! -x .venv/bin/python ]]; then
    if ! command -v python3.14 >/dev/null 2>&1; then
        echo "Python 3.14 is required. Install it, then rerun this script." >&2
        exit 1
    fi
    python3.14 -m venv .venv
    .venv/bin/python -m pip install -r requirements-cpu.lock
    .venv/bin/python -m pip install --no-deps -e .
fi

if [[ $# -eq 0 ]]; then
    set -- menu
fi

exec .venv/bin/python -m bordershield "$@"
