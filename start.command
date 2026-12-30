#!/bin/bash
# Double-click to start Wake. The first run installs what it needs.
cd "$(dirname "$0")" || exit 1
if [ "$(uname -sm)" != "Darwin arm64" ]; then echo "Wake needs a Mac with Apple silicon."; exit 1; fi
if [ ! -x .venv/bin/wake ]; then
  if command -v uv >/dev/null; then uv venv -q --allow-existing --python 3.12 .venv && uv pip install -q -p .venv -e .
  else
    py=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3.10)
    if [ -z "$py" ]; then echo "Install Python 3.10 or newer from python.org, or uv from docs.astral.sh/uv, then run this again."; exit 1; fi
    "$py" -m venv .venv && .venv/bin/pip install -q -e .
  fi || exit 1
fi
exec caffeinate -dis .venv/bin/wake "$@"     # stay awake while Wake runs
