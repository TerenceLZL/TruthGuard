#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m phishing_chain.cli cv "$@"
