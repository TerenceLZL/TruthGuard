#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /work
python -m venv --system-site-packages .server-venv
.server-venv/bin/python -m pip install --no-deps -e .
.server-venv/bin/python -m pip install 'scikit-learn>=1.4,<1.8' 'joblib>=1.3' 'threadpoolctl>=3.2'
.server-venv/bin/python -m phishing_chain.cli doctor --device npu:0 --output runs/server-doctor.json
