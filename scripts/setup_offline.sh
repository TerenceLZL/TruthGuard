#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /work
python -m venv --system-site-packages .server-venv
.server-venv/bin/python -m pip install --no-index --no-deps --find-links vendor/wheels \
  setuptools==80.9.0 wheel==0.45.1 scikit-learn==1.7.2 scipy==1.15.3 \
  joblib==1.5.2 threadpoolctl==3.6.0
.server-venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
.server-venv/bin/python -m phishing_chain.cli doctor --device npu:0 --output runs/server-doctor.json
.server-venv/bin/python -m unittest discover -s tests -v
