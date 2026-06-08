#!/usr/bin/env bash
set -euo pipefail

python -m py_compile $(find src core_code tests -name "*.py")
PYTHONPATH=src python -m unittest discover tests
