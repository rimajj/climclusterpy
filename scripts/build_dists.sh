#!/usr/bin/env bash
# Build both distributions of this repository into dist/:
#   climclusterpy-base  the code (import package `climclusterpy`), light core + extras
#   climclusterpy       a thin distribution that installs climclusterpy-base with PyTorch,
#                       GeoPandas and Cartopy
# Usage: scripts/build_dists.sh [python]      (default: python)
set -euo pipefail
PY="${1:-python}"
cd "$(dirname "$0")/.."
version=$("$PY" - <<'PYEOF'
import re
print(re.search(r'__version__ = "([^"]+)"', open("src/climclusterpy/__init__.py").read()).group(1))
PYEOF
)
grep -q "^version = \"$version\"" packaging/climclusterpy/pyproject.toml \
  || { echo "packaging/climclusterpy/pyproject.toml is not at version $version" >&2; exit 1; }
rm -rf dist
"$PY" -m build --outdir dist .
"$PY" -m build --outdir dist packaging/climclusterpy
ls -l dist
