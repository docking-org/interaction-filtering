#!/bin/bash
# Check the installation against a known-good result.
#
#   ./selftest.sh
#
# Runs 50 Dopamine D4 poses (Lyu et al., Nature 2019) through the engine and
# compares the CSV byte for byte with examples/d4/expected.interactions.csv.

set -eu
here=$(cd "$(dirname "$0")" && pwd)
python=${IFP_PYTHON:-python3}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "python: $(command -v "$python")"
"$python" - <<'PY' || exit 1
import sys
missing = []
for m in ("numpy", "scipy", "yaml", "rdkit"):
    try:
        __import__(m)
    except ImportError:
        missing.append("pyyaml" if m == "yaml" else m)
if missing:
    sys.exit("missing dependencies: " + ", ".join(missing))
import numpy, scipy, rdkit
print(f"numpy {numpy.__version__}, scipy {scipy.__version__}, "
      f"rdkit {rdkit.__version__}")
PY

echo
"$python" "$here/ifp_napoli.py" \
    "$here/examples/d4/poses_50.mol2" \
    "$here/examples/d4/D4.pdb" \
    "$here/examples/d4/d4_ifp.yaml" \
    -o "$tmp/out.csv" -j 2

echo
if diff -q "$tmp/out.csv" "$here/examples/d4/expected.interactions.csv" \
        >/dev/null; then
    echo "SELFTEST PASSED -- output matches examples/d4/expected.interactions.csv"
else
    echo "SELFTEST FAILED -- output differs:"
    diff "$here/examples/d4/expected.interactions.csv" "$tmp/out.csv" | head -20
    exit 1
fi
