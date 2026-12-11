#!/bin/bash
# Run the interaction fingerprint locally, in parallel. No Slurm, no chunking,
# no file-format conversion.
#
# usage: ./run_ifp.sh POSES RECEPTOR.pdb CONFIG.yaml [OUT_PREFIX]
#
#   POSES     docked poses, .mol2 (preferred) or .sdf
#   RECEPTOR  receptor PDB. Hydrogens are optional; see the README.
#   CONFIG    which interactions become columns -- see example_config.yaml
#   OUT_PREFIX  default "ifp_results"
#
# Set PROCS to override the worker count (default: all cores but two).

set -eu

if [ $# -lt 3 ]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

poses=$1
receptor=$2
config=$3
prefix=${4:-ifp_results}

here=$(cd "$(dirname "$0")" && pwd)
procs=${PROCS:-$(( $(nproc) > 4 ? $(nproc) - 2 : 1 ))}
python=${IFP_PYTHON:-python3}

for f in "$poses" "$receptor" "$config"; do
    [ -r "$f" ] || { echo "Cannot read: $f" >&2; exit 1; }
done

echo "poses:    $poses"
echo "receptor: $receptor"
echo "config:   $config"
echo "procs:    $procs"
echo

"$python" "$here/ifp_napoli.py" \
    "$poses" "$receptor" "$config" \
    -o "${prefix}.interactions.csv" \
    --energy-out "${prefix}.zincid.energy" \
    -j "$procs"

echo
echo "wrote ${prefix}.interactions.csv and ${prefix}.zincid.energy"
