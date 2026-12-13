#!/usr/bin/env bash
# Download the 13 SNAP networks used in the paper into this directory.
set -euo pipefail
cd "$(dirname "$0")"
NETS="as20000102 oregon1_010331 oregon1_010526 p2p-Gnutella04 p2p-Gnutella08
      p2p-Gnutella25 p2p-Gnutella31 ca-GrQc ca-HepTh ca-CondMat ca-HepPh
      ca-AstroPh email-Eu-core"
for n in $NETS; do
  if [ ! -f "$n.txt.gz" ]; then
    echo "downloading $n"
    curl -fsSL -o "$n.txt.gz" "https://snap.stanford.edu/data/$n.txt.gz"
  fi
done
echo "done"
