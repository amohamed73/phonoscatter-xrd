#!/bin/sh
set -eu
# Run from the repository root after installing phonoscatter-xrd.
dest=${1:-runs/examples}
cif=examples/BA2PbI4-100K.cif
phonoscatter-xrd run "$cif" --basis tilt --mode 3 --frequency 1 --amplitude 0.12 \
  --plane 0kl --hkl 2 2 0 --hkl 0 3 8 --out "$dest/tilt"
phonoscatter-xrd run "$cif" --basis site --mode 396 --frequency 1 --amplitude 0.12 \
  --plane 0kl --hkl 4 4 4 --hkl 0 3 1 --out "$dest/iodine"
# The silicon example needs the optional phonons dependency.
phonoscatter-xrd run examples/Si-Tersoff.yaml --mode 0 --partner 1 --amplitude 0.06 \
  --smax .55 --hkl 1 0 0 --hkl 1 1 0 --out "$dest/silicon"
phonoscatter-xrd extract "$cif" --basis tilt --distorted "$dest/tilt/positive.cif" --out "$dest/tilt-fit"
