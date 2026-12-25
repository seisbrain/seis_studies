#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build Hypoinverse 1.41 (hyp2000) from the sources vendored in a local seis checkout, with room for
# the study's velocity model, into build/hypoinverse/. The sources come from that checkout, never
# from data/: nothing downloaded is compiled or run.
#
#   SEIS_SOURCE=<seis checkout> bash scripts/41_build_hyp2000.sh   (FC=... picks the compiler)
#
# The study locates with a homogeneous-layer (CRH) model of 61 layers, and Hypoinverse 1.41 holds
# at most 20 (common.inc, PARAMETER NLYR=20; hycrh.for drops the layers after the 20th without a
# word, and seis's reference wrapper refuses such a model rather than let it). seis has no such
# limit (its PORTING.md for Hypoinverse, "No fixed array limits"). This build raises NLYR to 64 and
# changes nothing else (trvcon.for's own LMAX=20 serves CRE models only, which the study does not use):
#
# - build/hypoinverse/nlyr64/hyp2000: the vendored sources with NLYR=64 in common.inc.
# - build/hypoinverse/nlyr20/hyp2000: the vendored sources unchanged, built the same way; 42_
#   checks that it, the build of seis's scripts/build_reference.sh and nlyr64 write the same
#   archive for the study's model cut to its top 20 layers, so that raising the limit is the only
#   change.
# - build/hypoinverse/double/hyp2000: an experiment, not the oracle: nlyr64 with every REAL promoted
#   to double precision (gfortran -freal-4-real-8) and the angle constants of hybda.for and
#   utmcal.for to eleven digits (they have six), as study 20 builds it. 42_ runs it on the files the
#   original read, to see which differences the original's precision makes.
#
# The flags are those seis's scripts/build_reference.sh gives hyp2000 (CMake Release, gfortran).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to a seis checkout; hyp2000 is built from its vendor/hypoinverse}"
src="$SEIS_SOURCE/vendor/hypoinverse/source"
FC="${FC:-gfortran}"
flags=(-O3 -std=legacy -fallow-argument-mismatch)
# Linked statically to the Fortran runtime where the platform allows, as seis does.
[ "$(uname)" = Darwin ] || flags+=(-static-libgfortran -static-libquadmath -static-libgcc)
out=build/hypoinverse
rm -rf "$out"
mkdir -p "$out"
# The sources of seis's vendor/hypoinverse/CMakeLists.txt, in its order.
files=(hyp.for hybda.for hycmd.for hysta.for hydel.for hyate.for hyfmc.for
  hycal.for hyxmc.for hycrh.for hycrt.for hystl.for hyopen.for hyinit.for
  hyphs.for hysou.for hytrl.for hyloc.for hysol.for hysvd.f hytra.for
  hytrh.for hytrt.for hymag.for hyrep.for hylst.for hysum.for hyinp.for
  hypro.for medwt.for utmcal.for hydelt.f hyedit.f hytime.f hybeg.f
  hypref.for hymagp.for linv.for linvol.for hyfile.for hylinv.for
  hylin.for hycre.for hytre.for trvcon.for hydatum.for allsubs.f)
build() {  # build NAME [FLAG...]: build/hypoinverse/NAME/hyp2000 from build/hypoinverse/src-NAME
  local dir="$PWD/$out/$1" s="$PWD/$out/src-$1" f paths=()
  shift
  mkdir -p "$dir"
  for f in "${files[@]}"; do paths+=("$s/$f"); done
  (cd "$dir" && "$FC" "${flags[@]}" "$@" -I "$s" -o hyp2000 "${paths[@]}")
}
for name in nlyr20 nlyr64; do
  mkdir -p "$out/src-$name"
  cp "$src"/* "$out/src-$name/"
done
perl -0pi -e 's/PARAMETER \(NLYR=20,LH=36\)/PARAMETER (NLYR=64,LH=36)/' "$out/src-nlyr64/common.inc"
grep -qF "PARAMETER (NLYR=64,LH=36)" "$out/src-nlyr64/common.inc" || { echo "the edit of common.inc failed" >&2; exit 1; }
[ "$(diff "$src/common.inc" "$out/src-nlyr64/common.inc" | grep -c '^[<>]')" = 2 ] || { echo "common.inc: more than NLYR changed" >&2; exit 1; }
cp -r "$out/src-nlyr64" "$out/src-double"
perl -pi -e 's|/3\.14159,57\.2958,2|/3.1415926536D0,57.295779513D0,2|' "$out/src-double/hybda.for"
perl -pi -e 's|DATA DEGRAD /\.0174532/|DATA DEGRAD /.017453292520D0/|' "$out/src-double/utmcal.for"
for f in hybda.for utmcal.for; do
  if cmp -s "$src/$f" "$out/src-double/$f"; then
    echo "$f: the angle constants were not found: did seis's vendored Hypoinverse change?" >&2
    exit 1
  fi
done
build nlyr20
build nlyr64
build double -freal-4-real-8
echo "built $out/nlyr20/hyp2000, $out/nlyr64/hyp2000 and $out/double/hyp2000"
