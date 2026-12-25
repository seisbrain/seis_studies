#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build two experiments, not the oracle: the original Hypoinverse 1.41 with every REAL promoted to
# double precision (gfortran -freal-4-real-8) and the angle constants of hybda.for to eleven digits
# (it has six), into build/hyp2000-double/hyp2000; and the same with the radians in a degree of
# utmcal.for, which gives the distances, to eleven digits too, into build/hyp2000-exact/hyp2000. The files and other flags are those of seis's CMake
# Release build of hyp2000 (vendor/hypoinverse/CMakeLists.txt, cmake/SeisCompilers.cmake), from the
# seis checkout the study ran (SEIS_SOURCE). scripts/40_oracles.py runs them on the files the original
# read, to see which differences the original's precision makes.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to the seis checkout at the commit the study ran (REPRODUCE.md)}"
src="$SEIS_SOURCE/vendor/hypoinverse/source"
FC="${FC:-gfortran}"
flags=(-O3 -std=legacy -fallow-argument-mismatch -freal-4-real-8)
link=()
[ "$(uname)" = Darwin ] || link=(-static-libgfortran -static-libquadmath -static-libgcc)
out=build/hyp2000-double
rm -rf "$out"
mkdir -p "$out/obj"
sed 's|/3.14159,57.2958,2|/3.1415926536D0,57.295779513D0,2|' "$src/hybda.for" > "$out/hybda.for"
if cmp -s "$src/hybda.for" "$out/hybda.for"; then
  echo "the angle constants were not found: did seis's vendored Hypoinverse change?" >&2
  exit 1
fi
# the source list of vendor/hypoinverse/CMakeLists.txt
for f in hyp.for hybda.for hycmd.for hysta.for hydel.for hyate.for hyfmc.for hycal.for hyxmc.for \
  hycrh.for hycrt.for hystl.for hyopen.for hyinit.for hyphs.for hysou.for hytrl.for hyloc.for \
  hysol.for hysvd.f hytra.for hytrh.for hytrt.for hymag.for hyrep.for hylst.for hysum.for hyinp.for \
  hypro.for medwt.for utmcal.for hydelt.f hyedit.f hytime.f hybeg.f hypref.for hymagp.for linv.for \
  linvol.for hyfile.for hylinv.for hylin.for hycre.for hytre.for trvcon.for hydatum.for allsubs.f; do
  from="$src/$f"
  [ "$f" = hybda.for ] && from="$out/hybda.for"
  "$FC" "${flags[@]}" -I"$src" -J "$out/obj" -c "$from" -o "$out/obj/${f%.*}.o"
done
"$FC" "${flags[@]}" "${link[@]}" -o "$out/hyp2000" "$out"/obj/*.o
echo "built $out/hyp2000"

exact=build/hyp2000-exact
rm -rf "$exact"
mkdir -p "$exact"
sed 's|DATA DEGRAD /.0174532/|DATA DEGRAD /.017453292520D0/|' "$src/utmcal.for" > "$exact/utmcal.for"
if cmp -s "$src/utmcal.for" "$exact/utmcal.for"; then
  echo "the radians in a degree were not found: did seis's vendored Hypoinverse change?" >&2
  exit 1
fi
"$FC" "${flags[@]}" -I"$src" -J "$out/obj" -c "$exact/utmcal.for" -o "$exact/utmcal.o"
objects=("$exact/utmcal.o")
for o in "$out"/obj/*.o; do [ "$o" = "$out/obj/utmcal.o" ] || objects+=("$o"); done
"$FC" "${flags[@]}" "${link[@]}" -o "$exact/hyp2000" "${objects[@]}"
echo "built $exact/hyp2000"
