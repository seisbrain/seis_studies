#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build an experiment, not the oracle: the original Hypoinverse 1.41 with every REAL promoted to
# double precision (gfortran -freal-4-real-8), into build/hyp2000-double/hyp2000. The files and
# other flags are those of seis's CMake Release build of hyp2000 (vendor/hypoinverse/CMakeLists.txt,
# cmake/SeisCompilers.cmake: -O3 -std=legacy -fallow-argument-mismatch, static runtimes), from the
# seis checkout the study ran (SEIS_SOURCE). Of the Fortran only the angle constants change, from six
# digits to 11 or more (seis's PORTING.md, "Exact angle constants"). scripts/40_oracle_chain.py
# runs it on the inputs of the original, to see which differences the two changes together remove. Needs Perl.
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
cp -r "$src" "$out/src"
src="$out/src"
perl -pi -e 's{/3\.14159,57\.2958,2}{/3.1415926536D0,57.295779513D0,2}' "$src/hybda.for"
perl -pi -e 's{DATA DEGRAD /\.0174532/}{DATA DEGRAD /.0174532925199433D0/}' "$src/utmcal.for"
grep -qF "57.295779513D0" "$src/hybda.for" && grep -qF ".0174532925199433D0" "$src/utmcal.for" ||
  { echo "the edits of the angle constants failed" >&2; exit 1; }
# the source list of vendor/hypoinverse/CMakeLists.txt
for f in hyp.for hybda.for hycmd.for hysta.for hydel.for hyate.for hyfmc.for hycal.for hyxmc.for \
  hycrh.for hycrt.for hystl.for hyopen.for hyinit.for hyphs.for hysou.for hytrl.for hyloc.for \
  hysol.for hysvd.f hytra.for hytrh.for hytrt.for hymag.for hyrep.for hylst.for hysum.for hyinp.for \
  hypro.for medwt.for utmcal.for hydelt.f hyedit.f hytime.f hybeg.f hypref.for hymagp.for linv.for \
  linvol.for hyfile.for hylinv.for hylin.for hycre.for hytre.for trvcon.for hydatum.for allsubs.f; do
  "$FC" "${flags[@]}" -I"$src" -J "$out/obj" -c "$src/$f" -o "$out/obj/${f%.*}.o"
done
"$FC" "${flags[@]}" "${link[@]}" -o "$out/hyp2000" "$out"/obj/*.o
echo "built $out/hyp2000"
