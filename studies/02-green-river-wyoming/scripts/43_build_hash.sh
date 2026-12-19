#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build the HASH oracle, hash_seis, into build/hash: seis's driver around HASH v1.2's unchanged
# subroutines, from the seis checkout the study ran (SEIS_SOURCE, vendor/hash), with the files and
# flags of seis's CMake Release build (vendor/hash/CMakeLists.txt, cmake/SeisCompilers.cmake: -O3
# -std=legacy -fallow-argument-mismatch, static runtimes) and the two per-file flags seis#47 added
# after the study's commit: -fno-automatic for fmamp_subs.f and -finit-integer=1 for uncert_subs.f.
# HASH reads two locals there before it sets them; with the flags its output is the same at every
# optimisation level (seis#47). The Fortran is not changed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to the seis checkout at the commit the study ran (REPRODUCE.md)}"
src="$SEIS_SOURCE/vendor/hash"
FC="${FC:-gfortran}"
flags=(-O3 -std=legacy -fallow-argument-mismatch)
link=()
[ "$(uname)" = Darwin ] || link=(-static-libgfortran -static-libquadmath -static-libgcc)
out=build/hash
rm -rf "$out"
mkdir -p "$out/obj"
for f in fmech_subs fmamp_subs pol_subs uncert_subs util_subs vel_subs seis_driver; do
  extra=()
  [ "$f" = fmamp_subs ] && extra=(-fno-automatic)
  [ "$f" = uncert_subs ] && extra=(-finit-integer=1)
  (cd "$src" && "$FC" "${flags[@]}" "${extra[@]}" -J "$OLDPWD/$out/obj" -c "$f.f" -o "$OLDPWD/$out/obj/$f.o")
done
"$FC" "${flags[@]}" "${link[@]}" -o "$out/hash_seis" "$out"/obj/*.o
echo "built $out/hash_seis"
