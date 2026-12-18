#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build the oracle: HASH v1.2's own sample drivers hash_driver1 to hash_driver3, compiled
# from the HASH sources vendored in a local seis checkout, into build/hash/. The sources
# come from that checkout, never from data/: nothing downloaded is compiled or run.
#
#   SEIS_SOURCE=<seis checkout> bash scripts/40_build_hash_drivers.sh   (FC=... picks the compiler)
#
# The flags are those seis's scripts/build_reference.sh gives hash_seis (CMake Release, gfortran).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to a seis checkout; the drivers are built from its vendor/hash}"
src="$SEIS_SOURCE/vendor/hash"
FC="${FC:-gfortran}"
flags=(-std=legacy -fallow-argument-mismatch)
# Linked statically to the Fortran runtime where the platform allows, as seis does.
[ "$(uname)" = Darwin ] || flags+=(-static-libgfortran -static-libquadmath -static-libgcc)
out=build/hash
mkdir -p "$out"
common=(pol_subs.f station_subs.f uncert_subs.f util_subs.f)
build() {  # build DIR OPT NAME SUBS...: one driver with optimisation OPT into DIR
  local dir=$1 opt=$2 name=$3; shift 3
  local files=("$src/$name.f")
  for f in "$@" "${common[@]}"; do files+=("$src/$f"); done
  mkdir -p "$dir"
  "$FC" "$opt" "${flags[@]}" -o "$dir/$name" "${files[@]}"
}
# -O3 is the oracle; the -O0 build only measures how much the arithmetic alone moves results.
for b in "$out -O3" "$out/O0 -O0"; do
  set -- $b
  build "$1" "$2" hash_driver1 fmech_subs.f
  build "$1" "$2" hash_driver2 fmech_subs.f vel_subs.f
  build "$1" "$2" hash_driver3 fmamp_subs.f vel_subs.f
done
"$FC" --version | head -1 > "$out/compiler.txt"
