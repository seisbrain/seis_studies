#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build the oracles from the HASH sources vendored in a local seis checkout, into build/hash/.
# The sources come from that checkout, never from data/: nothing downloaded is compiled or run.
#
#   SEIS_SOURCE=<seis checkout> bash scripts/40_build_hash_drivers.sh   (FC=... picks the compiler)
#
# seis changed two of HASH v1.2's include files (its vendor/README.md, "Modifications"):
# vel.inc's takeoff tables (0-39 km depth in 3 km steps and 0-200 km distance, extended to
# 0-100 km and 0-300 km in 2 km steps) and param.inc's npick0 (500, raised to 1000). The v1.2
# builds put both back:
#
# - build/hash/v1.2/O3 and O0: HASH's own sample drivers hash_driver1 to hash_driver3 and seis's
#   driver hash_seis, with v1.2's include files, at -O3 (the oracle) and -O0;
# - build/hash/v1.2-rot5/O3: the sample drivers with rot.inc's smallest grid spacing at 5 degrees
#   instead of seis's 2 (seis does not record which of rot.inc's choices v1.2 had active; the
#   examples search a 5-degree grid, so the choice should change nothing, and 41_ checks that);
# - build/hash/seis/O3 and O0: hash_seis with seis's include files, as seis's
#   scripts/build_reference.sh builds it, at -O3 and -O0;
# - build/hash/v1.2/O3-fmamp-O0 and O3-init-zero: hash_driver3 at -O3 with fmamp_subs.f alone
#   at -O0, and at -O3 with local variables set to zero (-finit-local-zero), two experiments on
#   example 3's dependence on the optimisation level;
# - build/hash/v1.2/O3-rays: a diagnostic copy of hash_driver3 at -O3 that prints the first trial's
#   rays and S/P ratios. hash_driver3.f has that print commented out ("view polarity data"); the
#   copy enables it and adds the station, network and channel, so that the rows can be joined.
#   The unmodified build stays the oracle, and 41_ checks that the copy prints the same mechanisms;
# - build/hash/v1.2/O3-flags: the sample drivers and hash_seis at -O3 with the two per-file flags
#   seis PR #47 added to vendor/hash/CMakeLists.txt after bbe14a0 (fmamp_subs.f -fno-automatic,
#   uncert_subs.f -finit-integer=1); 41_ checks that they print what the builds without them print.
#
# The flags are those seis's scripts/build_reference.sh gives hash_seis at bbe14a0 (CMake Release,
# gfortran), the commit the study ran, without PR #47's per-file flags except in O3-flags.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to a seis checkout; the drivers are built from its vendor/hash}"
src="$SEIS_SOURCE/vendor/hash"
FC="${FC:-gfortran}"
flags=(-std=legacy -fallow-argument-mismatch)
# Linked statically to the Fortran runtime where the platform allows, as seis does.
[ "$(uname)" = Darwin ] || flags+=(-static-libgfortran -static-libquadmath -static-libgcc)
out=build/hash
rm -rf "$out"
mkdir -p "$out"

edit() {  # edit FILE PERL-EXPRESSION CHECK: an in-place edit that must leave CHECK in FILE
  perl -0pi -e "$2" "$1"
  grep -qF -- "$3" "$1" || { echo "the edit of $1 failed: no '$3'" >&2; exit 1; }
}
sources() {  # sources DIR: a copy of seis's vendored HASH sources
  mkdir -p "$1"
  cp "$src"/*.f "$src"/*.inc "$1"/
}
sources "$out/src-seis"
sources "$out/src-v1.2"
edit "$out/src-v1.2/vel.inc" 's/parameter\(nx0=151,nd0=51,nindex=10\)/parameter(nx0=101,nd0=14,nindex=10)/' \
  "parameter(nx0=101,nd0=14,nindex=10)"
edit "$out/src-v1.2/vel.inc" 's/parameter\(dep1=0,dep2=100,dep3=2\)/parameter(dep1=0,dep2=39,dep3=3)/' \
  "parameter(dep1=0,dep2=39,dep3=3)"
edit "$out/src-v1.2/vel.inc" 's/parameter\(del1=0,del2=300,del3=2\)/parameter(del1=0,del2=200,del3=2)/' \
  "parameter(del1=0,del2=200,del3=2)"
edit "$out/src-v1.2/param.inc" 's/npick0=1000,/npick0=500,/' "npick0=500,"
sources "$out/src-v1.2-rot5"
cp "$out/src-v1.2/vel.inc" "$out/src-v1.2/param.inc" "$out/src-v1.2-rot5/"
edit "$out/src-v1.2-rot5/rot.inc" 's/\n      parameter \(dang0=2\.0,ncoor=472410\)/\n      parameter (dang0=5.0,ncoor=31032)/' \
  "      parameter (dang0=5.0,ncoor=31032)"
mkdir -p "$out/src-v1.2-rays"
cp "$out/src-v1.2"/*.f "$out/src-v1.2"/*.inc "$out/src-v1.2-rays/"
edit "$out/src-v1.2-rays/hash_driver3.f" \
  's/\nc      do k=1,npol\nc        print \*,k,p_azi_mc\(k,1\),p_the_mc\(k,1\),p_pol\(k\),sp_ratio\(k\)\nc      end do\n/\n      do k=1,npol\n        print *,\x27RAY\x27,k,\x27 \x27,sname(k),\x27 \x27,snet(k),\x27 \x27,scomp(k),\n     &    p_azi_mc(k,1),p_the_mc(k,1),p_pol(k),sp_ratio(k)\n      end do\n/' \
  "        print *,'RAY',k,' ',sname(k),' ',snet(k),' ',scomp(k),"

common=(pol_subs.f uncert_subs.f util_subs.f)
build() {  # build SRC DIR OPTS NAME SUBS...: one program from SRC with the options OPTS into DIR
  local s=$1 dir=$2 name=$4 opts files
  read -ra opts <<< "$3"
  shift 4
  files=("$s/$name.f")
  for f in "$@" "${common[@]}"; do files+=("$s/$f"); done
  mkdir -p "$dir"
  "$FC" "${opts[@]}" "${flags[@]}" -o "$dir/$name" "${files[@]}"
}
drivers() {  # drivers SRC DIR OPT: the three sample drivers
  build "$1" "$2" "$3" hash_driver1 fmech_subs.f station_subs.f
  build "$1" "$2" "$3" hash_driver2 fmech_subs.f vel_subs.f station_subs.f
  build "$1" "$2" "$3" hash_driver3 fmamp_subs.f vel_subs.f station_subs.f
}
seis_driver() {  # seis_driver SRC DIR OPT: hash_seis, from the files seis's CMakeLists.txt names
  build "$1" "$2" "$3" seis_driver fmech_subs.f fmamp_subs.f vel_subs.f
  mv "$2/seis_driver" "$2/hash_seis"
}
for opt in O3 O0; do
  drivers "$out/src-v1.2" "$out/v1.2/$opt" "-$opt"
  seis_driver "$out/src-v1.2" "$out/v1.2/$opt" "-$opt"
  seis_driver "$out/src-seis" "$out/seis/$opt" "-$opt"
done
drivers "$out/src-v1.2-rot5" "$out/v1.2-rot5/O3" -O3
build "$out/src-v1.2" "$out/v1.2/O3-init-zero" "-O3 -finit-local-zero" hash_driver3 fmamp_subs.f vel_subs.f station_subs.f
build "$out/src-v1.2-rays" "$out/v1.2/O3-rays" -O3 hash_driver3 fmamp_subs.f vel_subs.f station_subs.f
mixed="$out/v1.2/O3-fmamp-O0"
mkdir -p "$mixed/obj"
for f in hash_driver3.f fmamp_subs.f vel_subs.f station_subs.f "${common[@]}"; do
  opt=-O3
  [ "$f" = fmamp_subs.f ] && opt=-O0
  "$FC" "$opt" "${flags[@]}" -c -o "$mixed/obj/${f%.f}.o" "$out/src-v1.2/$f"
done
"$FC" "${flags[@]}" -o "$mixed/hash_driver3" "$mixed"/obj/*.o
pr47() {  # pr47 NAME SUBS...: NAME at -O3 into build/hash/v1.2/O3-flags with seis PR #47's per-file flags
  local dir="$out/v1.2/O3-flags" name=$1 f extra
  shift
  mkdir -p "$dir/obj-$name"
  for f in "$name.f" "$@" "${common[@]}"; do
    extra=()
    [ "$f" = fmamp_subs.f ] && extra=(-fno-automatic)
    [ "$f" = uncert_subs.f ] && extra=(-finit-integer=1)
    "$FC" -O3 "${extra[@]}" "${flags[@]}" -c -o "$dir/obj-$name/${f%.f}.o" "$out/src-v1.2/$f"
  done
  "$FC" "${flags[@]}" -o "$dir/$name" "$dir/obj-$name"/*.o
}
pr47 hash_driver1 fmech_subs.f station_subs.f
pr47 hash_driver2 fmech_subs.f vel_subs.f station_subs.f
pr47 hash_driver3 fmamp_subs.f vel_subs.f station_subs.f
pr47 seis_driver fmech_subs.f fmamp_subs.f vel_subs.f
mv "$out/v1.2/O3-flags/seis_driver" "$out/v1.2/O3-flags/hash_seis"
"$FC" --version | head -1 > "$out/compiler.txt"
