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
# - build/hash/v1.2/O3-rays: diagnostic copies of the sample drivers at -O3. All three print the
#   uncertainties of the two planes in full too, and that of hash_driver3 the first trial's rays and
#   S/P ratios: hash_driver3.f has that print commented out ("view polarity data"); the copy enables
#   it and adds the station, network and channel, so that the rows can be joined. The unmodified
#   build stays the oracle, and 41_ checks that the copies print the same mechanisms.
#
# The flags of the -O3 builds are those seis's scripts/build_reference.sh gives hash_seis (CMake Release,
# gfortran, with the two per-file flags of seis's vendor/hash/CMakeLists.txt: vendor/README.md). The -O0
# builds and the two experiments on the optimisation level are HASH v1.2 without the per-file flags.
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
for n in 1 2 3; do
  edit "$out/src-v1.2-rays/hash_driver$n.f" \
    's/(\n     &          str_avg\(imult\),dip_avg\(imult\),rak_avg\(imult\)\n)/$1      print *,\x27VAR\x27,icusp,imult,var_est(1,imult),var_est(2,imult)\n/' \
    "      print *,'VAR',icusp,imult,var_est(1,imult),var_est(2,imult)"
done

common=(pol_subs.f uncert_subs.f util_subs.f)
compile() {  # compile SRC DIR NAME OPTS FILES...: one program, each file with OPTS and file_flags of it
  local s=$1 dir=$2 name=$3 opts f extra
  read -ra opts <<< "$4"
  shift 4
  mkdir -p "$dir/obj-$name"
  for f in "$@"; do
    read -ra extra <<< "$(file_flags "$f")"
    "$FC" "${opts[@]}" "${extra[@]}" "${flags[@]}" -c -o "$dir/obj-$name/${f%.f}.o" "$s/$f"
  done
  "$FC" "${flags[@]}" -o "$dir/$name" "$dir/obj-$name"/*.o
}
per_file() {  # seis's per-file flags
  case $1 in
    fmamp_subs.f) echo -fno-automatic ;;
    uncert_subs.f) echo -finit-integer=1 ;;
  esac
}
fmamp_O0() { if [ "$1" = fmamp_subs.f ]; then echo -O0; fi; }
no_flags() { :; }
build() {  # build SRC DIR OPTS NAME SUBS...: one program from SRC with the options OPTS into DIR
  local s=$1 dir=$2 opts=$3 name=$4
  shift 4
  file_flags() { no_flags; }
  if [ "$opts" = -O3 ]; then file_flags() { per_file "$1"; }; fi
  compile "$s" "$dir" "$name" "$opts" "$name.f" "$@" "${common[@]}"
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
drivers "$out/src-v1.2-rays" "$out/v1.2/O3-rays" -O3
file_flags() { fmamp_O0 "$1"; }
compile "$out/src-v1.2" "$out/v1.2/O3-fmamp-O0" hash_driver3 -O3 hash_driver3.f fmamp_subs.f vel_subs.f station_subs.f "${common[@]}"
"$FC" --version | head -1 > "$out/compiler.txt"
