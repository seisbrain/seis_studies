#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# Build an experiment, not the oracle: the original GrowClust with every real promoted to double
# precision, from the sources vendored in a local seis checkout, into build/growclust_f64/.
# The oracle itself is seis's reference build of growclust (SEIS_BIN_DIR). The sources come from
# that checkout, never from data/: nothing downloaded is compiled or run.
#
#   SEIS_SOURCE=<seis checkout> bash scripts/40_build_growclust_f64.sh   (FC=... picks the compiler)
#
# Needs perl and a Fortran compiler. The promotion needs the two edits seis's own test build makes
# (crates/seis-growclust/tests/common/mod.rs, oracle_f64): LAYERTRACE's real*4 arguments become
# default reals, and TIMER, which calls etime with real*4 arguments, does nothing. The flags are
# the oracle's (seis's reference build: CMake Release, -O3, and -mcmodel=medium on x86-64 Linux),
# so that the precision is the only difference from it.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEIS_SOURCE:?set SEIS_SOURCE to a seis checkout; the build uses its vendor/growclust/SRC}"
FC="${FC:-gfortran}"
out=build/growclust_f64
rm -rf "$out" && mkdir -p "$out"
files=(grow_params.f90 input_subs.f90 vel_subs.f90 stats_subs.f90 growclust.f90)
for f in "${files[@]}"; do cp "$SEIS_SOURCE/vendor/growclust/SRC/$f" "$out/"; done
# perl, not sed -i, so that the edits run the same on Linux and macOS
perl -pi -e 's/real\*4 p1,h1,utop1,ubot1,dx1,dt1/real p1,h1,utop1,ubot1,dx1,dt1/;
             s/dx1=sngl\(dx\)/dx1=dx/; s/dt1=sngl\(dt\)/dt1=dt/' "$out/vel_subs.f90"
perl -0pi -e 's/^      subroutine TIMER\n.*?end subroutine TIMER/      subroutine TIMER\n      return\n      end subroutine TIMER/ms' \
  "$out/stats_subs.f90"
if grep -q 'real\*4 p1\|sngl(d' "$out/vel_subs.f90" || grep -q etime "$out/stats_subs.f90"; then
  echo "the edits for double precision did not apply: did seis's vendored GrowClust change?" >&2
  exit 1
fi
flags=(-O3 -fdefault-real-8 -fdefault-double-8)
case "$(uname -s)-$(uname -m)" in Linux-x86_64 | Linux-amd64) flags+=(-mcmodel=medium) ;; esac
(cd "$out" && "$FC" "${flags[@]}" -o growclust_f64 "${files[@]}")
echo "${flags[*]}" > "$out/flags.txt"
"$FC" --version | head -1 > "$out/compiler.txt"
