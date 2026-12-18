#!/usr/bin/env bash
# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
# The original programs' example data (see data/SOURCE.md), into data/<name>.
#   bash fetch_examples.sh DATADIR NAME...   (hash, hypoinverse, hypodd, growclust, nonlinloc)
# HASH and Hypoinverse come from seis's vendored copies; HypoDD's examples are fetched
# as data files only, never its code. A dataset is skipped when its folder holds a
# complete fetch of these same pinned versions; any other folder is fetched again.
set -euo pipefail
D="$1"; shift
UA='generic-research-client/1.0'
SEIS=https://raw.githubusercontent.com/seisbrain/seis/bbe14a08591c0b98bf95f18a02dc7ee951f35109
HDD=https://raw.githubusercontent.com/fwaldhauser/HypoDD/fb40407fb768cbdc23a11e27bc841f5d4a98abb7/examples
GC=53226cf7662ab5bab5db87138d1ae63227d4ba63    # GrowClust, last change to EXAMPLE (2024-10-17)
NLL=3eb0c1e5be11e3cc4229f1130d4d11c4699b31da   # NonLinLoc main on 2026-12-17
get() { curl -sSfL -A "$UA" --retry 3 --max-time 300 -o "$1" "$2"; }
STAMP="fetch_examples 2: $SEIS $HDD $GC $NLL"
for name in "$@"; do
  [ "$(cat "$D/$name/.fetched" 2>/dev/null)" = "$STAMP" ] && continue
  rm -rf "$D/$name"
  tmp="$D/.$name.part"; rm -rf "$tmp"; mkdir -p "$tmp"
  case "$name" in
    hash)
      for f in north1.phase north2.phase north3.amp north3.statcor north4.phase north5.simul \
               example1.inp example1.out example2.inp example2.out example3.inp example3.out \
               HASH_manual_v1.2.pdf scsn.reverse scsn.stations scsn.stations_5char \
               vz.socal vz.lab1 vz.north vz.sgm1 vz.vb1; do
        get "$tmp/$f" "$SEIS/vendor/hash/$f"; done ;;
    hypoinverse)
      for f in all2000seed.cal all2000seed.fmc allseed.sta gey4.del gey.crh readme testone.arc \
               testone.arc2 testone.hyp testone.phs testone.prt testone.prt2 testone.sum2; do
        get "$tmp/$f" "$SEIS/vendor/hypoinverse/testone/$f"; done ;;
    hypodd)
      common="dt.cc dt.ct event.dat event.sel hypoDD.inp hypoDD.inp.v1 hypoDD.loc hypoDD.log hypoDD.reloc hypoDD.res hypoDD.src hypoDD.sta ph2dt.inp ph2dt.log README station.dat station.sel"
      mkdir -p "$tmp/example1" "$tmp/example2"
      for f in $common El16.arc El16.pha vel3D.dat; do get "$tmp/example1/$f" "$HDD/example1/$f"; done
      for f in $common Calaveras.arc Calaveras.pha; do get "$tmp/example2/$f" "$HDD/example2/$f"; done ;;
    growclust)
      get "$tmp/growclust.tar.gz" "https://github.com/dttrugman/GrowClust/archive/$GC.tar.gz"
      tar xzf "$tmp/growclust.tar.gz" -C "$tmp" "GrowClust-$GC/EXAMPLE" && rm "$tmp/growclust.tar.gz"
      mv "$tmp/GrowClust-$GC" "$tmp/GrowClust" ;;
    nonlinloc)
      for d in obs run model original_output; do
        mkdir -p "$tmp/$d"
        curl -sSfL -A "$UA" --max-time 60 "https://api.github.com/repos/ut-beg-texnet/NonLinLoc/contents/nlloc_sample/$d?ref=$NLL" \
          | ${PYTHON:-python} -I -c "import json,sys; [print(x['name'], x['download_url']) for x in json.load(sys.stdin) if x['type']=='file' and not x['name'].endswith('.ods')]" \
          | while read -r f url; do
              if [ "$d" = original_output ]; then case "$f" in *.hyp|*.hdr) ;; *) continue ;; esac; fi
              get "$tmp/$d/$f" "$url"
            done
      done ;;
    *) echo "unknown dataset $name" >&2; exit 2 ;;
  esac
  echo "$STAMP" > "$tmp/.fetched"
  mv "$tmp" "$D/$name"
done
