# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/hypoinverse/`: Hypoinverse `testone` example

Downloaded by `scripts/fetch_examples.sh` from seis's vendored Hypoinverse 1.41 distribution (`vendor/hypoinverse/testone` of https://github.com/seisbrain/seis at commit `bbe14a0`): stations `allseed.sta`, crust model `gey.crh`, delays `gey4.del`, phases `testone.phs`, the control file `testone.hyp`, and the original's outputs `testone.arc`, `testone.arc2`, `testone.prt`, `testone.prt2` and `testone.sum2`, with the example's `readme`, `all2000seed.cal` and `all2000seed.fmc`.

Reference: Klein, F. W. (2002), User's guide to HYPOINVERSE-2000, USGS Open-File Report 02-171, doi:10.3133/ofr02171.

Terms: Hypoinverse is a US Government work in the public domain.
