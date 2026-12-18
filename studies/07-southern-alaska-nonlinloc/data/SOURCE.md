# Data sources

The study reads the datasets below from `data/<name>/`. `scripts/00_fetch_data.sh` (the first step of `scripts/run_all.sh`) downloads each one into that folder unless it is there, with a generic user agent. Downloads are data only: they are never committed and never executed, and Python reads them with `-I`. The run itself read copies made on 2026-12-17 by the same scripts or from the same sources.

## `data/nonlinloc/`: NonLinLoc sample: the 2018 Anchorage earthquake (M 7.1; the sample's file names say mww70) and six aftershocks

Downloaded by `scripts/fetch_examples.sh` from https://github.com/ut-beg-texnet/NonLinLoc (formerly alomax/NonLinLoc; `nlloc_sample/` at commit 3eb0c1e5be11e3cc4229f1130d4d11c4699b31da, the head of `main` on 17 December 2026, through the GitHub contents API): `obs/` (picks and station coordinates), `run/nlloc_sample.in`, `model/` (the Silwal & Tape layered model's grid headers and buffers) and the original's `original_output/*.hyp` and `*.hdr`. Spreadsheets (`.ods`) are left out.

References: Lomax, A., Virieux, J., Volant, P., & Berge-Thierry, C. (2000), in Advances in Seismic Event Location, 101–134, doi:10.1007/978-94-015-9536-0_5; Silwal, V., & Tape, C. (2016), Seismic moment tensors and estimated uncertainties in southern Alaska, JGR Solid Earth 121(4), doi:10.1002/2015JB012588.

Terms: NonLinLoc is distributed under the GNU General Public License v3.0.
