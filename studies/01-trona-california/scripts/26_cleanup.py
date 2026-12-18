# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Discard generated working tables after scoring. KEEP_TABLES=1 skips this step."""

from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
for name in ("scedc", "clean", "hypo", "nll", "grow", "hdd", "wfpol"):
    directory = OUT / f"tables_{name}"
    if directory.is_symlink():
        continue
    for table in (
        "events",
        "picks",
        "origins",
        "arrivals",
        "amplitudes",
        "magnitudes",
        "focal_mechanisms",
    ):
        (directory / f"{table}.pkl").unlink(missing_ok=True)
for name in ("dt_ct", "dt_ph2dt", "dt_cc", "dt_cc_null"):
    (OUT / f"{name}.pkl").unlink(missing_ok=True)
