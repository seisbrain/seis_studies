# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Read the SCEDC QuakeML (with arrivals) into one seis EventTables; save local pickles."""

import json, time
from pathlib import Path

import seis.io as sio
from seis import core

STUDY = Path(__file__).resolve().parents[1]
files = sorted((STUDY / "data/scedc_events").glob("ev_*.xml"))
t0 = time.time()
parts = [sio.read_events(f) for f in files]
print(f"read {len(files)} files in {time.time() - t0:.1f} s")
elapsed = time.time() - t0
tables = core.concat_tables(parts)
raw_picks = sum(path.read_bytes().count(b"<pick publicID=") for path in files)
names = [
    "events",
    "origins",
    "picks",
    "arrivals",
    "amplitudes",
    "focal_mechanisms",
    "magnitudes",
]
out = STUDY / "results/tables_scedc"
out.mkdir(parents=True, exist_ok=True)
(STUDY / "results/input.json").write_text(
    json.dumps(
        dict(
            xml_pick_elements=raw_picks,
            files=len(files),
            seconds=elapsed,
            counts={n: len(getattr(tables, n)) for n in names},
            old_commit="db759e8",
        ),
        indent=2,
    )
)
for n in names:
    t = getattr(tables, n)
    t.to_pickle(out / f"{n}.pkl")
    print(n, t.shape)
