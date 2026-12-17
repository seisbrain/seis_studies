# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Read the SCEDC QuakeML (with arrivals) into one seis EventTables; save as parquet."""
import glob, time
from pathlib import Path
import pandas as pd
import seis.io as aio
from seis import core

files = sorted(glob.glob("data/scedc_events/ev_*.xml"))
t0 = time.time()
parts = [aio.read_events(f) for f in files]
print(f"read {len(files)} files in {time.time()-t0:.1f} s")
names = ["events", "origins", "picks", "arrivals", "amplitudes", "focal_mechanisms", "magnitudes"]
# No EventTables concatenation in seis: concatenate each table and rebuild.
tables = core.EventTables(**{n: pd.concat([getattr(p, n) for p in parts], ignore_index=True) for n in names})
out = Path("results/tables_scedc"); out.mkdir(parents=True, exist_ok=True)
for n in names:
    t = getattr(tables, n)
    t.to_pickle(out / f"{n}.pkl")
    print(n, t.shape)
