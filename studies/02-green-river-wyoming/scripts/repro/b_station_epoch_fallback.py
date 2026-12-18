# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Recheck B2, a missing location epoch with a unique station position.


UUSS QuakeML labels its pre-2013 picks with location "01", while the station's channels then had location "" (the
"01" channels start in 2013 and later moved a few metres). Here station S000 of the example gets an epoch with
location "" before the cut, and one with location "01" after it, at the same place for a year and then 30 m north; the first event's picks say "01"."""

import copy
import warnings

import obspy
import seis.locate.hypoinverse as hypo
from seis import core, examples

ex = examples.load()
tables = core.to_tables(ex.catalog)
times = tables.picks.groupby("event_id").time.min().sort_values()
first = times.index[0]
cut = obspy.UTCDateTime(times.iloc[0] + (times.iloc[1] - times.iloc[0]) / 2)
inv = ex.inventory.copy()
for net in inv:
    for sta in net:
        if sta.code != "S000":
            continue
        new = []
        for ch in sta.channels:
            a, b, c2 = copy.deepcopy(ch), copy.deepcopy(ch), copy.deepcopy(ch)
            a.location_code, a.start_date, a.end_date = (
                "",
                obspy.UTCDateTime(1990, 1, 1),
                cut,
            )
            b.location_code, b.start_date, b.end_date = "01", cut, cut + 86400 * 365
            c2.location_code, c2.start_date, c2.end_date = "01", cut + 86400 * 365, None
            for c, dlat in ((a, 0.0), (b, 0.0), (c2, 0.00027)):
                c.latitude, c.longitude, c.elevation, c.depth = (
                    sta.latitude + dlat,
                    sta.longitude,
                    sta.elevation,
                    0.0,
                )
            new += [a, b, c2]
        sta.channels = new
one = tables.select([first])
picks = one.picks.copy()
picks.loc[picks.station == "S000", "location"] = "01"
d = one.as_dict()
d["picks"] = picks
one = core.EventTables(**d)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = hypo.locate(one, inv, ex.model)
arr = out.arrivals.merge(
    out.picks[["resource_id", "station"]].rename(columns={"resource_id": "pick_id"})
)
print(
    "S000 picks:",
    int((picks.station == "S000").sum()),
    "S000 arrivals:",
    int((arr.station == "S000").sum()),
)
for x in w:
    print(x.category.__name__, str(x.message)[:300])
