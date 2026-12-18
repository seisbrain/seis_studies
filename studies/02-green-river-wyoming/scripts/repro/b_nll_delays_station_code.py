# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Recheck B1 on station-code delays.

The Hypoinverse docstring says its delays have "the same form as nll.locate's delays" and both
docstrings say (station, phase, delay). Previously only a grid label worked,
NET_STA_LOC ("--" for an empty location). and a station code was silently ignored.
"""

import warnings

import seis.locate.nonlinloc as nll
from seis import core, examples
from seis.core import grid

ex = examples.load()
w0 = ex.catalog[0].picks[0].waveform_id
code, label = (
    w0.station_code,
    grid.station_label(w0.network_code, w0.station_code, w0.location_code or ""),
)


def run(delays):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tb = core.to_tables(
            nll.locate(ex.catalog[:1], ex.inventory, ex.model, delays=delays)
        )
    o = tb.origins.query("preferred").iloc[0]
    a = tb.arrivals[tb.arrivals.origin_id == o.resource_id].merge(
        tb.picks[["resource_id", "station"]].rename(columns={"resource_id": "pick_id"})
    )
    row = a[(a.station == code) & (a.phase == "P")].iloc[0]
    return f"RMS {o.standard_error:.4f} s, {code} P residual {row.time_residual:+.3f} s, time_correction {row.time_correction}, warnings {len(w)}"


print("no delays              :", run([]))
print(f"({code!r}, 'P', 0.5)   :", run([(code, "P", 0.5)]))
try:
    print("grid label:", run([(label, "P", 0.5)]))
except ValueError as exc:
    print("grid label rejected:", exc)
