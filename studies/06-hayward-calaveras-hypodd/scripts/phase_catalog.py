# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The events and picks of a HypoDD phase file as a catalog, which hdd.ph2dt_differential_times takes."""

import pandas as pd
from seis import core


def catalog_of(events, picks):
    """The events and picks of a phase file as a catalog: a weight of the file is that of an arrival."""
    ids, of = events.id.astype(str), picks.event_id.astype(str)
    start = pd.Series(core.times.from_seconds(events.time), index=ids)
    pick_ids = "pick/" + picks.index.astype(str)
    return core.to_tables(
        dict(
            events=pd.DataFrame(dict(event_id=ids)),
            origins=pd.DataFrame(
                dict(
                    event_id=ids,
                    resource_id="origin/" + ids,
                    preferred=True,
                    time=start.array,
                    latitude=events.latitude,
                    longitude=events.longitude,
                    depth=events.depth,
                )
            ),
            picks=pd.DataFrame(
                dict(
                    event_id=of,
                    resource_id=pick_ids,
                    station=picks.station,
                    phase_hint=picks.phase,
                    time=start[of].array + pd.to_timedelta(picks.time, unit="s").array,
                )
            ),
            arrivals=pd.DataFrame(
                dict(
                    event_id=of,
                    origin_id="origin/" + of,
                    pick_id=pick_ids,
                    phase=picks.phase,
                    time_weight=picks.weight,
                )
            ),
        )
    )
