# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Are the events that the operator doesn't have real? One more run of the best way without every fourth station: an
event of it is seen if two of its P and S waves were picked at the stations kept out, at the predicted times. And how
large they are: seis's local magnitudes, moved by one constant to the operator's.

Writes results/{kept_out,magnitude_shift}.csv."""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
import seis  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
from case import BEST, CENTRE, DAYS, KEPT_OUT, M_LAT, M_LON, MEASURED, OUT, SEEN, SEEN_PICKS, WAYS, span  # noqa: E402
from seis import source  # noqa: E402
from seis.core import traveltime  # noqa: E402

places, model = r.stations(), r.model()
cut = r.model_from_the_stations(places)
picker, options = WAYS[BEST]
options = dict(options) | {"min_picks": int(pd.read_csv(OUT / "min_picks.csv").set_index("way").min_picks[BEST])}
found = pickle.loads((MEASURED / "found.pkl").read_bytes())
warnings.simplefilter("ignore")


def picks_there(origins, picks, there):
    """How many P and S waves of each origin were picked at the stations `there` at the predicted times."""
    count = np.zeros(len(origins), int)
    for s in there.itertuples():
        far = np.hypot((origins.latitude - s.latitude) * M_LAT, (origins.longitude - s.longitude) * M_LON).to_numpy()
        for phase in "PS":
            times = picks.time[(picks.station == s.station) & (picks.phase_hint == phase)]
            if len(times):
                travel = np.array([float(traveltime.first_arrival(model, max(z, 100.0), d, phase)[0])
                                   for z, d in zip(origins.depth, far, strict=True)])
                off = r.seconds(origins.time, times) + travel[:, None]
                count += (np.abs(off) <= SEEN).any(axis=1)
    return count


rows, shifts = [], []
for day in DAYS:
    picks = r.picks(day, picker)
    have = places[places.station.isin([f.split(".")[1] for f in r.files(day)])]
    near = np.hypot((have.latitude - CENTRE[0]) * M_LAT, (have.longitude - CENTRE[1]) * M_LON)
    out = have.iloc[np.argsort(near.to_numpy())].iloc[KEPT_OUT]
    kept = ~picks.station.isin(out.station)
    ours = r.origins(hypo.locate(octo.associate(picks[kept], places, model, **options), places, cut))
    theirs = found[day]["theirs"]
    common = np.isin(np.arange(len(ours)), r.same(ours, theirs)[:, 0])
    seen = picks_there(ours, picks, out) >= SEEN_PICKS
    begin, end = (t.value / 1e9 for t in span(day))
    rng = np.random.default_rng(0)
    anywhen = pd.concat([ours.assign(time=pd.to_datetime(rng.uniform(begin, end, len(ours)), unit="s")) for _ in range(20)])
    chance = picks_there(anywhen, picks, out) >= SEEN_PICKS
    automatic = np.isin(np.arange(len(ours)), r.same(ours, r.published(day, "SED_auto_LQ_ALL"))[:, 0])
    full = found[day]["ours"]
    full_extra = full[~np.isin(np.arange(len(full)), found[day]["pairs"][:, 0])]
    again = np.isin(np.arange(len(ours)), r.same(ours, full_extra)[:, 0])  # extra events of the full run
    for name, which in (("the operator's too", common), ("extra", ~common)):
        rows.append({"day": day, "events": name, "stations_kept_out": len(out), "found_without_them": int(which.sum()),
                     "seen_there": int((which & seen).sum()), "seen_and_extra_in_the_full_run": int((which & seen & again).sum()),
                     "published_automatic_too": int((which & automatic).sum()),
                     "random_times_percent": 100 * chance.mean()})

    # magnitudes of all events of the best way, from the horizontal records with the response removed
    best = pickle.loads((MEASURED / "located" / f"{BEST}.pkl").read_bytes())[day]["located"]
    inventory, wood = seis.read_inventory(r.DATA / "stations.xml"), []
    for _, waveforms in r.windows(day, r.origins(best).time):
        ground = waveforms.select(channel="*[NE12]").remove_response(inventory, pre_filt=(0.5, 1.0, 35.0, 45.0), water_level=None)
        wood += [p.update(data=np.asarray(p.data, np.float32)) for p in source.wood_anderson(ground)]
    m = source.local_magnitudes(best, inventory, seis.Spool(wood)).magnitudes.query("magnitude_type == 'ML'")
    m = m[m.station_count >= 3].set_index("event_id").mag
    ours, theirs, pairs = found[day]["ours"], found[day]["theirs"], found[day]["pairs"]
    ml = ours.event_id.map(m).to_numpy(float)
    off = theirs.magnitude.to_numpy()[pairs[:, 1]] - ml[pairs[:, 0]]
    shifts.append({"day": day, "common": int(np.isfinite(off).sum()), "constant": np.nanmedian(off),
                   "spread": 1.4826 * np.nanmedian(np.abs(off - np.nanmedian(off)))})
    extra = ~np.isin(np.arange(len(ours)), pairs[:, 0])
    shifts[-1] |= {"extra": int(extra.sum()), "extra_with_magnitude": int(np.isfinite(ml[extra]).sum()),
                   "extra_median": np.nanmedian(ml[extra] + np.nanmedian(off)) if np.isfinite(ml[extra]).any() else np.nan}
r.write(pd.DataFrame(rows), "kept_out", 2)
r.write(pd.DataFrame(shifts), "magnitude_shift", 2)
