# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Spectral Mw of the 1995 and 2000 collapses from regional P and S (to 450 km, Boatwright spreading), against the
UUSS moment tensor of 2000 (Mw 4.27) and the ML of 1995 (5.2)."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import obspy
import seis
from seis import source
from common import (
    moment_tensor,
    DATA,
    EH_FULL_SCALE,
    OUT,
    clipped,
    load_tables,
    p_picks_with_phase,
    read_event_stream,
    tapered,
    uuss_model,
)
from seis import core
from seis.core import geo

tables, cid = load_tables()
inv = seis.read_inventory(
    str(DATA / "stations" / "collapses" / "stations_collapses.xml")
)
sta = (
    core.channel_table(inv)
    .drop_duplicates(["network", "station"])
    .set_index(["network", "station"])
)
MAXD = 450000.0
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
cat = cat.replace(picks=p_picks_with_phase(cat))
model = uuss_model()
out, caught = {}, []
for c in ("uu50109970", "uu50194715"):
    ev = next(e for e, x in cid.items() if x == c)
    one = cat.select([ev])
    st = read_event_stream(c)
    o = one.origins[one.origins.preferred].iloc[0]
    near = {
        k
        for k in sta.index
        if geo.gps2dist_azimuth(
            o.latitude, o.longitude, sta.loc[k].latitude, sta.loc[k].longitude
        )[0]
        <= MAXD
    }
    st = obspy.Stream([tr for tr in st if (tr.stats.network, tr.stats.station) in near])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        raw = st.select(channel="[HBES]H?").merge(fill_value=0)
        flags = clipped(raw, c)
        st = tapered(seis.spool(raw).demean("time"), None).to_obspy()
        clean = obspy.Stream([tr for tr, bad in zip(raw, flags, strict=True) if not bad])
        vel = (
            tapered(seis.spool(clean).demean("time"), None)
            .remove_response(
                inv, output="VEL", pre_filt=(0.05, 0.1, 8.0, 9.5), water_level=60
            )
            .load()
        )
        row = {
            "stations_in_stream": vel.get_channels().station.nunique(),
            "channels": sorted(set(vel.get_channels().channel)),
        }
        # the UU EH channels of 1995 and 2000 are 12-bit telemetry and clip (|counts| at ~950-1300 and ~2050-2100 for
        # hundreds of samples); the BH channels (broadband, 24-bit) do not
        near_peak = {}
        for tr in st.select(channel="EH?"):
            a = np.abs(tr.data.astype(float))
            near_peak[tr.id] = int((a >= 0.98 * a.max()).sum())
        row["eh_channels_with_over_20_samples_at_max"] = (
            f"{sum(v > 20 for v in near_peak.values())} of {len(near_peak)}"
        )
        row["eh_flags"] = {
            tr.id: bool(bad)
            for tr, bad in zip(raw, flags, strict=True)
            if tr.stats.channel.startswith("EH")
        }
        row["eh_full_scale"] = EH_FULL_SCALE[c]
        plain = source.clipped_traces(raw.select(channel="EH?"))
        row["flagged_eh_without_full_scale"] = int(plain.clipped.sum())
        # each raw EH channel's extremes (counts) and its samples within 2 % and within 20 % of its peak: a
        # clipped channel has thousands of the latter, as its largest values pile up where the telemetry stops
        row["eh_peaks"] = {
            tr.id: [
                int(np.min(tr.data)),
                int(np.max(tr.data)),
                *(int((np.abs(tr.data) >= share * np.abs(tr.data).max()).sum()) for share in (0.98, 0.8)),
            ]
            for tr in raw
            if tr.stats.channel.startswith("EH")
        }
        row["flagged_eh"] = sum(row["eh_flags"].values())
        row["flagged_near_peak"] = sum(
            row["eh_flags"][key] for key, n in near_peak.items() if n > 20
        )
        for sel, ph, wl in (
            ("all", "P", 10.0),
            ("BH only", "P", 10.0),
            ("all", "S", 15.0),
        ):
            v = vel if sel == "all" else vel.select(channel="BH?")
            sp = source.spectra(
                one, v, phase=ph, window_length=wl, frequency_min=0.1, frequency_max=8.0
            )
            for spread in ("r_power_n", "boatwright"):
                fits = source.fit_spectra(
                    one, inv, model, sp, settings={"geom_spread_model": spread}
                )
                p = source.source_parameters(fits)
                row[f"{ph}_{spread}_{sel}"] = {
                    "stations": sorted(set(fits.station)),
                    "spectra": int(sp.get_array("combined").sum()),
                    "fits_ok": int((fits.status == 0).sum()),
                    **(
                        {
                            k: float(p[k].iloc[0])
                            for k in ("mw", "fc", "stress_drop", "n_stations")
                        }
                        if len(p)
                        else {}
                    ),
                }
        wa = source.wood_anderson(vel)
        ml = source.local_magnitudes(one, inv, wa).catalog
        m = ml.magnitudes[ml.magnitudes.method_id.astype(str).str.contains("seis")]
        row["ml_seis"] = float(m.magnitude.iloc[0]) if len(m) else None
        row["ml_seis_stations"] = int(m.station_count.iloc[0]) if len(m) else None
        new = ml.amplitudes[~ml.amplitudes.resource_id.isin(one.amplitudes.resource_id)]
        row["ml_seis_channels"] = sorted(f"{a.station}.{a.channel}" for a in new.itertuples())
    caught += [(x.category.__name__, str(x.message)[:200]) for x in w]
    out[c] = row
out["tdmt_2000"] = moment_tensor("uu50194715")
out["tdmt_2000_mw"] = out["tdmt_2000"]["mw"]
out["warnings"] = sorted(set(caught))[:12]
(OUT / "source_collapses.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
