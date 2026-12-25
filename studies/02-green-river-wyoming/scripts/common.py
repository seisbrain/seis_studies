# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Shared paths and helpers for the Green River trona case study."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import seis

GR = Path(__file__).resolve().parents[1]  # the study folder
DATA = GR / "data"
OUT = GR / "results"  # small CSV/JSON results are committed; tables (*.pkl) stay local
FIG = GR / "fig"
FIG.mkdir(parents=True, exist_ok=True)

# Study box (see report section 1)
BOX = dict(lat=(41.35, 41.85), lon=(-110.10, -109.50))
CENTER = (41.60, -109.80)
# Detailed window: from the installation of UU.GAWY (closest station) onwards
DETAIL_START = pd.Timestamp("2018-08-16")

# Mine sites: MSHA Mines.txt (mine id, name, operator, lat, lon) -- see data/SOURCE.md
MINES = pd.DataFrame(
    [
        ("4800152", "WE Soda Westvaco", 41.620833, -109.811389),
        ("4800154", "Sisecam Big Island", 41.720556, -109.682778),
        ("4800155", "Tata Chemicals", 41.591389, -109.755),
        ("4801295", "American Soda (Solvay)", 41.501389, -109.7575),
    ],
    columns=["mine_id", "name", "latitude", "longitude"],
)
# Granger (WE Soda, formerly TG/FMC/Genesis Granger) has no usable MSHA coordinate; OSM way 223617044
MINES = pd.concat(
    [MINES, pd.DataFrame([("osm223617044", "WE Soda Granger", 41.6743, -109.8989)], columns=MINES.columns)],
    ignore_index=True,
)


def km_xy(lat, lon, lat0=CENTER[0], lon0=CENTER[1]):
    """Local flat-earth east/north in km from the centre."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    return (lon - lon0) * 111.195 * np.cos(np.radians(lat0)), (lat - lat0) * 111.195


def permit_polygons():
    """WDEQ trona permit-area polygons (lon, lat rings) with their mine names."""
    import json

    d = json.loads((DATA / "wsgs" / "q5.geojson").read_text())
    out = []
    for f in d["features"]:
        p = f["properties"]
        if p.get("MINERAL") != "Trona":
            continue
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        name = (p.get("MINE") or "").strip() or p["COMPANY"].strip()
        out.append((p["PERMIT"], name.strip(), p["COMPANY"], [np.asarray(poly[0]) for poly in polys]))
    return out


def in_polygon(lon, lat, ring):
    """Ray-casting point in polygon."""
    from matplotlib.path import Path as MPath

    return MPath(ring).contains_points(np.column_stack([lon, lat]))


def uuss_model(datum=1990.0):
    """UUSS 'Wasatch Front' 1D model (quake.utah.edu, Location computation 1981-2012), Vp/Vs 1.74.

    Its top is at the surface, ``datum`` (m above sea level): the depths are in m below sea level.
    """
    tops = np.array([0.0, 1400.0, 15500.0, 25400.0, 42000.0]) - datum
    vp = np.array([3400.0, 5900.0, 6400.0, 7500.0, 7900.0])
    return seis.LayeredModel(depth_min=tops, vp=vp, vs=vp / 1.74)


def load_tables():
    import pickle

    d = pickle.load(open(OUT / "tables_uu.pkl", "rb"))
    return d["tables"], d["comcat_id"]


def moment_tensor(comcat_id):
    """The fields of the event's UU moment tensor in its ComCat detail file: moment (N m), Mw, the P
    axis (degrees) and the principal values (N m)."""
    detail = json.loads((DATA / "comcat" / "detail" / f"{comcat_id}.geojson").read_text())
    (product,) = detail["properties"]["products"]["moment-tensor"]
    p = product["properties"]
    m0 = float(p["scalar-moment"])
    return {
        "source": product["source"], "m0": m0, "mw": round(2 / 3 * (np.log10(m0) - 9.1), 2),
        "p_azimuth": float(p["p-axis-azimuth"]), "p_plunge": float(p["p-axis-plunge"]),
        "principal_values": [float(p[f"{k}-axis-length"]) for k in "tnp"], "inversion_type": p["inversion-type"],
    }


def load_inventory():
    return seis.read_inventory(str(DATA / "stations" / "picks" / "stations_picks.xml"))


def picked_first(inv, picks):
    """The channels of ``inv``, those with picks first and of them the newest: a travel-time grid is of
    one place, the first listed of its station, and seis refuses it for picks of a sensor elsewhere."""
    from seis import core

    key = ["network", "station", "location", "channel"]
    channels = core.channel_table(inv)
    picked = pd.MultiIndex.from_frame(channels[key]).isin(pd.MultiIndex.from_frame(picks[key]))
    return channels.assign(picked=picked).sort_values(
        ["picked", "time_min"], ascending=False, kind="stable").drop(columns="picked")


def load_wf_inventory():
    return seis.read_inventory(str(DATA / "stations" / "waveforms" / "stations_waveforms.xml"))


def p_picks_with_phase(tables):
    """UUSS picks carry no phase hint; take it from their arrivals.

    It joins the arrivals of every origin, so in a catalog with two origins per
    event (after Hypoinverse) a pick appears twice. EventTables keeps the first of
    each repeated pick, so tables built from the result are not affected;
    15_polarity_mechanisms.py, which counted the joined rows, now joins only the
    preferred origin's arrivals.
    """
    p = tables.picks.merge(tables.arrivals[["pick_id", "phase"]].rename(columns={"pick_id": "resource_id"}), how="left")
    p["phase_hint"] = p["phase_hint"].where(p["phase_hint"] != "", p["phase"].fillna(""))
    return p.drop(columns="phase")


def read_event_stream(comcat_id):
    """An event's records, as ObsPy's stream (its `merge` fills gaps with zeros)."""
    import obspy

    f = DATA / "waveforms" / f"{comcat_id}.mseed"
    if not f.exists() or f.stat().st_size == 0:
        return None
    # network XH's records of 1995 are left out: the archive holds their decimals (float32) as
    # integers, values near +/-1e9 that are no counts (data/SOURCE.md)
    return obspy.Stream([tr for tr in obspy.read(str(f)) if tr.stats.network != "XH"])


def one_sensor(stream):
    """The records without the second sensor of HTU (location 02), the one station with two: pickers and
    polarities take one sensor of a station."""
    import obspy

    return obspy.Stream([tr for tr in stream if (tr.stats.station, tr.stats.location) != ("HTU", "02")])


# The analog telemetry of the EH channels stops at 934 counts or more in 1995 and at 1,883 or more in 2000,
# by the channel: there the largest values pile up (eh_peaks in results/source_collapses.json). These limits
# are a little below. Noise lies on top of the clipped records, so they have no flat part.
EH_FULL_SCALE = {"uu50109970": 900.0, "uu50194715": 1850.0}


def clipped(stream, comcat_id):
    """Whether each record (raw counts) is clipped."""
    from seis import source

    telemetry = stream.select(channel="EH?") if comcat_id in EH_FULL_SCALE else []
    others = [tr for tr in stream if not any(tr is x for x in telemetry)]
    bad = {}
    for records, full_scale in (telemetry, EH_FULL_SCALE.get(comcat_id)), (others, None):
        if len(records):
            flags = source.clipped_traces(records, full_scale=full_scale).clipped
            bad |= {tr.id: bool(x) for tr, x in zip(records, flags, strict=True)}
    return [bad[tr.id] for tr in stream]


def tapered(spool, max_length=1.0):
    """Every record with its ends tapered over 5 % of its length, `max_length` (s) at most, as
    ObsPy's `taper(0.05, max_length=max_length)` does, whose tapers of n samples span n - 1 steps."""
    def taper(patch):
        time = patch.get_coord("time")
        rate = np.timedelta64(1, "s") / time.step
        samples = int(len(time) * 0.05)
        if max_length is not None:
            samples = min(samples, int(max_length * rate))
        # A taper of one sample sets the end to zero; seis takes no taper of length zero.
        return patch.taper(time=(max(samples - 1, 0.001) / rate, "s")) if samples else patch

    return seis.Spool(taper(p) for p in spool if p.size)


def plot_data(name, **values):
    """Write only drawing inputs. Convert missing measurements to JSON null."""
    import json

    def convert(x):
        if isinstance(x, (np.ndarray, pd.Series, pd.Index)):
            return convert(x.tolist())
        if isinstance(x, np.generic):
            return convert(x.item())
        if isinstance(x, (list, tuple)):
            return [convert(v) for v in x]
        if isinstance(x, dict):
            return {k:convert(v) for k,v in x.items()}
        if isinstance(x, float):
            if not np.isfinite(x):
                return None
            return round(x, 8) if abs(x) >= 1e-3 else float(f"{x:.6g}")  # spectra are of 1e-4 m s and less
        return x

    (FIG / f"{name}.json").write_text(json.dumps(convert(values), allow_nan=False, separators=(",",":")))
