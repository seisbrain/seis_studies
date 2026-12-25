# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Shared loading helpers for the Trona scripts."""

import inspect
from pathlib import Path
import numpy as np, pandas as pd
import seis
from seis import core

STUDY = ROOT = Path(__file__).resolve().parents[1]
OUT = (
    ROOT / "results"
)  # small CSV/JSON results are committed; tables (*.pkl) stay local
FIG = ROOT / "fig"
LAT0, LON0 = 35.76, -117.37
NAMES = [
    "events",
    "origins",
    "picks",
    "arrivals",
    "amplitudes",
    "focal_mechanisms",
    "magnitudes",
]

DATUM = 865.0  # m above sea level: median Hypoinverse depth datum (mean elevation of the closest stations)


def hk_model():
    """SCSN Hadley-Kanamori 1D model (Hadley & Kanamori 1977; Hutton et al. 2010), Vp/Vs 1.73,
    whose depths count from the local surface, DATUM above sea level."""
    vp = np.array([5500.0, 6300.0, 6700.0, 7800.0])
    return seis.LayeredModel(
        depth_min=np.array([0.0, 5500.0, 16000.0, 32000.0]) - DATUM, vp=vp, vs=vp / 1.73
    )


def inventory():
    return seis.read_inventory(str(ROOT / "data/stations_1deg.xml"))


def save_tables(t, name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        getattr(t, n).to_pickle(d / f"{n}.pkl")


def assert_defaults(function, **values):
    """The numbers that a check states are still the defaults of the seis function that the study called."""
    defaults = {k: p.default for k, p in inspect.signature(function).parameters.items()}
    assert {k: defaults[k] for k in values} == values, (function.__name__, {k: defaults[k] for k in values})


def load_tables(name):
    d = OUT / name
    return core.EventTables(**{n: pd.read_pickle(d / f"{n}.pkl") for n in NAMES})


def hypodd_table(catalog):
    """A row for each event that HypoDD was given: whether it was relocated, its new origin and the
    RMS residuals of its times (s), or the reason why it was not."""
    new = catalog.origins[catalog.origins.method_id.str.contains("hypodd", case=False, na=False)]
    columns = ["latitude", "longitude", "depth", "cluster"]
    table = catalog.events[["event_id"]].merge(new[["event_id", *columns, "comments"]], how="left")
    said = table.comments.map(lambda c: " ".join(c) if isinstance(c, (list, tuple)) else "")
    for kind in ("ct", "cc"):
        table[f"rms_{kind}"] = said.str.extract(rf"rms {kind} ([0-9.]+) s", expand=False).astype(float)
    left_out = catalog.events.comments.map(lambda c: " ".join(c or ()))
    table["why"] = left_out.str.extract(r"HypoDD: not relocated \((.*)\)", expand=False).to_numpy()
    table["relocated"] = table.latitude.notna()
    assert (table.relocated == table.why.isna()).all()
    return table.drop(columns="comments")


def growclust_table(catalog):
    """A row for each event that GrowClust was given: whether it was relocated, its new origin (else
    the one it had), its cluster and the RMS residuals of its P and S times (s)."""
    table = catalog.origins.query("preferred").reset_index(drop=True)
    table["relocated"] = table.method_id.str.contains("growclust")
    table["cluster_size"] = table.cluster_size.where(table.relocated, 1).astype(int)
    said = table.comments.map(lambda c: " ".join(c) if isinstance(c, (list, tuple)) else "")
    for phase in "PS":
        table[f"rms_{phase.lower()}"] = said.str.extract(rf"rms {phase} ([0-9.]+) s", expand=False).astype(float)
    return table


def xy(lat, lon):
    """km east and north of Trona (local flat projection)."""
    return (
        (np.asarray(lon) - LON0) * 111.19 * np.cos(np.radians(LAT0)),
        (np.asarray(lat) - LAT0) * 111.19,
    )


def comcat_id(event_id):
    """SCEDC resource id -> ComCat id (ci<number>)."""
    return "ci" + str(event_id).rsplit("eventid=", 1)[-1]


def _sdr_to_normal_slip(strike, dip, rake):
    s, d, r = np.radians([strike, dip, rake])
    # Aki & Richards (N, E, Down) convention
    n = np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])
    u = np.array(
        [
            np.cos(r) * np.cos(s) + np.sin(r) * np.cos(d) * np.sin(s),
            np.cos(r) * np.sin(s) - np.sin(r) * np.cos(d) * np.cos(s),
            -np.sin(r) * np.sin(d),
        ]
    )
    return n, u


def kagan_angle(sdr1, sdr2):
    from seis import source

    return source.kagan_angle(*sdr1, *sdr2)


def fault_lines():
    """CGS Fault Activity Map Quaternary faults (lon, lat arrays, name, age) in the region."""
    import json

    d = json.load(open(ROOT / "data/cgs_qfaults.geojson"))
    out = []
    for f in d["features"]:
        g = f["geometry"]
        p = f["properties"]
        if g is None:
            continue
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for c in parts:
            c = np.asarray(c)
            out.append(
                (c[:, 0], c[:, 1], p.get("FLT_NAME") or "", p.get("FLT_AGE") or "")
            )
    return out


def rotate(xk, yk, azimuth):
    """Along (azimuth, deg clockwise from north) and across (azimuth + 90) coordinates (km)."""
    a = np.radians(azimuth)
    return xk * np.sin(a) + yk * np.cos(a), xk * np.cos(a) - yk * np.sin(a)


def ruptures_2019():
    """Surface traces (top edges) of the USGS ShakeMap rupture models of the 2019 M6.4 and M7.1
    (from the ARIA ALOS-2 interferogram), as lists of (lon, lat) arrays."""
    import json

    out = []
    for f in ("rupture_2019_M7.1_us.json", "rupture_2019_M6.4_us.json"):
        d = json.load(open(ROOT / "data" / f))
        for poly in d["features"][0]["geometry"]["coordinates"]:
            for ring in poly:  # one ring per fault segment
                ring = np.asarray(ring)
                top = ring[ring[:, 2] == 0]
                if len(top) > 1:
                    out.append((f[13:17], top[:, 0], top[:, 1]))
    return out


def geology(local):
    def coords(lon, lat):
        return xy(lat, lon) if local else (lon, lat)

    return dict(
        faults=[
            [*coords(lon, lat), age == "HIS"] for lon, lat, _, age in fault_lines()
        ],
        ruptures=[coords(lon, lat) for _, lon, lat in ruptures_2019()],
    )


def pt_axes(strike, dip, rake):
    """P and T axis (azimuth, plunge) in degrees from a nodal plane (Aki & Richards, N-E-Down)."""
    n, u = _sdr_to_normal_slip(strike, dip, rake)
    out = []
    for v in ((n - u) / np.sqrt(2), (n + u) / np.sqrt(2)):  # P, T
        if v[2] < 0:
            v = -v
        out += [
            np.degrees(np.arctan2(v[1], v[0])) % 360,
            np.degrees(np.arcsin(np.clip(v[2], -1, 1))),
        ]
    return out  # p_az, p_pl, t_az, t_pl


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
            return {k: convert(v) for k, v in x.items()}
        if isinstance(x, float):
            return round(x, 8) if np.isfinite(x) else None
        return x

    (FIG / f"{name}.json").write_text(
        json.dumps(convert(values), allow_nan=False, separators=(",", ":"))
    )


def compact_times(frame):
    """Store recurring codes once. Neither relocator consumes individual pick ids."""
    frame = frame.drop(columns=["pick_id_1", "pick_id_2"], errors="ignore")
    for col in frame.select_dtypes(include="str"):
        frame[col] = frame[col].astype("category")
    return frame


def batches(size=32):
    """Read each requested event once, in chronological batches of complete files."""
    ids = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id.tolist()
    paths = sorted((ROOT / "data/waveforms/events").glob("req_*.mseed"))
    assert len(paths) == len(ids)
    for start in range(0, len(ids), size):
        patches = []
        for i, path in enumerate(paths[start : start + size], start):
            assert path.stem == f"req_{i // 50:03d}_{i % 50:03d}"
            patches.extend(seis.spool(str(path)))
        yield ids[start : start + size], seis.Spool(patches)


def without_clipped(spool, flags):
    """The records that `seis.source.clipped_traces` does not flag (the patches hold no gaps: its
    table has one row for each channel of each patch, in their order)."""
    kept = []
    for i, patch in enumerate(spool):
        bad = flags.clipped[flags.patch == i].to_numpy()
        kept.append(patch.select(channel=~bad) if bad.any() else patch)
    return seis.Spool(kept)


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


def band_passed(spool, low, high):
    """Every record filtered forward and back (four corners, no shift of phase) from zero at both
    ends, as ObsPy's `filter("bandpass", zerophase=True)` does. `pass_filter` pads the ends, and so
    takes no record of 27 samples or fewer, of which these files have some."""

    def both_ways(patch):
        for _ in range(2):
            patch = patch.tr.filter("bandpass", freqmin=low, freqmax=high)
            patch = patch.update(patch.data[..., ::-1])
        return patch

    return seis.Spool(both_ways(p) for p in spool)
