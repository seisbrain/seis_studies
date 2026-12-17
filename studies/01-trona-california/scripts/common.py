# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Shared loading helpers for the Trona scripts."""
from pathlib import Path
import numpy as np, pandas as pd
import seis
from seis import core
from seis.core import velocity, select

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"  # small CSV/JSON results are committed; tables (*.pkl) stay local
FIG = ROOT / "fig"
LAT0, LON0 = 35.76, -117.37
NAMES = ["events", "origins", "picks", "arrivals", "amplitudes", "focal_mechanisms", "magnitudes"]

DATUM = 865.0  # m above sea level: median Hypoinverse depth datum (mean elevation of the closest stations)

def hk_model(top=-DATUM):
    """SCSN Hadley-Kanamori 1D model (Hadley & Kanamori 1977; Hutton et al. 2010), Vp/Vs 1.73,
    hung from `top` (m below sea level; default the local surface, 865 m above sea level), as
    Hypoinverse hangs it from its depth datum. Hypoinverse does not depend on `top`."""
    vp = np.array([5500.0, 6300.0, 6700.0, 7800.0])
    return velocity.layered_model(np.array([0.0, 5500.0, 16000.0, 32000.0]) + top, vp, vp / 1.73)

def inventory():
    return seis.read_inventory(str(ROOT / "data/stations_1deg.xml"))

def save_tables(t, name):
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        getattr(t, n).to_pickle(d / f"{n}.pkl")

def load_tables(name):
    d = OUT / name
    return core.EventTables(**{n: pd.read_pickle(d / f"{n}.pkl") for n in NAMES})

def xy(lat, lon):
    """km east and north of Trona (local flat projection)."""
    return ((np.asarray(lon) - LON0) * 111.19 * np.cos(np.radians(LAT0)),
            (np.asarray(lat) - LAT0) * 111.19)

def comcat_id(event_id):
    """SCEDC resource id -> ComCat id (ci<number>)."""
    return "ci" + str(event_id).rsplit("eventid=", 1)[-1]

def _sdr_to_normal_slip(strike, dip, rake):
    s, d, r = np.radians([strike, dip, rake])
    # Aki & Richards (N, E, Down) convention
    n = np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])
    u = np.array([np.cos(r) * np.cos(s) + np.sin(r) * np.cos(d) * np.sin(s),
                  np.cos(r) * np.sin(s) - np.sin(r) * np.cos(d) * np.cos(s),
                  -np.sin(r) * np.sin(d)])
    return n, u

def kagan_angle(sdr1, sdr2):
    """Minimum 3-D rotation (degrees) between two double couples (Kagan 1991),
    from the principal-axis frames (T, N, P) and the four symmetric rotations."""
    def frame(sdr):
        n, u = _sdr_to_normal_slip(*sdr)
        t = (n + u) / np.sqrt(2); p = (n - u) / np.sqrt(2); b = np.cross(t, p)
        return np.column_stack([t, b, p])
    a, b = frame(sdr1), frame(sdr2)
    r = b @ a.T
    best = 180.0
    for flip in (np.diag([1, 1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1]), np.diag([-1, -1, 1])):
        rr = b @ flip @ a.T
        c = np.clip((np.trace(rr) - 1) / 2, -1, 1)
        best = min(best, np.degrees(np.arccos(c)))
    return best

def fault_lines():
    """CGS Fault Activity Map Quaternary faults (lon, lat arrays, name, age) in the region."""
    import json
    d = json.load(open(ROOT / "data/cgs_qfaults.geojson"))
    out = []
    for f in d["features"]:
        g = f["geometry"]; p = f["properties"]
        if g is None:
            continue
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for c in parts:
            c = np.asarray(c)
            out.append((c[:, 0], c[:, 1], p.get("FLT_NAME") or "", p.get("FLT_AGE") or ""))
    return out

def draw_faults(ax, proj=None, lw=0.5):
    """Faults on a lon/lat axis (proj=None) or on km east/north of Trona (proj='km')."""
    for lon, lat, name, age in fault_lines():
        x, y = (lon, lat) if proj is None else xy(lat, lon)
        hist = age == "HIS"
        ax.plot(x, y, color="#c0392b" if hist else "0.55", lw=lw * (1.6 if hist else 1), zorder=1)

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

def draw_2019(ax, proj=None, **kw):
    for name, lon, lat in ruptures_2019():
        x, y = (lon, lat) if proj is None else xy(lat, lon)
        ax.plot(x, y, color=kw.get("color", "#c0392b"), lw=kw.get("lw", 1.6), zorder=2)

def pt_axes(strike, dip, rake):
    """P and T axis (azimuth, plunge) in degrees from a nodal plane (Aki & Richards, N-E-Down)."""
    n, u = _sdr_to_normal_slip(strike, dip, rake)
    out = []
    for v in ((n - u) / np.sqrt(2), (n + u) / np.sqrt(2)):   # P, T
        if v[2] < 0:
            v = -v
        out += [np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(np.clip(v[2], -1, 1)))]
    return out  # p_az, p_pl, t_az, t_pl
