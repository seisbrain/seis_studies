# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original Hypoinverse 1.41 and NonLinLoc on the picks seis located.

The study has no files in the programs' own formats: its picks, stations and model come from
obsplus's dataset and a paper. Each original therefore runs on files written from exactly the
inputs seis's run used, a like-for-like check:

- Hypoinverse (hyp2000): seis's reference wrapper (seis.test.reference.hypoinverse, the module
  seis's own oracle tests use) writes the station, crust and phase files and the command file from
  the same catalog and inventory, with the study's settings (trial depth 5 km, depth free, start
  below the earliest station), runs hyp2000 and reads its archive back with seis's code. It hangs
  a model from the station datum of an event, while seis reads its depths below sea level, so each
  event has the study's layers from its own datum down.
- NonLinLoc: `nll.io.write_obs` writes the picks as `nll.locate` uses them as an NLLOC_OBS file;
  the control file sets seis's projection, its travel-time grid geometry, layers and stations
  (Vel2Grid, Grid2Time with Podvin-Lecomte, P and S), its search grid and its defaults
  (oct-tree, EDT_OT_WT, LOCGAU, LOCGAU2...). seis's locator is also run on Grid2Time's grids.

Writes results/oracle_locations.csv (per program, picks, event and comparison) and
results/oracle_locations.json; results/oracle_start_depths.csv has the original from trial depths up
to 100 m away, to show how much its own results move.
"""

from pathlib import Path
import filecmp
import json
import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import obsplus
import obspy
from obspy.geodetics import degrees2kilometers, gps2dist_azimuth
import seis
from seis import core
from seis.core import grid as G
import seis.io as sio
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.locate.nonlinloc.core as nll_core
from seis.test.reference.hypoinverse import locate as hypoinverse_locate
from seis.test.reference.nonlinloc.core import _layer_lines

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("hyp2000", "Vel2Grid", "Grid2Time", "NLLoc")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh)")
os.environ.setdefault("OPSDATA_PATH", str(STUDY / "data" / "obsplus"))
# Optional: a hyp2000 built at -O0 (REPRODUCE.md), to check that optimization changes nothing
O0 = Path(os.environ["HYPOINVERSE_O0_BIN_DIR"]) if os.environ.get("HYPOINVERSE_O0_BIN_DIR") else None
COLLAPSE = "smi:local/248839"
SEARCH = ((401, 401, 81), (-200000, -200000, -3100), (1000, 1000, 500))  # as scripts/01_locations.py


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- The study's inputs, as scripts/01_locations.py builds them ---------------------------------
ds = obsplus.load_dataset("crandall_test")
inv = ds.station_client
cat = ds.event_client.get_events()
cat.events.sort(key=lambda e: e.preferred_origin().time)
selected = {}
for e in cat:
    first = {}
    for p in sorted(e.picks, key=lambda p: p.time):
        w = p.waveform_id
        n, s = w.network_code, w.station_code
        active = bool(inv.select(network=n, station=s, time=p.time).get_contents()["stations"])
        key = (n, s, p.phase_hint[0])
        if (p.evaluation_status != "rejected" and p.phase_hint in {"P", "Pb", "Pg", "Pn", "S", "Sb", "Sg", "Sn"}
                and active and key not in first):
            first[key] = p
    selected[str(e.resource_id)] = first
tops = np.array([0, 100, 360, 2040, 2480, 3880, 4140, 30700, 45000])
vp = np.array([3500, 4000, 4300, 4400, 4840, 5810, 6200, 6800, 7900])
vs = np.array([1780, 2040, 2190, 2530, 2780, 3340, 3560, 3910, 4540])
model = seis.LayeredModel(depth_min=tops - 3100, vp=vp, vs=vs)
grids = nll.travel_time_grids(inv, model, depth_min=-3100, depth_max=40000, grid_spacing=500, margin=200000)
projection = G.projection_of(grids[0])
reference = pd.read_csv(OUT / "reference.csv", index_col="event_id")
paper = pd.read_csv(OUT / "pechmann.csv").set_index("solution").loc["Double difference"]
study = pd.read_csv(OUT / "locations.csv")


def check_study(name, phases, s_rows):
    """seis as the study ran it, checked before the original runs: the rows of results/locations.csv."""
    s = study[(study.program == name) & (study.phases == phases)].set_index("event_id")
    g = pd.DataFrame(s_rows).set_index("event_id")
    assert sorted(g.index) == sorted(s.index[s.located]), (name, phases)
    g = g.loc[s.index]
    for c in ("lat", "lon", "depth", "top_km", "datum", "rms", "depth_uncertainty", "dt"):
        assert np.allclose(g[c].to_numpy(float), s[c].to_numpy(float), rtol=0, atol=1e-9), (name, phases, c)
    assert (g.time.astype(str) == s.time.astype(str)).all(), (name, phases)
    assert (g.used.astype(int) == s.used.astype(int)).all() and (g.flag == s.flag).all(), (name, phases)
    assert (g.remark.replace("", np.nan).fillna("") == s.remark.fillna("")).all(), (name, phases)


def blind(phases):
    return obspy.Catalog([obspy.core.event.Event(resource_id=eid, picks=[p for (_, _, ph), p in first.items() if ph in phases])
                          for eid, first in selected.items()])


def row(name, phases, eid, o, datum, remark, used, rms, depth_uncertainty):
    """One located event, in the study's columns (scripts/01_locations.py)."""
    r = reference.loc[eid]
    return dict(program=name, phases=phases, event_id=eid, time=str(o.time), lat=o.latitude, lon=o.longitude,
                depth=o.depth / 1000, paper_depth=(o.depth + 3100) / 1000, datum=datum,
                top_km=(o.depth + datum) / 1000, remark=remark, flag=bool(str(remark).strip()) or o.depth + datum <= 500,
                depth_uncertainty=depth_uncertainty, used=used, rms=rms, dt=o.time - obspy.UTCDateTime(r.time),
                paper_horizontal_km=gps2dist_azimuth(o.latitude, o.longitude, paper.latitude, paper.longitude)[0] / 1000,
                horizontal=gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)[0] / 1000,
                dz=o.depth / 1000 - r.depth)


def catalog_rows(name, phases, result):
    details = hypo.origin_table(result).set_index("event_id") if name == "Hypoinverse" else None
    rows = []
    for event in result:
        eid = str(event.resource_id)
        o = event.preferred_origin()
        if o is None:
            continue
        datum = details.loc[eid, "depth_datum"] if details is not None else 3100
        remark = details.loc[eid, "remark"] if details is not None else ""
        u = o.origin_uncertainty
        q = o.quality
        rows.append(row(name, phases, eid, o, datum, remark, q.used_phase_count, q.standard_error,
                        o.depth_errors.uncertainty) | {"horizontal_uncertainty": u.horizontal_uncertainty if u else np.nan,
                                                       "gap": q.azimuthal_gap,
                                                       "closest_km": degrees2kilometers(q.minimum_distance)
                                                       if q.minimum_distance is not None else np.nan})
    return rows


def readings(run_, phases, result):
    """Each arrival's residual and weight, and its event's RMS."""
    out = []
    for e in result:
        o = e.preferred_origin()
        picks = {str(p.resource_id): p for p in e.picks}
        for a in o.arrivals:
            p = picks[str(a.pick_id)]
            out.append(dict(run=run_, phases=phases, event_id=str(e.resource_id), station=p.waveform_id.station_code,
                            phase=a.phase, residual=a.time_residual, weight=a.time_weight, rms=o.quality.standard_error,
                            distance_km=degrees2kilometers(a.distance), azimuth=a.azimuth, takeoff=a.takeoff_angle))
    return out


def first_arrival(r, zs, zr, tops, v):
    """Exact first-arrival times in a stack of homogeneous layers (textbook ray theory) from (0, zs) to
    (r, zr) with zs and zr in the same layer: the straight ray, or a head wave along an interface
    beyond both ends whose far layer is faster than every layer on the way."""
    def legs(z1, z2):
        h = np.clip(np.minimum(np.append(tops[1:], np.inf), z2) - np.maximum(tops, z1), 0, None)
        return h[h > 0], v[h > 0]

    k0 = np.searchsorted(tops, zs, side="right") - 1
    best = np.hypot(r, zr - zs) / v[k0]
    for k, zk in enumerate(tops):
        if zk >= max(zs, zr):
            vr, (h, vl) = v[k], legs(zs, zk)
            h2, v2 = legs(zr, zk)
        elif zk <= min(zs, zr) and k >= 1:
            vr, (h, vl) = v[k - 1], legs(zk, zs)
            h2, v2 = legs(zk, zr)
        else:
            continue
        h, vl = np.append(h, h2), np.append(vl, v2)
        if vr <= vl.max():
            continue
        x = (h * vl / vr / np.sqrt(1 - (vl / vr) ** 2)).sum()
        best = np.where(r >= x, np.minimum(best, r / vr + (h * np.sqrt(1 / vl**2 - 1 / vr**2)).sum()), best)
    return best


def from_datum(datum):
    """The study's layers from the station datum (m above sea level) down."""
    k = np.searchsorted(tops - 3100, -datum, side="right") - 1
    return seis.LayeredModel(depth_min=np.r_[-datum, tops[k + 1:] - 3100], vp=vp[k:], vs=vs[k:])


def control(stations, phase):
    """An NLLoc control file with seis's settings (and Grid2Time's for `phase`)."""
    (_, z0), (dx, _), (ny, nz) = G.geometry(grids[0])
    (nx_, ny_, nz_), origin, spacing = SEARCH
    s = nll.SETTINGS
    cells = " ".join(map(str, s["init_num_cells"]))
    lines = [
        f"CONTROL 1 {s['seed']}",
        f"TRANS {projection.trans}",
        "VGOUT ./model/layer", "VGTYPE P", "VGTYPE S",
        f"VGGRID 2 {ny} {nz} 0.0 0.0 {z0 / 1000:.4f} {dx / 1000} {dx / 1000} {dx / 1000} SLOW_LEN",
        *_layer_lines(model, z0 / 1000),
        f"GTFILES ./model/layer ./time/layer {phase}",
        "GTMODE GRID2D ANGLES_YES",
        *(f"GTSRCE {label} LATLON {lat:.6f} {lon:.6f} {depth / 1000:.4f} {elev / 1000:.4f}"
          for label, (lat, lon, elev, depth) in stations.items()),
        "GT_PLFD 1.0e-3 0",
        "LOCSIG seis_studies oracle",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/layer ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2",
        f"LOCSEARCH OCT {cells} {s['min_node_size'] / 1000} {s['max_num_nodes']} {s['num_scatter']} 0 "
        f"{int(s['stop_on_min_node_size'])}",
        f"LOCGRID {nx_} {ny_} {nz_} {origin[0] / 1000} {origin[1] / 1000} {origin[2] / 1000} "
        f"{spacing[0] / 1000} {spacing[1] / 1000} {spacing[2] / 1000} PROB_DENSITY SAVE",
        f"LOCMETH {s['method']} 9999.0 4 -1 -1 -1 6 -1.0 1",
        f"LOCGAU {s['sigma_time']} {s['corr_len'] / 1000}",
        "LOCGAU2 0.02 0.05 2.0",
        *(f"LOCPHASEID {p} {' '.join(ids)}" for p, ids in s["phase_ids"]),
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
    ]
    return "\n".join(lines) + "\n"


def run(work, program, ctl="nll.in"):
    proc = subprocess.run([str(BIN / program), ctl], cwd=work, capture_output=True, text=True, timeout=3600)
    if proc.returncode:
        raise RuntimeError(f"{program} failed: {proc.stderr[-500:]}{proc.stdout[-500:]}")
    return proc.stdout


def run_nonlinloc(tmp, phases):
    """Vel2Grid, Grid2Time (P and S) and NLLoc on seis's inputs; returns the work folder and the picks."""
    work = Path(tmp) / f"nll-{phases}"
    for d in ("model", "time", "loc"):
        (work / d).mkdir(parents=True)
    nll.io.write_obs(blind(phases), inv, work / "seis.obs")
    obs = nll.io.read_obs(work / "seis.obs")
    channels = core.channel_table(inv)
    stations = {}
    for label in dict.fromkeys(obs["station"]):
        net, sta, loc = label.split("_")
        c = channels[(channels.network == net) & (channels.station == sta)
                     & (channels.location == ("" if loc == "--" else loc))].iloc[0]
        stations[label] = (c.latitude, c.longitude, c.elevation, c.depth)
    for ph in ("P", "S"):
        (work / f"nll_{ph}.in").write_text(control(stations, ph))
    run(work, "Vel2Grid", "nll_P.in")
    for ph in ("P", "S"):
        run(work, "Grid2Time", f"nll_{ph}.in")
    shutil.copy(work / "nll_P.in", work / "nll.in")
    run(work, "NLLoc")
    return work, obs


def nlloc_events(work):
    out = {}
    for path in (work / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." not in path.name:
            (h,) = nll.io.read_hyp(path)
            out[h["text"]["PUBLIC_ID"]] = h
    return out


def by_station(some):
    """The travel-time grids of a spool or list by station and phase."""
    return {(g.attrs["station"], g.attrs["phase"]): g for g in some}


def compare_grids(work, original_grids):
    """seis's model and time grids against Vel2Grid's and Grid2Time's, and both against exact times
    near each station."""
    out = {"model": {}}
    (_, z0), (dx, _), (ny, nz) = G.geometry(grids[0])
    for ph in ("P", "S"):
        theirs = np.asarray(sio.read_grid(work / "model" / f"layer.{ph}.mod.hdr")[0].data, float)
        mine = np.asarray(nll_core._nll.vel2grid(nll_core._layer_rows(model, z0), [2, ny, nz], [0.0, 0.0, z0], [dx] * 3,
                                                 wave=ph)).reshape(theirs.shape)
        out["model"][ph] = dict(nodes=int(mine.size), largest_rel=float((np.abs(mine - theirs) / theirs).max()))
    tops_ = (tops - 3100).astype(float)
    tops_[0] = -np.inf
    tt = []
    seis_by_key = by_station(grids)
    for t in original_grids:
        key = (t.attrs["station"], t.attrs["phase"])
        mine = seis_by_key[key]
        a = np.asarray(mine.data, float)
        b = np.asarray(t.data, float).reshape(a.shape)
        rel = np.abs(a - b) / (1 + b)
        i, j = np.unravel_index(np.nanargmax(rel), rel.shape)
        source = np.asarray(mine.attrs["source"])
        dist, dep = mine.get_array("distance"), mine.get_array("depth")
        cells = np.hypot(dist[:, None], dep[None, :] - source[2]) / dx
        # exact times at the nodes within 21 cells of the station (the port's largest homogeneous box)
        # and in its layer, more than a cell from the layer's boundaries
        v = (vp if key[1] == "P" else vs).astype(float)
        k = np.searchsorted(tops_, source[2], side="right") - 1
        lo, hi = tops_[k] + dx, (tops_[k + 1] if k + 1 < len(tops_) else np.inf) - dx
        sel = (cells <= 21) & (dep[None, :] >= lo) & (dep[None, :] <= hi) & (dist[:, None] >= 0)
        ex = np.column_stack([first_arrival(dist, source[2], z, tops_, v) for z in dep])
        tt.append(dict(station=key[0], phase=key[1],
                       source_difference_m=float(np.abs(source - np.asarray(t.attrs["source"])).max()),
                       largest_rel=float(rel[i, j]), largest_s=float(np.nanmax(np.abs(a - b))),
                       mean_rel=float(np.nanmean(rel)), beyond_21_cells_largest_rel=float(np.nanmax(np.where(cells > 21, rel, 0))),
                       at_distance_m=float(dist[i]), at_depth_m=float(dep[j]), seis_there_s=float(a[i, j]),
                       original_there_s=float(b[i, j]), exact_there_s=float(ex[i, j]) if sel[i, j] else None,
                       exact_nodes=int(sel.sum()), seis_closer=int((np.abs(a - ex) < np.abs(b - ex))[sel].sum()),
                       **{f"{who}_exact_{stat}_s": float(f(np.abs(x - ex)[sel])) if sel.any() else np.nan
                          for who, x in (("seis", a), ("original", b)) for stat, f in (("largest", np.max), ("median", np.median))}))
    tt = pd.DataFrame(tt)
    tt.to_csv(OUT / "oracle_travel_times.csv", index=False)
    out |= dict(grids=len(tt), largest_source_difference_m=float(tt.source_difference_m.max()),
                largest_rel=float(tt.largest_rel.max()), largest_s=float(tt.largest_s.max()),
                mean_rel=float(tt.mean_rel.mean()), beyond_21_cells_largest_rel=float(tt.beyond_21_cells_largest_rel.max()),
                exact_nodes=int(tt.exact_nodes.sum()), seis_closer=int(tt.seis_closer.sum()),
                seis_exact_largest_s=float(tt.seis_exact_largest_s.max()),
                original_exact_largest_s=float(tt.original_exact_largest_s.max()),
                seis_exact_median_s=float(tt.seis_exact_median_s.median()),
                original_exact_median_s=float(tt.original_exact_median_s.median()))
    return out


# --- Runs -----------------------------------------------------------------------------------------
START_DEPTHS = (4900, 4950, 4990, 5000, 5010, 5050, 5100)
rows, arrivals, pick_times, starts, report = [], [], [], [], {"hypoinverse": {}, "nonlinloc": {}}
ids = list(selected)
with tempfile.TemporaryDirectory() as tmp:
    for phases in ("P", "PS"):
        # Hypoinverse: seis as the study ran it, and the original through the reference wrapper
        settings = dict(start_from="station", trial_depth=5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            seis_h = hypo.locate(blind(phases), inv, model, **settings).catalog
            check_study("Hypoinverse", phases, catalog_rows("Hypoinverse", phases, seis_h))
            datum = hypo.origin_table(seis_h).set_index("event_id").depth_datum
            legacy_h, orig_h = obspy.Catalog(), obspy.Catalog()
            for n, event in enumerate(blind(phases)):
                one, layers = obspy.Catalog([event]), from_datum(datum[str(event.resource_id)])
                legacy_h += hypo.legacy.locate(one, inv, layers, **settings).catalog
                wd = Path(tmp) / f"hyp-{phases}-{n}"
                wd.mkdir()
                orig_h += hypoinverse_locate(one, inv, layers, workdir=wd, **settings)
                # the original's own spread: the same event from trial depths up to 100 m away
                for trial in START_DEPTHS:
                    wd1 = wd / str(trial)
                    wd1.mkdir()
                    o = hypo.origin_table(hypoinverse_locate(one, inv, layers, workdir=wd1, start_from="station",
                                                             trial_depth=trial)).iloc[0]
                    starts.append(dict(phases=phases, event_id=str(event.resource_id), trial_depth=trial, latitude=o.latitude,
                                       longitude=o.longitude, depth=o.depth, depth_datum=o.depth_datum, remark=o.remark))
                if O0:  # the same run with hyp2000 built at -O0: the same files?
                    os.environ["SEIS_BIN_DIR"] = str(O0)
                    wd0 = Path(tmp) / f"hyp0-{phases}-{n}"
                    wd0.mkdir()
                    hypoinverse_locate(one, inv, layers, workdir=wd0, **settings)
                    os.environ["SEIS_BIN_DIR"] = str(BIN)
                    same = report["hypoinverse"].setdefault("O0_build", {}).setdefault(phases, {})
                    for f in ("seis.arc", "seis.sum", "seis.prt"):
                        same[f] = same.get(f, True) and filecmp.cmp(wd / f, wd0 / f, shallow=False)
        s_rows, o_rows = catalog_rows("Hypoinverse", phases, seis_h), catalog_rows("Hypoinverse", phases, orig_h)
        rows += [r | {"run": "seis"} for r in s_rows] + [r | {"run": "original"} for r in o_rows]
        rows += [r | {"run": "seis, legacy mode"} for r in catalog_rows("Hypoinverse", phases, legacy_h)]
        arrivals += (readings("seis", phases, seis_h) + readings("seis, legacy mode", phases, legacy_h)
                     + readings("original", phases, orig_h))

        # NonLinLoc: seis as the study ran it, the original on the same picks, and seis's locator
        # on the original's grids
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            seis_n = nll.locate(blind(phases), inv, grids=grids, settings=dict(search_grid=SEARCH)).catalog
        s_rows = catalog_rows("NonLinLoc", phases, seis_n)
        check_study("NonLinLoc", phases, s_rows)
        rows += [r | {"run": "seis"} for r in s_rows]
        work, obs = run_nonlinloc(tmp, phases)
        hyps = nlloc_events(work)
        original_grids = [sio.read_grid(h)[0] for h in sorted((work / "time").glob("layer.*.time.hdr"))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            on_orig = nll.locate(blind(phases), inv, grids=original_grids, settings=dict(search_grid=SEARCH)).catalog
        rows += [r | {"run": "seis on the original's grids"} for r in catalog_rows("NonLinLoc", phases, on_orig)]
        if phases == "PS":  # the grids of all picked stations, P and S
            report["nonlinloc"]["grids"] = compare_grids(work, original_grids)
        # each pick's travel time from both programs' grids at the original's hypocentre
        mine_by, theirs_by = by_station(grids), by_station(original_grids)
        for eid, first, last in zip(obs["public_id"], obs["offsets"], obs["offsets"][1:]):
            h = hyps.get(eid)
            if h is None or h["status"] != "LOCATED":
                continue
            x, y = projection.to_xy(h["values"]["GEOGRAPHIC.Lat"], h["values"]["GEOGRAPHIC.Long"])
            for label, code in zip(obs["station"][first:last], obs["phase"][first:last]):
                key = (label, "S" if code.startswith("S") else "P")
                pick_times.append(dict(phases=phases, event_id=eid, station=label, phase=key[1],
                                       seis_s=float(G.travel_time(mine_by[key], x, y, h["values"]["GEOGRAPHIC.Depth"])),
                                       original_s=float(G.travel_time(theirs_by[key], x, y, h["values"]["GEOGRAPHIC.Depth"]))))
        for eid in ids:
            h = hyps.get(eid)
            if h is None or h["status"] != "LOCATED":
                continue
            v = h["values"]
            o = obspy.core.event.Origin(time=obspy.UTCDateTime(h["origin_time"]), latitude=v["GEOGRAPHIC.Lat"],
                                        longitude=v["GEOGRAPHIC.Long"], depth=v["GEOGRAPHIC.Depth"])
            rows.append(row("NonLinLoc", phases, eid, o, 3100, "", int(v["QUALITY.Nphs"]), v["QUALITY.RMS"],
                            np.sqrt(v["STATISTICS.ZZ"])) | {"run": "original"})
        report["nonlinloc"][phases] = dict(
            events_located_by_original=sum(h["status"] == "LOCATED" for h in hyps.values()),
            control=(work / "nll.in").read_text().splitlines())

table = pd.DataFrame(rows)

# Per event: the original's, and seis's on the original's grids, against seis's
cmp = []
for (name, phases), g in table.groupby(["program", "phases"]):
    o = g[g.run == "original"].set_index("event_id")
    for mine in ("seis", "seis, legacy mode", "seis on the original's grids"):
        s = g[g.run == mine].set_index("event_id")
        for eid in o.index.intersection(s.index):
            a, b = s.loc[eid], o.loc[eid]
            cmp.append(dict(program=name, phases=phases, comparison=f"{mine} / original", event_id=eid,
                            horizontal_m=gps2dist_azimuth(a.lat, a.lon, b.lat, b.lon)[0],
                            depth_m=1000 * (a.depth - b.depth), time_s=obspy.UTCDateTime(a.time) - obspy.UTCDateTime(b.time),
                            rms_s=a.rms - b.rms, used_seis=int(a.used), used_other=int(b.used),
                            remark_seis=str(a.remark), remark_other=str(b.remark),
                            depth_uncertainty_ratio=a.depth_uncertainty / b.depth_uncertainty,
                            horizontal_uncertainty_ratio=a.horizontal_uncertainty / b.horizontal_uncertainty))
cmp = pd.DataFrame(cmp)
table.to_csv(OUT / "oracle_locations.csv", index=False)
cmp.to_csv(OUT / "oracle_comparison.csv", index=False)
pd.DataFrame(starts).to_csv(OUT / "oracle_start_depths.csv", index=False)

# The study's summary table and acceptance from each run
summary = []
for (run_, name, phases), group in table[table.run.isin(["seis", "original"])].groupby(["run", "program", "phases"]):
    g = group.set_index("event_id")
    summary.append(dict(run=run_, program=name, phases=phases, located=len(g),
                        joint=int((g.horizontal.le(5.5) & g.dt.abs().le(1)).sum()),
                        paper_horizontal_km=g.loc[COLLAPSE, "paper_horizontal_km"], median_horizontal=g.horizontal.median(),
                        median_abs_time=g.dt.abs().median(), median_abs_depth=g.dz.abs().median(),
                        collapse=g.loc[COLLAPSE, "paper_depth"], median=g.paper_depth.median(),
                        in_interval=int(g.paper_depth.between(.14, .85).sum()), flagged=int(g.flag.sum())))
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "oracle_summary.csv", index=False)
report["comparison"] = {f"{k[0]} {k[1]}, {k[2]}": dict(
    events=len(g), largest_horizontal_m=float(g.horizontal_m.abs().max()), largest_depth_m=float(g.depth_m.abs().max()),
    largest_time_s=float(g.time_s.abs().max()), largest_rms_s=float(g.rms_s.abs().max()),
    largest_used_difference=int((g.used_seis - g.used_other).abs().max()), same_remark=int((g.remark_seis == g.remark_other).sum()),
    **{f"largest_{c}_ratio_deviation": None if g[f"{c}_ratio"].isna().all() else float((g[f"{c}_ratio"] - 1).abs().max())
       for c in ("depth_uncertainty", "horizontal_uncertainty")},
    # the port's tolerances for RMS (printed to 0.01 s by the original) and the readings it weights
    rms_beyond_6ms=int((g.rms_s.abs() > 0.006).sum()), events_used_differ=int((g.used_seis != g.used_other).sum()))
    for k, g in cmp.groupby(["program", "phases", "comparison"])}
# Hypoinverse's readings: residuals and weights (the archive prints both to 0.01), weights as a
# fraction of the event's total (the original normalizes them over the readings it weights)
arr = pd.DataFrame(arrivals)
arr["share"] = arr.weight / arr.groupby(["run", "phases", "event_id"]).weight.transform("sum")
arr.to_csv(OUT / "oracle_readings.csv", index=False)
key = ["phases", "event_id", "station", "phase"]
orig = arr[arr.run == "original"]
for run_ in ("seis", "seis, legacy mode"):
    m = arr[arr.run == run_].merge(orig, on=key, suffixes=("", "_o"))
    rms = m.groupby(["phases", "event_id"]).apply(
        lambda g: pd.Series(dict(mine=np.sqrt((g.weight * g.residual**2).sum() / g.weight.sum()),
                                 theirs=np.sqrt((g.weight_o * g.residual_o**2).sum() / g.weight_o.sum()),
                                 reported=g.rms.iloc[0], printed=g.rms_o.iloc[0])), include_groups=False)
    report["hypoinverse"][run_] = dict(
        readings=len(m), largest_residual_s=float((m.residual - m.residual_o).abs().max()),
        residuals_within_5ms=int(((m.residual - m.residual_o).abs() <= 0.005).sum()),
        largest_share=float((m.share - m.share_o).abs().max()),
        weighted_by_seis_printed_zero=int(((m.weight > 0) & (m.weight_o == 0)).sum()),
        largest_seis_weight_printed_zero=float(m.weight[(m.weight > 0) & (m.weight_o == 0)].max()),
        rms_from_readings_largest_s=float((rms.mine - rms.theirs).abs().max()),
        rms_printed_equal=int((np.round(rms.reported + 1e-9, 2) == rms.printed).sum()), events=len(rms))
# Hypoinverse against the tolerances of seis's differential tests of the port (its PORTING.md,
# "Tolerances", default mode), event by event, and their rule for events outside them ("diverged").
# Readings are compared when either program weights them 0.1 or more, as those tests do; a
# reading weighted so by one program and missing from the other is unmatched. The tests' error-axis
# comparison is left out (the catalog has no axes), and so is the first case of the rule, which
# needs the true hypocentre.
TOL = dict(epicentre_km=0.1, depth_below_model_top_km=0.1, depth_below_sea_level_km=0.1 + 0.005 + 0.0005,
           datum_m=0.5, origin_time_s=0.015, rms_s=0.006, erh_km="0.015 km + 3 %", erz_km="0.015 km + 3 %",
           remark="equal", weighted_p=2, weighted_s=2, gap_deg=2, closest_km=0.6, residual_s=0.025, weight=0.04,
           distance_km=0.1, azimuth_deg=2, takeoff_deg=2)
hyp = table[table.program == "Hypoinverse"].set_index(["phases", "event_id"])
per_event = []
for (phases, eid), a in hyp[hyp.run == "seis"].iterrows():
    b = hyp[hyp.run == "original"].loc[(phases, eid)]
    ra, rb = (arr[(arr.run == r) & (arr.phases == phases) & (arr.event_id == eid)] for r in ("seis", "original"))
    m = ra.merge(rb, on=["station", "phase"], how="outer", suffixes=("", "_o"), indicator=True)
    heavy = m.weight.ge(0.1) | m.weight_o.ge(0.1)
    m = m[heavy]
    both = m[m["_merge"] == "both"]

    def counts(r, phase, column="weight"):
        return int((r[column].ge(0.1) & r.phase.str.startswith(phase)).sum())

    epi = gps2dist_azimuth(a.lat, a.lon, b.lat, b.lon)[0] / 1000
    erh, erz = (abs(a[c] - b[c]) / 1000 for c in ("horizontal_uncertainty", "depth_uncertainty"))
    observed = dict(
        epicentre_km=epi, depth_below_model_top_km=abs(a.top_km - b.top_km), depth_below_sea_level_km=abs(a.depth - b.depth),
        datum_m=abs(a.datum - b.datum), origin_time_s=abs(obspy.UTCDateTime(a.time) - obspy.UTCDateTime(b.time)),
        rms_s=abs(a.rms - b.rms), erh_km=erh, erz_km=erz, remark=str(a.remark) == str(b.remark),
        weighted_p=abs(counts(ra, "P") - counts(rb, "P")), weighted_s=abs(counts(ra, "S") - counts(rb, "S")),
        gap_deg=abs(a.gap - b.gap), closest_km=abs(a.closest_km - b.closest_km),
        residual_s=float((both.residual - both.residual_o).abs().max()), weight=float((both.weight - both.weight_o).abs().max()),
        distance_km=float((both.distance_km - both.distance_km_o).abs().max()),
        azimuth_deg=float(((both.azimuth - both.azimuth_o + 180) % 360 - 180).abs().max()),
        takeoff_deg=float((both.takeoff - both.takeoff_o).abs().max()))
    limit = dict(TOL, erh_km=0.015 + 0.03 * b.horizontal_uncertainty / 1000, erz_km=0.015 + 0.03 * b.depth_uncertainty / 1000)
    beyond = [k for k, v in observed.items() if (not v if k == "remark" else v > limit[k] + 1e-12)]
    unmatched = int((m["_merge"] != "both").sum())
    # the rule's second case: geometry agrees, no reading unmatched, close, same remark, RMS and errors near
    rule = dict(
        geometry=observed["weighted_p"] <= 3 and observed["weighted_s"] <= 3 and observed["gap_deg"] <= 15
        and observed["closest_km"] <= 0.6 + epi,
        no_unmatched_reading=unmatched == 0,
        within_1_5_km_2_km_0_1_s=epi <= 1.5 and observed["depth_below_model_top_km"] <= 2 and observed["origin_time_s"] <= 0.1,
        same_remark=observed["remark"], rms_at_most_1_2_times_plus_tolerance=a.rms <= 1.2 * b.rms + 0.006,
        erh_erz_within_40_percent=erh <= 0.4 * b.horizontal_uncertainty / 1000 + 0.015
        and erz <= 0.4 * b.depth_uncertainty / 1000 + 0.015)
    per_event.append(dict(phases=phases, event_id=eid, readings_compared=len(both), unmatched_readings=unmatched,
                          beyond=" ".join(beyond), within=not beyond and unmatched == 0,
                          diverged=bool(beyond) and all(rule.values()), **{f"rule_{k}": bool(v) for k, v in rule.items()},
                          **observed))
per_event = pd.DataFrame(per_event)
per_event.to_csv(OUT / "oracle_hypoinverse_tolerances.csv", index=False)
report["tolerances"] = [dict(criterion=f"Hypoinverse, {k}", tolerance=v if isinstance(v, str) else f"<= {v}",
                             observed=bool(per_event[k].all()) if k == "remark" else float(per_event[k].max()),
                             events_beyond=int((~per_event[k]).sum()) if k == "remark" else int(
                                 (per_event.beyond.str.split().apply(lambda b, k=k: k in b)).sum()))
                        for k, v in TOL.items()]
report["hypoinverse"]["events"] = dict(
    solutions=len(per_event), within_every_tolerance=int(per_event.within.sum()),
    outside_and_diverged=int(per_event.diverged.sum()),
    outside_and_not_diverged=int((~per_event.within & ~per_event.diverged).sum()))
# NonLinLoc against the tolerances of seis's oracle tests of NonLinLoc (tests/oracle_tests/
# test_nonlinloc.py at a7a8943, as in study 07), over all 16 solutions: seis's own grids, and
# seis's locator on the original's (Grid2Time's) grids
n = cmp[cmp.program == "NonLinLoc"]
own, on_theirs = n[n.comparison == "seis / original"], n[n.comparison == "seis on the original's grids / original"]
nll_crit = [
    ("seis on the original's grids: hypocentre", "within 1 m",
     float(max(on_theirs.horizontal_m.abs().max(), on_theirs.depth_m.abs().max())), 1.0),
    ("seis on the original's grids: origin time", "within 1 ms", float(on_theirs.time_s.abs().max()), 1e-3),
    ("seis's own grids: epicentre", "within 0.085 m", float(own.horizontal_m.abs().max()), 0.085),
    ("seis's own grids: depth", "within 24.2 m", float(own.depth_m.abs().max()), 24.15),
    ("seis's own grids: origin time", "within 5.3 ms", float(own.time_s.abs().max()), 5.325e-3),
    ("seis's own grids: RMS", "within 1.8 ms", float(own.rms_s.abs().max()), 1.845e-3)]
report["tolerances"] += [dict(criterion=f"NonLinLoc, {a}", tolerance=b, observed=v, met=bool(v <= cap))
                         for a, b, v, cap in nll_crit]
report["tolerances"] += [dict(criterion=f"NonLinLoc, {k}: used phases", tolerance="the same", observed=int(
    (g.used_seis == g.used_other).sum()), met=bool((g.used_seis == g.used_other).all()))
    for k, g in (("seis on the original's grids", on_theirs), ("seis's own grids", own))]
met = {t["criterion"]: t["met"] for t in report["tolerances"] if t["criterion"].startswith("NonLinLoc")}
# Hypoinverse: the datum is a documented deviation (PORTING.md, "Layers below sea level begin at the
# depth datum of the start") where the legacy mode, which has the original's rule, has its datum
legacy_datum = hyp[hyp.run == "seis, legacy mode"].datum - hyp[hyp.run == "original"].datum
report["hypoinverse"]["legacy_largest_datum_difference_m"] = float(legacy_datum.abs().max())
accepted = (per_event.within | per_event.diverged).all()
report["verdicts"] = dict(
    hypoinverse="differs: not explained" if not accepted else "agrees within tolerance"
    if (per_event.datum_m <= TOL["datum_m"]).all() else "differs: documented deviation"
    if legacy_datum.abs().max() == 0 else "differs: not explained",
    # a documented deviation (PORTING.md, deviation 1: seis's own travel-time solver) where seis's
    # locator on the original's grids meets every tolerance
    nonlinloc="agrees within tolerance" if all(met.values()) else "differs: documented deviation"
    if all(v for k, v in met.items() if "original's grids" in k) else "differs: not explained")

# NonLinLoc: each pick's travel time from both programs' grids at the original's hypocentres
pt = pd.DataFrame(pick_times)
pt.to_csv(OUT / "oracle_pick_times.csv", index=False)
report["nonlinloc"]["pick_times"] = dict(picks=len(pt), largest_s=float((pt.seis_s - pt.original_s).abs().max()),
                                         mean_s=float((pt.seis_s - pt.original_s).mean()),
                                         median_abs_s=float((pt.seis_s - pt.original_s).abs().median()))
save("oracle_locations", report)
pd.set_option("display.width", 250)
print(cmp.to_string())
print(summary.to_string())
print(json.dumps({k: v for k, v in report.items()}, indent=1, default=str)[:6000])
