# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the chain, stage by stage on seis's own output from the stage before, then the
originals chained end to end (scripts/chain_oracle.py):

- response removal and band-pass: ObsPy 1.5.2, on the raw records and the original StationXML;
- picks: filterpicker 1.1.0 (a Python reimplementation of FilterPicker, not Lomax's program);
- association: PyOcto 0.2.2 on the stations, picks, tables and settings seis's Octo passed on;
- location: Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR).

seis is rerun as scripts/01_delta.py runs it and must reproduce the results it wrote; then once
more in its legacy modes (`legacy_filterpicker110`, `legacy_pyocto`, `legacy_hypoinverse141`),
which undo its documented deviations from those originals, to isolate them.
"""

from pathlib import Path
import json
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import seis
from seis import core, pick
from seis.core import velocity
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo

sys.path.insert(0, str(Path(__file__).parent))
import chain_oracle as co  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
root = DATA / "fdsn"
if not (Path(os.environ.get("SEIS_BIN_DIR", "")) / "hyp2000").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")
assert co.ref_pyocto.available() and co.ref_pick.have_filterpicker110(), "pyocto==0.2.2 and filterpicker==1.1.0"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def distance(a, b, c, d):
    return gps2dist_azimuth(a, b, c, d)[0] / 1000


# --- seis, as scripts/01_delta.py runs it ---------------------------------------------------------
st = seis.read(root / "waveforms.mseed")
inv = seis.read_inventory(root / "stations.xml")
minimum = 6
zlim = (0, 30000)
control = (DATA / "hypodd/example2/hypoDD.inp").read_text().splitlines()
i = next(i for i, s in enumerate(control) if s.split() == ["21", "1.73"])
z, vp = [np.fromstring(line, sep=" ") * 1000 for line in control[i + 2:i + 4]]
model = velocity.layered_model(z, vp, vp / 1.73)
response = dict(output="VEL", pre_filt=(.3, .6, 25, 40), water_level=60, zero_mean=False, taper=False)
band = dict(freqmin=2, freqmax=15, corners=4, zerophase=False)
association = dict(zlim=zlim, n_picks=minimum, n_p_picks=minimum, n_s_picks=0, n_p_and_s_picks=0)
vel = st.detrend("linear").taper(.05, max_length=1).remove_response(inv, **response)


def verticals(stream):
    """01_delta.py's choice: the first vertical of each station by channel code (HHZ before HNZ)."""
    chosen = {}
    for tr in sorted(stream.select(component="Z"), key=lambda tr: tr.stats.channel):
        chosen.setdefault(tr.stats.station, tr)
    return list(chosen.values())


vertical = seis.Stream(verticals(vel))
filtered = vertical.filter("bandpass", **band)
raw = pick.filterpicker(filtered).sort_values("time").reset_index(drop=True)
triggers = pd.read_csv(OUT / "triggers.csv", dtype={"location": str}, keep_default_na=False)
codes = ["network", "station", "location", "channel", "phase_hint"]
assert len(raw) == len(triggers) and (raw[codes].astype(str).to_numpy() == triggers[codes].to_numpy()).all()
assert (raw.time.to_numpy() == pd.to_datetime(triggers.time).to_numpy()).all()  # the study's picks
assert np.array_equal(raw.uncertainty.to_numpy(), triggers.uncertainty.to_numpy())
work = Path(tempfile.mkdtemp(prefix="seis-octo-"))  # PyOcto's table files
recorder = co.Octo(work)
with recorder.record():
    associations = octo.associate(raw, inv, model, **association)
catalog = core.to_catalog(associations)
located = hypo.locate(catalog, inv, model)
pred = hypo.origin_table(located)
study = pd.read_csv(OUT / "predictions.csv")
assert len(pred) == len(study) == 1
o = located[0].preferred_origin()
assert abs(o.latitude - study.lat[0]) < 1e-12 and abs(o.depth / 1000 - study.depth[0]) < 1e-12

# --- Stage 1: response removal, ObsPy on the raw records and the original StationXML -----------
obspy_inv = obspy.read_inventory(str(root / "stations.xml"))
theirs = co.obspy_velocity(obspy.read(str(root / "waveforms.mseed")), obspy_inv, response)
response_rows = co.compare_traces(vel, theirs)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)

# --- Stage 2: band-pass of seis's verticals ------------------------------------------------------
bandpass_rows = co.compare_traces(filtered, co.obspy_bandpass(vertical, **band))
bandpass_rows.to_csv(OUT / "oracle_bandpass.csv", index=False)

# --- Stage 3: FilterPicker on seis's filtered verticals -----------------------------------------
picks = co.filterpicker(filtered)
mine = picks[picks.source == "seis"].sort_values("time", kind="stable")
assert (np.sort(mine.time.to_numpy()) == np.sort(pd.to_datetime(triggers.time).to_numpy())).all()  # the same picks as the study's
picks.to_csv(OUT / "oracle_picks.csv", index=False)
pick_summary = dict(default=co.compare_picks(picks, "seis", "filterpicker110"),
                    legacy=co.compare_picks(picks, "seis_legacy", "filterpicker110"))

# --- Stage 4: association of seis's picks -------------------------------------------------------
oracle_octo = co.Octo(work)
with oracle_octo.pyocto():
    pyocto_events = octo.associate(raw, inv, model, **association)
legacy_octo = co.Octo(work)
with legacy_octo.record():
    octo.associate(raw, inv, model, legacy_pyocto=True, **association)
octo_summary = dict(default=co.compare_octo(recorder.calls[0]["out"], oracle_octo.calls[0]["out"]),
                    legacy=co.compare_octo(legacy_octo.calls[0]["out"], oracle_octo.calls[0]["out"]),
                    stations=len(recorder.calls[0]["ids"]), picks=len(raw),
                    time_before=float(recorder.calls[0]["kwargs"]["time_before"]),
                    xlim=list(recorder.calls[0]["kwargs"]["xlim"]), ylim=list(recorder.calls[0]["kwargs"]["ylim"]))
co.octo_events(oracle_octo.calls[0]["out"]).assign(picks=lambda d: d.picks.map(sorted)).to_csv(
    OUT / "oracle_octo_events.csv", index=False)

# --- Stage 5: location of seis's catalog ----------------------------------------------------------
# Hypoinverse 1.41 reads at most 20 layers of a CRH model (NLYR = 20, `hycrh.for`) and ignores the
# rest; the model has 21, the last the mantle from 26 km. seis has no such limit (its PORTING.md,
# "No fixed array limits"), and seis's reference wrapper refuses to write more than 20. Both run
# on the first 20 layers, what the original would read; seis's 21 against its 20 shows the layer.
model20 = velocity.layered_model(z[:20], vp[:20], vp[:20] / 1.73)
seis20 = hypo.locate(catalog, inv, model20)
oracle_located = co.hypoinverse(catalog, inv, model20)
hypo_rows, hypo_summary = co.compare_locations(seis20, oracle_located)
legacy_rows, legacy_summary = co.compare_locations(hypo.locate(catalog, inv, model20, legacy_hypoinverse141=True),
                                                   oracle_located)
layer_rows, layer_summary = co.compare_locations(located, seis20)
hypo_rows.to_csv(OUT / "oracle_locations.csv", index=False)

# --- End to end: ObsPy -> filterpicker 1.1.0 -> PyOcto -> Hypoinverse ----------------------------
e2e_vertical = obspy.Stream(verticals(theirs))
e2e_filtered = e2e_vertical.copy().filter("bandpass", **band)
e2e_picks = co.picks_table(co.filterpicker(e2e_filtered).query("source == 'filterpicker110'"), "filterpicker110")
chain = co.Octo(work)
with chain.pyocto():
    e2e_events = octo.associate(e2e_picks, inv, model, **association)
e2e_catalog = core.to_catalog(e2e_events)
e2e_located = co.hypoinverse(e2e_catalog, inv, model20)
reviewed = pd.read_csv(OUT / "reviewed.csv", parse_dates=["time"])
target = json.loads((OUT / "target.json").read_text())


def scores(catalog, assigned):
    """01_delta.py's acceptance numbers of a located catalog and its assigned picks: matches of
    the reviewed P picks within 1 s at the same station, and the origin against the target."""
    out = dict(events=len(catalog), located=sum(e.preferred_origin() is not None and e.preferred_origin().method_id
                                               is not None and e.preferred_origin().method_id.id.endswith("hypoinverse")
                                               for e in catalog))
    errors = []
    for r in reviewed.itertuples():
        a = assigned[assigned.station == r.station]
        if len(a):
            d = (a.time - r.time).dt.total_seconds().abs()
            if d.min() <= 1:
                errors.append(float((a.time.iloc[int(d.argmin())] - r.time).total_seconds()))
    out.update(associated=len(assigned), matched=len(errors),
               median_abs_error=float(np.median(np.abs(errors))) if errors else None)
    if out["located"] == 1:
        o = catalog[0].preferred_origin()
        out.update(time_error=float(o.time - obspy.UTCDateTime(target["time"])),
                   epicentral_km=distance(o.latitude, o.longitude, 38.127, -121.6428333),
                   depth_km=o.depth / 1000, depth_error_km=abs(o.depth / 1000 - target["depth"]),
                   rms=o.quality.standard_error)
    return out


# The experiment: seis's own chain with FilterPicker in legacy mode (1.1.0's picks) and the model's
# first 20 layers, to separate those two documented differences from the rest of the chain.
legacy_picks = pick.filterpicker(filtered, legacy_filterpicker110=True).sort_values("time").reset_index(drop=True)
legacy_events = octo.associate(legacy_picks, inv, model, **association)
legacy_located = hypo.locate(core.to_catalog(legacy_events), inv, model20)
seis_assigned = associations.picks.assign(time=lambda d: pd.to_datetime(d.time))
e2e_assigned = e2e_events.picks.assign(time=lambda d: pd.to_datetime(d.time))
end_to_end = dict(seis=scores(located, seis_assigned), seis_20_layers=scores(seis20, seis_assigned),
                  oracles=scores(e2e_located, e2e_assigned),
                  seis_legacy_picks_20_layers=scores(legacy_located, legacy_events.picks.assign(
                      time=lambda d: pd.to_datetime(d.time))),
                  oracle_picks=len(e2e_picks),
                  velocity_vs_seis=float(co.compare_traces(seis.Stream(verticals(vel)), e2e_vertical).relative.max()))

# --- Tolerances, observed values and verdicts ----------------------------------------------------
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", picks="filterpicker 1.1.0 (Bagagli's NumPy reimplementation of FilterPicker)",
                 association="PyOcto 0.2.2", location="Hypoinverse 1.41 (hyp2000, seis bbe14a0 vendor/, line endings only)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum())),
    bandpass=dict(tolerance=1e-11, traces=len(bandpass_rows), observed=float(bandpass_rows.relative.max()),
                  identical_samples=int(bandpass_rows.identical.sum()), samples=int(bandpass_rows.samples.sum())),
    filterpicker=dict(pick_summary, uncertainty_tolerance=1e-12),
    octo=octo_summary,
    hypoinverse=dict(model_layers=len(z), layers_read=20, default=hypo_summary, legacy=legacy_summary,
                     seis_21_vs_20_layers=layer_summary),
    end_to_end=end_to_end,
    settings=dict(response=response, taper=dict(max_percentage=0.05, type="hann", max_length=1), band=band,
                  filterpicker=dict(pick.DEFAULTS["filterpicker"]), association=association,
                  pyocto_model="seis's travel-time table of the model (plfd eikonal, 1000 m), as a PyOcto "
                               "VelocityModel1D file, tolerance 2 s, surface velocities the model's top layer",
                  hypoinverse=dict(hypo.DEFAULTS)),
)
save("oracle_comparison", summary)
shutil.rmtree(work)
print(json.dumps(summary, indent=1, default=str)[:4000])
