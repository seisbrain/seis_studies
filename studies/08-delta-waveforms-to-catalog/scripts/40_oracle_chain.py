# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the chain, stage by stage on seis's own output from the stage before, then the
originals chained end to end (scripts/chain_oracle.py):

- response removal and band-pass: ObsPy 1.5.2, on the raw records and the original StationXML;
- picks: filterpicker 1.1.0 (a Python reimplementation of FilterPicker, not Lomax's program);
- association: PyOcto 0.2.2 and seis's `octo.compat`, which has its interface, on seis's picks;
- location: Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR), on the pick times it reads (its phase cards),
  and then with the trial hypocentre and the model as it reads them too, which explains what is left.

seis is rerun as scripts/01_delta.py runs it and must reproduce the results it wrote; then once
more in its legacy modes (`pick.legacy`, `octo.compat`'s `legacy_pyocto`, `hypo.legacy`),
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
if not (co.DOUBLE / "hyp2000").is_file():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")
assert co.ref_pyocto.available() and co.ref_pick.have_filterpicker110(), "pyocto==0.2.2 and filterpicker==1.1.0"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def distance(a, b, c, d):
    return gps2dist_azimuth(a, b, c, d)[0] / 1000


# --- seis, as scripts/01_delta.py runs it ---------------------------------------------------------
st = seis.spool(root / "waveforms.mseed")
inv = seis.read_inventory(root / "stations.xml")
minimum = 6
zlim = (0, 30000)
control = (DATA / "hypodd/example2/hypoDD.inp").read_text().splitlines()
i = next(i for i, s in enumerate(control) if s.split() == ["21", "1.73"])
z, vp = [np.fromstring(line, sep=" ") * 1000 for line in control[i + 2:i + 4]]
model = seis.LayeredModel(depth_min=z, vp=vp, vs=vp / 1.73)
response = dict(output="VEL", pre_filt=(.3, .6, 25, 40), water_level=60, zero_mean=False, taper=False)
band = dict(freqmin=2, freqmax=15, corners=4, zerophase=False)
association = dict(depth_min=zlim[0], depth_max=zlim[1], min_picks=minimum, min_p_picks=minimum)
# (A taper of 0.99 s has 100 samples at each end, those of ObsPy's max_length=1.)
vel = st.detrend("time").taper(time=(.99, "s")).remove_response(inv, **response).to_obspy().sort()


def verticals(stream):
    """01_delta.py's choice: the first vertical of each station by channel code (HHZ before HNZ)."""
    chosen = {}
    for tr in sorted(stream.select(component="Z"), key=lambda tr: tr.stats.channel):
        chosen.setdefault(tr.stats.station, tr)
    return list(chosen.values())


vertical = obspy.Stream(verticals(vel))
filtered = seis.spool(vertical).tr.filter("bandpass", **band)
raw = pick.filterpicker(filtered).sort_values("time").reset_index(drop=True)
triggers = pd.read_csv(OUT / "triggers.csv", dtype={"location": str}, keep_default_na=False, parse_dates=["time"])
codes = ["network", "station", "location", "channel", "phase_hint"]
assert (raw[codes].to_numpy() == triggers[codes].to_numpy()).all()
assert (raw.time == triggers.time).all() and (raw.uncertainty == triggers.uncertainty).all()  # the study's picks
associations = octo.associate(raw, inv, model, **association).catalog
located = hypo.locate(associations, inv, model).catalog
# The study's assignments and predictions, every field as written.
cols = ["event_id", "network", "station", "location", "channel", "time", "phase_hint"]
assert associations.picks[cols].to_csv(index=False) == (OUT / "assigned.csv").read_text()
assert co.predictions_table(located).to_csv(index=False) == (OUT / "predictions.csv").read_text()
work = Path(tempfile.mkdtemp(prefix="seis-chain-"))  # the files of the originals

# --- Stage 1: response removal, ObsPy on the raw records and the original StationXML -----------
obspy_inv = obspy.read_inventory(str(root / "stations.xml"))
theirs = co.obspy_velocity(obspy.read(str(root / "waveforms.mseed")), obspy_inv, response)
response_rows = co.compare_traces(vel, theirs)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)

# --- Stage 2: band-pass of seis's verticals ------------------------------------------------------
bandpass_rows = co.compare_traces(filtered.to_obspy(), co.obspy_bandpass(vertical, **band))
bandpass_rows.to_csv(OUT / "oracle_bandpass.csv", index=False)

# --- Stage 3: FilterPicker on seis's filtered verticals -----------------------------------------
picks = co.filterpicker(filtered.to_obspy())
assert (np.sort(picks.time[picks.source == "seis"]) == np.sort(triggers.time)).all()  # the study's picks
picks.to_csv(OUT / "oracle_picks.csv", index=False)
pick_summary = dict(default=co.compare_picks(picks, "seis", "filterpicker110"),
                    legacy=co.compare_picks(picks, "seis_legacy", "filterpicker110"))

# --- Stage 4: association of seis's picks -------------------------------------------------------
stage_octo = co.Associators(raw, inv, model, work, **association)
pyocto = stage_octo.pyocto()
octo_summary = dict(default=co.compare_octo(stage_octo.seis(), pyocto),
                    legacy=co.compare_octo(stage_octo.seis(legacy=True), pyocto),
                    # The study's own events: `octo.associate` makes its tables of travel times itself.
                    study=dict(co.compare_events(associations, stage_octo.catalog(pyocto)), input=co.STUDY_EVENTS),
                    stations=len(stage_octo.stations), picks=len(raw), time_before=stage_octo.settings["time_before"])
pyocto[0].assign(picks=pyocto[1].sort_values("pick_idx").groupby("event_idx").pick_idx.agg(list)).to_csv(
    OUT / "oracle_octo_events.csv", index=False)

# --- Stage 5: location of seis's catalog ----------------------------------------------------------
# Hypoinverse 1.41 reads at most 20 layers of a CRH model (NLYR = 20, `hycrh.for`) and ignores the
# rest; the model has 21, the last the mantle from 26 km. seis has no such limit (its PORTING.md,
# "No fixed array limits"), and seis's reference wrapper refuses to write more than 20. Both run
# on the first 20 layers, what the original would read; seis's 21 against its 20 shows the layer.
model20 = seis.LayeredModel(depth_min=z[:20], vp=vp[:20], vs=vp[:20] / 1.73)
seis20 = hypo.locate(associations, inv, model20).catalog
stage_files = work / "hyp2000-seis-picks"
stage_files.mkdir()
oracle_located = co.ref_hypo.locate(associations, inv, model20, workdir=stage_files)
# `hypo.locate` takes the depths of the layers as below sea level, Hypoinverse as below the stations:
# for the comparison seis has them there too, and the study's way against that shows what it does.
ground20 = co.below_stations(associations, inv, model20)
hypo_rows, hypo_summary = co.compare_locations(ground20, oracle_located)
_, legacy_summary = co.compare_locations(hypo.legacy.locate(associations, inv, model20).catalog, oracle_located)
_, study_summary = co.compare_locations(located, oracle_located)
_, layer_summary = co.compare_locations(located, seis20)
_, datum_summary = co.compare_locations(seis20, ground20)
# seis's reference wrapper writes rounded files: the pick times to the phase cards (0.01 s), the trial
# hypocentre (the catalog's origin) to the archive header (0.01 s, 0.01 minute, 0.01 km), and the layers
# to CRH files (0.001 km/s; this model's velocities have four decimals). seis starts from the catalog's
# trial and has the model in full. So: seis on the card times, with the trial, the model, or every input
# as hyp2000 read it (seis-hypoinverse PORTING.md, "Reference inputs and the stop test").
FILE_RUNS = {"card times": ("times",), "card times and header trial": ("times", "trial"),
             "card times and CRH model": ("times", "model"), "every input as read": co.FILE_INPUTS}
cards, *_ = co.as_read(associations, inv, model20, stage_files, ("times",))
moved = (cards.picks.time - associations.picks.time).abs()
stage_on_files, file_rows = co.on_files(associations, inv, model20, oracle_located, stage_files, FILE_RUNS)
pd.concat([hypo_rows.assign(mode="default"), file_rows]).to_csv(OUT / "oracle_locations.csv", index=False)
pd.concat([co.arrivals_table(ground20, oracle_located).assign(mode="default"),
           co.arrivals_table(co.below_stations(cards, inv, model20), oracle_located).assign(mode="default, card times")]).to_csv(
    OUT / "oracle_arrivals.csv", index=False)

# --- End to end: ObsPy -> filterpicker 1.1.0 -> PyOcto -> Hypoinverse ----------------------------
e2e_vertical = obspy.Stream(verticals(theirs))
e2e_filtered = co.obspy_bandpass(e2e_vertical, **band)
e2e_picks = co.picks_table(co.filterpicker(e2e_filtered), "filterpicker110")
chain = co.Associators(e2e_picks, inv, model, work / "chain", **association)
e2e_events = chain.catalog(chain.pyocto())
e2e_located = co.ref_hypo.locate(e2e_events, inv, model20)
reviewed = pd.read_csv(OUT / "reviewed.csv", parse_dates=["time"])
target = json.loads((OUT / "target.json").read_text())


def scores(catalog):
    """01_delta.py's acceptance numbers of a located catalog: matches of the reviewed P picks within 1 s at
    the same station, and the origin against the target."""
    origins = hypo.origin_table(catalog).query("preferred")
    errors = []
    for r in reviewed.itertuples():
        d = (catalog.picks.time[catalog.picks.station == r.station] - r.time).dt.total_seconds()
        if len(d) and d.abs().min() <= 1:
            errors.append(d[d.abs().idxmin()])
    out = dict(events=len(catalog.events), located=len(origins), associated=len(catalog.picks), matched=len(errors),
               median_abs_error=float(np.median(np.abs(errors))) if errors else None)
    if len(origins) == 1:
        o = origins.iloc[0]
        out.update(time_error=(o.time.tz_localize("UTC") - pd.Timestamp(target["time"])).total_seconds(),
                   epicentral_km=distance(o.latitude, o.longitude, 38.127, -121.6428333),
                   depth_km=o.depth / 1000, depth_error_km=abs(o.depth / 1000 - target["depth"]), rms=o.standard_error)
    return out


# The experiment: seis's own chain with FilterPicker in legacy mode (1.1.0's picks) and the model's
# first 20 layers, to separate those two documented differences from the rest of the chain: the
# same picks as the originals' chain? the same event? and Hypoinverse on that chain's catalog.
legacy_picks = pick.legacy.filterpicker(filtered).sort_values("time").reset_index(drop=True)
legacy_events = octo.associate(legacy_picks, inv, model, **association).catalog
key = ["network", "station", "location", "channel", "time", "uncertainty"]
same_picks = legacy_picks[key].equals(e2e_picks[key])
same_events = co.by_station_and_time(legacy_events).keys() == co.by_station_and_time(e2e_events).keys()
chain_files = work / "hyp2000-originals-picks"
chain_files.mkdir()
legacy_chain_oracle = co.ref_hypo.locate(legacy_events, inv, model20, workdir=chain_files)
chain_on_files, _ = co.on_files(legacy_events, inv, model20, legacy_chain_oracle, chain_files, FILE_RUNS)
# The original's own sensitivity to its trial, on both catalogs: the 81 header trials within one unit of
# the one it read, with both of seis's modes on the same files.
trials = {"seis's picks": co.header_trials(stage_files, 0, work / "trials-seis-picks"),
          "the originals' picks": co.header_trials(chain_files, 0, work / "trials-originals-picks")}
pd.concat([rows.assign(picks=picks_) for picks_, rows in trials.items()]).to_csv(
    OUT / "oracle_header_trials.csv", index=False)
# seis's legacy Hypoinverse mode restores the original's documented precision accidents (truncated
# travel times, integer azimuths, rounded coordinates and datum, the midpoint ray search: its
# PORTING.md); on the same catalog it isolates them from the rest.
legacy_chain = {mode: co.compare_locations(locate(legacy_events, inv, model20), legacy_chain_oracle)[1]
                for mode, locate in co.MODES.items()}
# The event's depth is poorly constrained, so its location is sensitive to the 0.01 s of the phase
# cards. seis on 100 draws of pick times that all give the same cards: how far from the original's
# location does that alone move seis, in both modes? An observed difference within that spread is the
# cards' precision.
legacy_cards, *_ = co.as_read(legacy_events, inv, model20, chain_files, ("times",))
draws = co.on_moved_picks(legacy_cards, inv, model20, legacy_chain_oracle, seed=20231018)
card_spread = dict(draws=100, largest_offset=0.005) | {
    mode: {k: dict(median=float(g[k].median()), p95=float(g[k].quantile(.95)), max=float(g[k].max()))
           for k in ("horizontal", "depth", "time", "rms", "residual", "weight")}
    for mode, g in draws.groupby("mode")}
end_to_end = dict(seis=scores(located), seis_20_layers=scores(seis20), oracles=scores(e2e_located),
                  seis_legacy_picks_20_layers=scores(hypo.locate(legacy_events, inv, model20).catalog),
                  oracle_picks=len(e2e_picks),
                  velocity_vs_seis=float(co.compare_traces(vertical, e2e_vertical).relative.max()),
                  legacy_picks_equal_oracle_chain_picks=same_picks,
                  legacy_chain_events_equal_oracle_chain_events=same_events,
                  legacy_chain_location=legacy_chain["default"], legacy_chain_location_legacy_mode=legacy_chain["legacy"],
                  legacy_chain_card_precision_spread=card_spread,
                  legacy_chain_on_files=chain_on_files,
                  header_trials={picks_: co.summarize_trials(rows) for picks_, rows in trials.items()},
                  legacy_chain_depth_uncertainty_km=float(hypo.origin_table(legacy_chain_oracle).depth_uncertainty.iloc[0]) / 1000,
                  # The original on both chains' catalogs: the same picks, from the trials of the two associators.
                  hypoinverse_on_both_chains=co.compare_events(legacy_chain_oracle, e2e_located))

# --- Tolerances, observed values and verdicts ----------------------------------------------------
def within(observed, tolerance):
    return ("identical" if observed == 0 else
            "agrees within tolerance" if observed <= tolerance else "differs: not explained")


lp, od = pick_summary["legacy"], octo_summary["default"]
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", picks="filterpicker 1.1.0 (Bagagli's NumPy reimplementation of FilterPicker)",
                 association="PyOcto 0.2.2", location="Hypoinverse 1.41 (hyp2000, seis's vendor/, line endings only)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum()),
                  verdict=within(float(response_rows.relative.max()), 1e-9)),
    bandpass=dict(tolerance=1e-11, traces=len(bandpass_rows), observed=float(bandpass_rows.relative.max()),
                  identical_samples=int(bandpass_rows.identical.sum()), samples=int(bandpass_rows.samples.sum()),
                  verdict=within(float(bandpass_rows.relative.max()), 1e-11)),
    filterpicker=dict(pick_summary,
                      verdict="differs: documented deviation (seis-pick PORTING.md, FilterPicker differences 1-5)",
                      legacy_verdict="identical" if lp["seis_legacy"] == lp["filterpicker110"] == lp["same_sample"]
                      == lp["same_band"] == lp["same_uncertainty"] else "differs: not explained"),
    octo=dict(octo_summary, compared="octo.compat with PyOcto, on the same files of travel times",
              verdict="identical" if od["identical"] == od["seis_events"] == od["oracle_events"]
              and od["residual"] == 0 else "differs: not explained"),
    hypoinverse=dict(model_layers=len(z), layers_read=20,
                     default=dict(hypo_summary, input=co.SEIS_TIMES),
                     legacy=dict(legacy_summary, input=co.SEIS_TIMES),
                     default_verdict=co.files_verdict(stage_on_files, "default"),
                     legacy_verdict=co.files_verdict(stage_on_files, "legacy"),
                     study=dict(study_summary, input=co.STUDY_PLACES + " (and 21 layers, not 20), so no verdict"),
                     on_files=stage_on_files,
                     picks_moved_to_card_times=int((moved > pd.Timedelta(0)).sum()), picks=len(moved),
                     largest_move=moved.max().total_seconds(),
                     layers_below_sea_level_vs_below_stations=datum_summary,
                     seis_21_vs_20_layers=layer_summary,
                     verdict_21_layers="differs: documented deviation (seis-hypoinverse PORTING.md, No fixed array limits)"),
    end_to_end=dict(end_to_end, legacy_chain_verdict=co.files_verdict(chain_on_files, "default"),
                    legacy_chain_legacy_mode_verdict=co.files_verdict(chain_on_files, "legacy"),
                    legacy_chain_location_input=co.SEIS_TIMES),
    settings=dict(response=response, taper=dict(max_percentage=0.05, type="hann", max_length=1), band=band,
                  association=association, octo=dict(octo.SETTINGS),
                  pyocto_model=f"files of travel times in the model's layers by seis's octo.compat, {stage_octo.DELTA} km apart, as PyOcto's "
                               f"{stage_octo.kind}, tolerance 2 s",
                  hypoinverse=dict(hypo.SETTINGS)),
)
summary["verdict"] = co.worst_verdict(
    response=summary["response"]["verdict"], bandpass=summary["bandpass"]["verdict"],
    picks=summary["filterpicker"]["verdict"], picks_legacy=summary["filterpicker"]["legacy_verdict"],
    association=summary["octo"]["verdict"],
    location=summary["hypoinverse"]["default_verdict"]["verdict"],
    location_legacy=summary["hypoinverse"]["legacy_verdict"]["verdict"],
    model_layers=summary["hypoinverse"]["verdict_21_layers"],
    end_to_end=summary["end_to_end"]["legacy_chain_verdict"]["verdict"],
    end_to_end_legacy=summary["end_to_end"]["legacy_chain_legacy_mode_verdict"]["verdict"])
# An experiment on inputs the study does not have, with a verdict of its own: both programs from the
# moved header trials.
summary["moved_inputs_verdict"] = co.worst_verdict(
    **{f"header trials, {picks_}": x["verdict"] for picks_, x in end_to_end["header_trials"].items()})
save("oracle_comparison", summary)
shutil.rmtree(work)
print(json.dumps(summary, indent=1, default=str)[:4000])
