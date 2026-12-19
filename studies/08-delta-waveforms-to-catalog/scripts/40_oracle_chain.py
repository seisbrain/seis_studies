# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the chain, stage by stage on seis's own output from the stage before, then the
originals chained end to end (scripts/chain_oracle.py):

- response removal and band-pass: ObsPy 1.5.2, on the raw records and the original StationXML;
- picks: filterpicker 1.1.0 (a Python reimplementation of FilterPicker, not Lomax's program);
- association: PyOcto 0.2.2 on the stations, picks, tables and settings seis's Octo passed on;
- location: Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR), on the pick times it reads (its phase cards),
  and then with the trial hypocentre and the model as it reads them too, which explains what is left.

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
# The study's predictions and assignments, every field as written (the same CSV text).
assert co.predictions_table(located, catalog, minimum).to_csv(index=False) == (OUT / "predictions.csv").read_text()
cols = ["event_id", "network", "station", "location", "channel", "time", "phase_hint"]
assert associations.picks[cols].reset_index(drop=True).to_csv(index=False) == (OUT / "assigned.csv").read_text()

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
stage_files = work / "hyp2000-seis-picks"
stage_files.mkdir()
oracle_located = co.hypoinverse(catalog, inv, model20, workdir=stage_files)
hypo_rows, hypo_summary = co.compare_locations(seis20, oracle_located)
legacy_rows, legacy_summary = co.compare_locations(hypo.locate(catalog, inv, model20, legacy_hypoinverse141=True),
                                                   oracle_located)
layer_rows, layer_summary = co.compare_locations(located, seis20)
# The experiment: seis on the pick times Hypoinverse reads from the wrapper's phase cards (0.01 s).
cards = co.on_cards(catalog)
moved = [abs(a.time - b.time) for e, f in zip(catalog, cards) for a, b in zip(e.picks, f.picks)]
cards20 = hypo.locate(cards, inv, model20)
cards_rows, cards_summary = co.compare_locations(cards20, oracle_located)
_, cards_legacy_summary = co.compare_locations(hypo.locate(cards, inv, model20, legacy_hypoinverse141=True),
                                               oracle_located)


# The cards are not the only input seis's reference wrapper rounds. It also writes the trial
# hypocentre (the catalog's origin) to the archive header, to 0.01 s, 0.01 minute and 0.01 km, and the
# layers to CRH files, at this seis commit to 0.01 km/s (this model's velocities have four decimals,
# and the files could hold three). seis starts from the catalog's trial and has the model in full. So:
# seis on the card times with the trial, the model, or every input as hyp2000 read it, and where each
# program's iterations stop (seis-hypoinverse PORTING.md at 31a10004, "Reference inputs and the stop
# test").
FILE_RUNS = {"card times": ("times",), "card times and header trial": ("times", "trial"),
             "card times and CRH model": ("times", "model"), "every input as read": tuple(co.FILE_INPUTS)}


def on_files(cat, theirs, workdir):
    """Both modes of seis on hyp2000's inputs in `workdir` against its locations `theirs`."""
    out = dict(oracle_iterations=co.stop_iterations(workdir))
    for name, inputs in FILE_RUNS.items():
        for mode in ("default", "legacy"):
            located_, iterations = co.locate_on_files(cat, inv, model20, workdir, inputs=inputs,
                                                      legacy_hypoinverse141=mode == "legacy")
            out[f"{name}, {mode}"] = dict(co.compare_locations(located_, theirs)[1], iterations=iterations,
                                          depth_km=[e.preferred_origin().depth / 1000 for e in located_])
    return out


stage_on_files = on_files(catalog, oracle_located, stage_files) | dict(
    header_trial=co.trial_moves(catalog, stage_files, 0))
pd.concat([hypo_rows.assign(input="seis's pick times"), cards_rows.assign(input="card times")]).to_csv(
    OUT / "oracle_locations.csv", index=False)
pd.concat([co.arrivals_table(seis20, oracle_located).assign(mode="default"),
           co.arrivals_table(cards20, oracle_located).assign(mode="default, card times")]).to_csv(
    OUT / "oracle_arrivals.csv", index=False)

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
# first 20 layers, to separate those two documented differences from the rest of the chain: the
# same picks as the originals' chain? the same event? and Hypoinverse on that chain's catalog.
legacy_picks = pick.filterpicker(filtered, legacy_filterpicker110=True).sort_values("time").reset_index(drop=True)
legacy_events = octo.associate(legacy_picks, inv, model, **association)
legacy_catalog = core.to_catalog(legacy_events)
legacy_located = hypo.locate(legacy_catalog, inv, model20)
key = ["network", "station", "location", "channel", "time", "uncertainty"]


def event_sets(events):
    """Each event's picks as sorted (station, time) pairs."""
    return sorted(sorted(zip(g.station, g.time.astype(str), strict=True)) for _, g in events.picks.groupby("event_id"))


chain_files = work / "hyp2000-originals-picks"
chain_files.mkdir()
legacy_chain_oracle = co.hypoinverse(legacy_catalog, inv, model20, workdir=chain_files)
chain_on_files = on_files(legacy_catalog, legacy_chain_oracle, chain_files) | dict(
    header_trial=co.trial_moves(legacy_catalog, chain_files, 0))
# The original's own sensitivity on this catalog. To its model: the CRH files with three decimals, as
# seis's reference wrapper writes them since seis#57 (31a10004; written here in its place, for this
# study's hyp2000); every other run here has the two it writes at this study's seis commit. And to its
# trial, on both catalogs: the 81 header trials within one unit of the one it read, with both of
# seis's modes on the same files.
fine_files = work / "hyp2000-three-decimals"
fine_files.mkdir()
co.hypoinverse_three_decimals(legacy_catalog, inv, model20, workdir=fine_files)
decimals = dict(
    note="hyp2000 on the originals' picks: model depth (km below the model top, as it prints it) and stop iteration",
    two_decimals_wrapper_at_bbe14a0=dict(model_depth_km=co.archive_model_depths(chain_files),
                                     iterations=co.stop_iterations(chain_files)),
    three_decimals_wrapper_since_31a10004=dict(model_depth_km=co.archive_model_depths(fine_files),
                                               iterations=co.stop_iterations(fine_files)),
    seis_on_two_decimals=co.one_event(chain_files), seis_on_three_decimals=co.one_event(fine_files))
trials = {"seis's picks": co.header_trials(stage_files, 0), "the originals' picks": co.header_trials(chain_files, 0)}
pd.concat([rows.assign(picks=picks_) for picks_, rows in trials.items()]).to_csv(
    OUT / "oracle_header_trials.csv", index=False)
_, legacy_chain_summary = co.compare_locations(legacy_located, legacy_chain_oracle)
_, legacy_chain_cards_summary = co.compare_locations(hypo.locate(co.on_cards(legacy_catalog), inv, model20),
                                                     legacy_chain_oracle)
# seis's legacy Hypoinverse mode restores the original's documented precision accidents (truncated
# travel times, integer azimuths, rounded coordinates and datum, the midpoint ray search: its
# PORTING.md); on the same catalog it isolates them from the rest.
_, legacy_chain_legacy_summary = co.compare_locations(
    hypo.locate(legacy_catalog, inv, model20, legacy_hypoinverse141=True), legacy_chain_oracle)
_, legacy_chain_legacy_cards_summary = co.compare_locations(
    hypo.locate(co.on_cards(legacy_catalog), inv, model20, legacy_hypoinverse141=True), legacy_chain_oracle)
# The event's depth is poorly constrained, so its location is sensitive to the 0.01 s of the phase
# cards. seis on 100 draws of pick times that all give the same cards (card time plus a uniform
# offset of at most 0.005 s, seeded): how far from the original's location does that alone move
# seis, in both modes? An observed difference within that spread is the cards' precision.
rng = np.random.default_rng(20231018)
legacy_cards = co.on_cards(legacy_catalog)
spread = {"default": [], "legacy": []}
for _ in range(100):
    draw = legacy_cards.replace(events=[e.replace(picks=[q.replace(time=q.time + float(rng.uniform(-0.005, 0.005)))
                                                         for q in e.picks]) for e in legacy_cards])
    for mode in spread:
        _, d = co.compare_locations(hypo.locate(draw, inv, model20, legacy_hypoinverse141=mode == "legacy"),
                                    legacy_chain_oracle)
        spread[mode].append(d["worst"])
card_spread = dict(draws=100, largest_offset=0.005) | {mode: {k: dict(median=float(np.median([w[k] for w in v])), p95=float(np.percentile([w[k] for w in v], 95)),
                              max=float(max(w[k] for w in v)))
                      for k in ("horizontal", "depth", "time", "rms", "residual", "weight")}
               for mode, v in spread.items()}
# The original on both chains' catalogs (the same picks in different pick objects): the same origin?
chains_same_origin = [(o.time, o.latitude, o.longitude, o.depth) == (r.time, r.latitude, r.longitude, r.depth)
                      for o, r in ((a.preferred_origin(), b.preferred_origin())
                                   for a, b in zip(legacy_chain_oracle, e2e_located, strict=True))]
seis_assigned = associations.picks.assign(time=lambda d: pd.to_datetime(d.time))
e2e_assigned = e2e_events.picks.assign(time=lambda d: pd.to_datetime(d.time))
end_to_end = dict(seis=scores(located, seis_assigned), seis_20_layers=scores(seis20, seis_assigned),
                  oracles=scores(e2e_located, e2e_assigned),
                  seis_legacy_picks_20_layers=scores(legacy_located, legacy_events.picks.assign(
                      time=lambda d: pd.to_datetime(d.time))),
                  oracle_picks=len(e2e_picks),
                  velocity_vs_seis=float(co.compare_traces(seis.Stream(verticals(vel)), e2e_vertical).relative.max()),
                  legacy_picks_equal_oracle_chain_picks=legacy_picks[key].reset_index(drop=True).equals(
                      e2e_picks[key].reset_index(drop=True)),
                  legacy_chain_events_equal_oracle_chain_events=event_sets(legacy_events) == event_sets(e2e_events),
                  legacy_chain_location=legacy_chain_summary, legacy_chain_location_cards=legacy_chain_cards_summary,
                  legacy_chain_location_legacy_mode=legacy_chain_legacy_summary,
                  legacy_chain_location_legacy_mode_cards=legacy_chain_legacy_cards_summary,
                  legacy_chain_card_precision_spread=card_spread,
                  legacy_chain_on_files=chain_on_files, crh_decimals=decimals,
                  header_trials={picks_: co.summarize_trials(rows) for picks_, rows in trials.items()},
                  legacy_chain_depth_uncertainty_km=float(legacy_chain_oracle[0].preferred_origin().depth_errors.uncertainty) / 1000,
                  hypoinverse_same_origin_on_both_chains=all(chains_same_origin))

# --- Tolerances, observed values and verdicts ----------------------------------------------------
def within(observed, tolerance):
    return ("identical" if observed == 0 else
            "agrees within tolerance" if observed <= tolerance else "differs: not explained")


lp = pick_summary["legacy"]
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", picks="filterpicker 1.1.0 (Bagagli's NumPy reimplementation of FilterPicker)",
                 association="PyOcto 0.2.2", location="Hypoinverse 1.41 (hyp2000, seis bbe14a0 vendor/, line endings only)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum()),
                  verdict=within(float(response_rows.relative.max()), 1e-9)),
    bandpass=dict(tolerance=1e-11, traces=len(bandpass_rows), observed=float(bandpass_rows.relative.max()),
                  identical_samples=int(bandpass_rows.identical.sum()), samples=int(bandpass_rows.samples.sum()),
                  verdict=within(float(bandpass_rows.relative.max()), 1e-11)),
    filterpicker=dict(pick_summary, uncertainty_tolerance=1e-12,
                      verdict="differs: documented deviation (seis-pick PORTING.md, FilterPicker differences 1-5)",
                      legacy_verdict="identical" if lp["seis_legacy"] == lp["filterpicker110"] == lp["same_sample"]
                      == lp["same_band"] == lp["same_uncertainty"] else "differs: not explained"),
    octo=dict(octo_summary, verdict="identical" if octo_summary["default"]["identical"] == octo_summary["default"]["seis_events"]
              == octo_summary["default"]["oracle_events"] and octo_summary["default"]["residual"] == 0
              else "differs: not explained"),
    hypoinverse=dict(model_layers=len(z), layers_read=20,
                     default=dict(hypo_summary, input=co.SEIS_TIMES),
                     legacy=dict(legacy_summary, input=co.SEIS_TIMES),
                     cards=dict(cards_summary, **co.files_verdict(stage_on_files, "default")),
                     cards_legacy=dict(cards_legacy_summary, **co.files_verdict(stage_on_files, "legacy")),
                     on_files=stage_on_files,
                     picks_moved_to_card_times=int(sum(m > 0 for m in moved)), picks=len(moved),
                     largest_move=float(max(moved)),
                     seis_21_vs_20_layers=layer_summary,
                     verdict_21_layers="differs: documented deviation (seis-hypoinverse PORTING.md, No fixed array limits)"),
    end_to_end=dict(end_to_end, legacy_chain_verdict=co.files_verdict(chain_on_files, "default"),
                    legacy_chain_legacy_mode_verdict=co.files_verdict(chain_on_files, "legacy"),
                    legacy_chain_location_input=co.SEIS_TIMES),
    settings=dict(response=response, taper=dict(max_percentage=0.05, type="hann", max_length=1), band=band,
                  filterpicker=dict(pick.DEFAULTS["filterpicker"]), association=association,
                  pyocto_model="seis's travel-time table of the model (plfd eikonal, 1000 m), as a PyOcto "
                               "VelocityModel1D file, tolerance 2 s, surface velocities the model's top layer",
                  hypoinverse=dict(hypo.DEFAULTS)),
)
summary["verdict"] = co.worst_verdict(
    response=summary["response"]["verdict"], bandpass=summary["bandpass"]["verdict"],
    picks=summary["filterpicker"]["verdict"], picks_legacy=summary["filterpicker"]["legacy_verdict"],
    association=summary["octo"]["verdict"],
    location=summary["hypoinverse"]["cards"]["verdict"], location_legacy=summary["hypoinverse"]["cards_legacy"]["verdict"],
    model_layers=summary["hypoinverse"]["verdict_21_layers"],
    end_to_end=summary["end_to_end"]["legacy_chain_verdict"]["verdict"],
    end_to_end_legacy=summary["end_to_end"]["legacy_chain_legacy_mode_verdict"]["verdict"])
# An experiment on inputs the study does not have, with a verdict of its own: both programs from the
# moved header trials and on the crust files with three decimals.
summary["moved_inputs_verdict"] = co.worst_verdict(
    **{f"header trials, {picks_}": x["verdict"] for picks_, x in end_to_end["header_trials"].items()},
    three_decimals=co.summarize_trials(pd.DataFrame([decimals["seis_on_three_decimals"]]))["verdict"])
save("oracle_comparison", summary)
shutil.rmtree(work)
print(json.dumps(summary, indent=1, default=str)[:4000])
