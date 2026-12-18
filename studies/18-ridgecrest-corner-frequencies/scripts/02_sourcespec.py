# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Run SourceSpec's first S pass with the same records, picks and uniform model."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from obspy import UTCDateTime
from obspy.core.event import Catalog, Event, Origin, Pick, WaveformStreamID

import yaml
import pandas as pd
import seis
import seis.io as sio
import seis.waveform as wf

STUDY = Path(__file__).resolve().parents[1]
data = STUDY / "data/ridgecrest-source"
out = STUDY / "results"
# SourceSpec 1.8 runs in its own environment (REPRODUCE.md); resolve the
# default relative to the study folder, before changing cwd.
command = (
    Path(
        os.environ.get(
            "SOURCESPEC", STUDY / ".venv-sourcespec/bin/source_spec"
        )
    )
    .expanduser()
    .absolute()
)
cli = [str(command.with_name("python")), "-I", str(command)]
work = STUDY / "tmp"
work.mkdir(exist_ok=True)
settings = json.loads((out / "settings.json").read_text())
selection = settings["components"]["S"]
# SourceSpec takes velocities in km/s and density in kg/m³.
config = {
    "wave_type": "S",
    "ignore_vertical": True,
    "correct_instrumental_response": False,
    "trace_units": "vel",
    "mis_oriented_channels": "Z, 1, 2",
    "vp_source": settings["vp"] / 1000,
    "vs_source": settings["vs"] / 1000,
    "vp_stations": settings["vp"] / 1000,
    "vs_stations": settings["vs"] / 1000,
    "vp_tt": settings["vp"] / 1000,
    "vs_tt": settings["vs"] / 1000,
    "rho_source": settings["density"],
    "rho_stations": settings["density"],
    "free_surface_amplification": settings["free_surface"],
    "rps": settings["radiation"][1],
    "noise_pre_time": settings["noise_pre"],
    "signal_pre_time": settings["signal_pre"],
    "win_length": settings["window"],
    "weighting": "noise",
    "t_star_min_max": ", ".join(map(str, settings["t_star_bounds"])),
    "ks": 0.21,
    "plot_show": False,
    "plot_save": False,
    "plot_station_map": False,
}
for instrument in ("shortp", "broadb"):
    config[f"bp_freqmin_{instrument}"] = settings["pre_filter"][0]
    config[f"bp_freqmax_{instrument}"] = settings["pre_filter"][-1]
    config[f"freq1_{instrument}"], config[f"freq2_{instrument}"] = settings["band"]

raw = seis.read(data / "waveforms.mseed")
vel = raw.remove_response(
    seis.read_inventory(data / "stations.xml"),
    output="VEL",
    pre_filt=tuple(settings["pre_filter"]),
)
catalog = sio.read_events(data / "events.xml")
fits = pd.read_csv(out / "stations.csv").query("phase == 'S'")


def number(field):
    """NumPy 2 can leave a scalar wrapper in SourceSpec 1.8 YAML."""
    value = str(field["value"])
    if value.startswith("np.float64("):
        value = value.removeprefix("np.float64(").removesuffix(")")
    return float(value)


runs = []
station_rows = []
parameters = ("Mw", "fc", "t_star")
for origin in catalog.origins.query("preferred").itertuples():
    event = int(origin.event_id.split("=")[-1])
    picks = catalog.picks
    picks = picks[(picks.event_id == origin.event_id) & picks.station.isin(selection)]
    assert all(set(g.phase_hint) == {"P", "S"} for _, g in picks.groupby("station"))
    assert set(picks.station) == set(selection)
    traces = seis.Stream(
        [
            tr
            for tr in vel
            if tr.stats.channel[-1] in selection.get(tr.stats.station, "")
            and tr.stats.starttime.ns <= origin.time.value <= tr.stats.endtime.ns
        ]
    )
    ids = sorted(tr.id for tr in traces)
    expected = sorted(
        f"{row.network}.{row.station}..{row.channel[:2]}{component}"
        for row in fits[fits.event_id == event].itertuples()
        for component in row.components
    )
    assert ids == expected and len(ids) == 12
    source = Origin(
        time=UTCDateTime(ns=origin.time.value),
        latitude=origin.latitude,
        longitude=origin.longitude,
        depth=origin.depth,
    )
    quake = Event(
        resource_id=f"smi:local/{event}",
        origins=[source],
        preferred_origin_id=source.resource_id,
    )
    for row in picks.itertuples():
        quake.picks.append(
            Pick(
                time=UTCDateTime(ns=row.time.value),
                phase_hint=row.phase_hint,
                waveform_id=WaveformStreamID(
                    network_code=row.network,
                    station_code=row.station,
                    location_code=row.location,
                    channel_code=row.channel,
                ),
            )
        )
    with tempfile.TemporaryDirectory(dir=work) as folder:
        path = Path(folder)
        Catalog(events=[quake]).write(str(path / "event.xml"), format="QUAKEML")
        wf.to_obspy(traces).write(
            str(path / "selected.mseed"), format="MSEED", encoding="FLOAT64"
        )
        (path / "source_spec.conf").write_text(
            "".join(f"{key} = {value}\n" for key, value in config.items())
        )
        args = [
            *cli,
            "-c",
            "source_spec.conf",
            "-t",
            "selected.mseed",
            "-q",
            "event.xml",
            "-w",
            str(data / "stations.xml"),
            "-o",
            "output",
        ]
        result = subprocess.run(args, cwd=path, text=True, capture_output=True)
        print(result.stdout, result.stderr, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
        folder = path / "output" / str(event)
        report = yaml.safe_load((folder / f"{event}.ssp.yaml").read_text())
        log = (folder / f"{event}.ssp.log").read_text()
        # Check that SourceSpec found actual picks for every component.
        found = {
            phase: sum(f"{seed}: found {phase} pick" in log for seed in ids)
            for phase in "PS"
        }
        assert found == {"P": len(ids), "S": len(ids)}
        info = report["event_info"]
        assert info["event_id"] == event and info["depth_in_km"] == origin.depth / 1000
        assert (
            info["vp_in_km_s"] == config["vp_source"]
            and info["vs_in_km_s"] == config["vs_source"]
        )
        assert info["rho_in_kg_m3"] == settings["density"]
        for seed, station in report["station_parameters"].items():
            values = {k.lower(): number(station[k]) for k in parameters}
            values["fc_used"] = str(station["fc"]["outlier"]) in ("False", "np.False_")
            station_rows.append(dict(event_id=event, instrument=seed, **values))
        summary = report["summary_spectral_parameters"]
        assert summary["reference_statistics"] == "weighted_mean"
        means = {k.lower(): number(summary[k]["weighted_mean"]) for k in parameters}
        runs.append(
            dict(
                event=event,
                version=str(report["run_info"]["SourceSpec_version"]),
                channels=ids,
                station_count=len(selection),
                picks=picks.phase_hint.value_counts().to_dict(),
                channels_with_picks=found,
                exit_code=result.returncode,
                weighted_mean=means,
                fc_count=summary["fc"]["weighted_mean"]["nobs"],
            )
        )

# Compare all usable first-pass fits, even when excluded from an event mean.
fits = fits[fits.status == 0].copy()
fits["instrument"] = fits.network + "." + fits.station + ".." + fits.channel
columns = ["event_id", "instrument", "mw", "fc", "t_star", "fc_used", "components"]
paired = (
    fits[columns]
    .merge(
        pd.DataFrame(station_rows),
        on=["event_id", "instrument"],
        suffixes=("_seis", "_sourcespec"),
        validate="1:1",
    )
    .sort_values(["event_id", "instrument"])
)
paired["abs_mw"] = (paired.mw_seis - paired.mw_sourcespec).abs()
paired["abs_t_star"] = (paired.t_star_seis - paired.t_star_sourcespec).abs()
corners = paired[["fc_seis", "fc_sourcespec"]]
paired["fc_factor"] = corners.max(axis=1) / corners.min(axis=1)
paired.to_csv(out / "station_comparison.csv", index=False)
paired[["event_id", "instrument", "fc_seis", "fc_sourcespec"]].to_csv(
    STUDY / "fig/stations.csv", index=False
)

# Apply the story's event-level S benchmarks to the reference run separately.
# No station-level tolerance is specified in this story.
scores = []
limits = pd.read_csv(STUDY / "fig/corners.csv").query("group=='S'").set_index("event")
published = pd.read_csv(out / "published_s.csv").set_index("event")
averages = pd.read_csv(out / "averages.csv").query("phase=='S'").set_index("event")
for run in runs:
    event = run["event"]
    common = paired[paired.event_id == event]
    means = run["weighted_mean"]
    run["common_stations"] = len(common)
    run["median_station_differences"] = (
        common[["abs_mw", "abs_t_star", "fc_factor"]].median().to_dict()
    )
    run["contributing_channels"] = int(
        common.loc[common.fc_used_sourcespec, "components"].str.len().sum()
    )
    assert common.fc_used_sourcespec.sum() == run["fc_count"]
    run["event_fc_factor"] = max(means["fc"], averages.loc[event, "fc"]) / min(
        means["fc"], averages.loc[event, "fc"]
    )
    target = averages.loc[event, "study_mw"]

    def score(name, limit, value, passed):
        scores.append(
            dict(
                criterion=f"{event} SourceSpec {name}",
                limit=limit,
                observed=value,
                verdict="met" if passed else "missed",
                reason="Independent S first pass",
            )
        )

    score("S Mw", f"{target} ± 0.3", means["mw"], abs(means["mw"] - target) <= 0.3)
    for name, bounds in [("S corner", limits), ("SPAR/SSPEC S corner", published)]:
        lo, hi = bounds.loc[event, ["low", "high"]]
        score(name, f"{lo}–{hi} Hz", means["fc"], lo <= means["fc"] <= hi)
    score(
        "S channels",
        "≥6",
        run["contributing_channels"],
        run["contributing_channels"] >= 6,
    )
runs.sort(key=lambda r: r["event"])
record = dict(
    config=config,
    attempts=runs,
    fc_ratio=runs[0]["weighted_mean"]["fc"] / runs[1]["weighted_mean"]["fc"],
)
for name, rows in [("sourcespec.json", record), ("sourcespec_scores.json", scores)]:
    (out / name).write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
