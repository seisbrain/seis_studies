# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The original programs and other packages on the first draw.

1. swprocess images the same records of the shots and of the line; its largest value at each
   frequency beside seis's picks. Writes results/oracle_image.csv.
2. The two stations: sacmft96 of CPS and NoisePy on the same day of noise, and sacmft96 on the same
   clean blows, where seis measured (almost) nothing. Writes results/oracle_pair.csv.
3. srfdis96 of CPS on the profiles that seis found: do they have the curve that seis says they have?
   Writes results/oracle_models.csv.

First each copy of a step of seis is checked against what this run wrote. results/oracle_summary.csv
has the numbers of all three.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import waves  # noqa: E402
import seis  # noqa: E402
from seis import surface  # noqa: E402
from seis.core import earth  # noqa: E402
from seis.surface import _measurement  # noqa: E402  (private: for one experiment, see `any_envelope`)
from seis.test.reference import surface as cps  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
TRUE = pd.read_csv(RESULTS / "true_curves.csv")
CURVES = pd.read_csv(RESULTS / "curves.csv").query("draw == 0")
BLOWS = (500.0, 1000.0, 2000.0, 3000.0)


def elsewhere(name, **given):
    given = {k: np.asarray(v).tolist() for k, v in given.items()}
    run = subprocess.run([os.environ["SEIS_DISPERSION_PYTHON"], "-I", str(HERE / "elsewhere.py")],
                         input=json.dumps([name, given]), capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stderr[-2000:])
    return [np.array(a, float) for a in json.loads(run.stdout.splitlines()[-1])]


def truth(site, of, periods, mode=0):
    t = TRUE[(TRUE.site == site) & (TRUE.velocity_type == of) & (TRUE["mode"] == mode)]
    return np.interp(periods, t.period, t.velocity, left=np.nan, right=np.nan)


def same(found, what):
    """Stops unless `found` is what the study wrote."""
    wrote = CURVES[np.logical_and.reduce([CURVES[k] == v for k, v in what.items()])]
    if len(found) != len(wrote) or not np.allclose(found.velocity, wrote.velocity, atol=0.0051, rtol=0):
        sys.exit(f"{what}: not the results of this run")
    return found


def images():
    stacks = np.load(waves.DATA / "stacks.npz")
    rows = []
    for site in case.SITES:
        records = waves.shots(site, 0)
        found = same(measuring.caught(lambda: measuring.curve_from_shots(records))[0], dict(site=site, what="shots"))
        alive = records.std(2).min(0) > 0  # swprocess has no rule for a geophone that recorded nothing
        lots = [("shots", found, [(r[alive], case.SHOTS["geophones"][alive]) for r in records], case.SHOTS["rate"], (4.0, 60.0))]
        found = CURVES[(CURVES.site == site) & (CURVES.what == "line") & (CURVES.kind == "all around")
                       & (CURVES.minutes == 60 * case.HOURS)]
        line = stacks[f"{site}-line"][:, :, 0]  # (sensor, lag)
        half = line[:, line.shape[1] // 2:]
        alive = half.std(1) > 0
        lots.append(("line", found, [(half[alive], case.NOISE["line"][alive])], case.NOISE["rate"], (1.0, 8.0)))
        for what, found, records, rate, band in lots:
            peaks = []
            for x, places in records:
                f, v = elsewhere("swprocess", x=x, step=1 / rate, places=places, velocities=measuring.SPEEDS[what], band=band)
                peaks.append(v)
            theirs = pd.DataFrame(dict(site=site, what=what, period=1 / f, swprocess=np.median(peaks, axis=0))).sort_values("period")
            order = found.sort_values("period")
            theirs["seis"] = np.interp(theirs.period, order.period, order.velocity, left=np.nan, right=np.nan)
            modes = np.array([truth(site, "phase", theirs.period, m) for m in range(4)])
            theirs["true"] = modes[0]
            off = 100 * np.nan_to_num(np.abs(modes / theirs.swprocess.to_numpy() - 1), nan=np.inf)
            theirs["nearest_mode"], theirs["nearest_off"] = off.argmin(0), off.min(0)
            rows.append(theirs)
    return pd.concat(rows, ignore_index=True)


def original_filter(x, distance, site):
    """The largest envelope at each period by sacmft96, by the period that it measured on the wave."""
    t = cps.multiple_filter(x, 1 / case.NOISE["rate"], distance, periods=(0.2, 0.75), velocities=(100.0, 2500.0))
    top = t.loc[t.groupby("period").amplitude.idxmax()]
    return pd.DataFrame(dict(period=top.instantaneous_period, velocity=top.velocity))


def any_envelope(clean, far):
    """seis without its rule that the curve ends where the envelope is not that of one wave (its
    width squared more than 30 % off): the experiment that tells what leaves the periods out."""
    limit, _measurement.MAX_ODD = _measurement.MAX_ODD, np.inf
    try:
        return measuring.caught(lambda: measuring.curve_from_one(clean, far))[0]
    finally:
        _measurement.MAX_ODD = limit


def pairs():
    stacks = np.load(waves.DATA / "stacks.npz")
    rows = []

    def add(site, records, program, of, t):
        t = pd.DataFrame(t)
        t = t[(t.period >= 0.2) & (t.period <= 0.75)]
        true = truth(site, of, t.period)
        if not len(t):
            t, true = pd.DataFrame(dict(period=[np.nan], velocity=[np.nan])), np.nan
        rows.append(t.assign(site=site, records=records, program=program, velocity_type=of, true=true))

    for site in case.SITES:
        both = stacks[f"{site}-pair"][1, :, 0].astype(float)  # W with E; the first row is W with itself
        n = len(both) // 2
        folded = (both[n:] + both[n::-1]) / 2  # both sides as one, as seis takes them
        name = f"{case.HOURS} h of noise"
        mine = CURVES[(CURVES.site == site) & (CURVES.what == "pair") & (CURVES.kind == "all around") & (CURVES.minutes == 60 * case.HOURS)]
        for of in ("phase", "group"):
            add(site, name, "seis", of, mine[mine.velocity_type == of][["period", "velocity"]])
        add(site, name, "sacmft96", "group", original_filter(folded, measuring.APART, site))
        periods, speeds = np.linspace(0.2, 0.75, 56), np.arange(100.0, 2500.1, 5.0)
        t, v = elsewhere("noisepy", x=folded, step=1 / case.NOISE["rate"], distance=measuring.APART, periods=periods, velocities=speeds)
        add(site, name, "NoisePy", "group", dict(period=t, velocity=v))
        for far in BLOWS:
            clean = waves.seismogram(site, far)
            name_far = f"clean blow, {far:g} m"
            found = same(measuring.caught(lambda: measuring.curve_from_one(clean, far))[0], dict(site=site, kind=name_far))
            add(site, name_far, "seis", "group", found[["period", "velocity"]])
            add(site, name_far, "seis without the envelope rule", "group", any_envelope(clean, far)[["period", "velocity"]])
            add(site, name_far, "sacmft96", "group", original_filter(np.r_[clean, np.zeros(len(clean))], far, site))
    out = pd.concat(rows, ignore_index=True)
    return out[["site", "records", "program", "velocity_type", "period", "velocity", "true"]]


def models():
    layers = pd.read_csv(RESULTS / "profiles.csv").query("draw == 0 and setting == 'default'")
    rows = []
    for (site, way, start), t in layers.groupby(["site", "way", "start"], sort=False):
        # (without the half-space, which the study does not judge: the last layer goes on for ever)
        vp = earth.vp_from_vs(t.vs)
        model = seis.LayeredModel(depth_min=t.top, vp=vp, vs=t.vs, density=earth.density_from_vp(vp))
        waves_ = 2 * t.bottom.max()
        periods = np.geomspace(max(0.02, 2 * t.bottom.iloc[0] / t.vs.iloc[0]), waves_ / t.vs.iloc[-1], 30)
        ours = surface.dispersion(model, periods).query("velocity_type == 'phase' and mode == 0")
        # srfdis96 looks for the modes in steps of 5 m/s and misses two that lie within one step
        # (seis's PORTING.md): so once more with steps of 0.25 m/s
        usual, fine = (cps.dispersion(model.to_frame(), periods, velocity_step=step).query("mode == 0")
                       for step in (5.0, 0.25))
        both = ours[["period", "velocity"]].merge(usual[["period", "velocity"]], on="period", suffixes=("", "_original")).merge(
            fine[["period", "velocity"]].rename(columns={"velocity": "fine"}), on="period")
        rows.append(pd.DataFrame(dict(site=site, way=way, start=start, period=both.period, seis=both.velocity,
                                      original=both.velocity_original, original_fine_steps=both.fine)))
    return pd.concat(rows, ignore_index=True)


def main():
    rows = []
    image = images()
    image.round(5).to_csv(RESULTS / "oracle_image.csv", index=False)
    for (site, what), t in image.groupby(["site", "what"], sort=False):
        on = t[t.seis.notna()]
        off = 100 * (on.swprocess / on.seis - 1).abs()
        rows += [dict(part="image", site=site, of=what, program="swprocess", compared="seis's picks", values=len(on), median=off.median(), largest=off.max())]
        for name in ("seis", "swprocess"):
            off = 100 * (on[name] / on.true - 1).abs()
            rows += [dict(part="image", site=site, of=what, program=name, compared="truth, where seis picked", values=len(on),
                          median=off.median(), largest=off.max(), within_5_percent=int((off < 5).sum()))]
        rest = t[t.seis.isna() & t.true.notna()]
        off = 100 * (rest.swprocess / rest.true - 1).abs()
        higher = int((rest.nearest_off[rest.nearest_mode > 0] < 5).sum())
        rows += [dict(part="image", site=site, of=what, program="swprocess", compared="truth, where seis left it out", values=len(rest), median=off.median(), largest=off.max(),
                      within_5_percent=int((off < 5).sum()), within_5_percent_of_a_higher_mode=higher)]
    pair = pairs()
    pair.round({"period": 5, "velocity": 2, "true": 2}).to_csv(RESULTS / "oracle_pair.csv", index=False)
    for (site, records, program, of), t in pair.groupby(["site", "records", "program", "velocity_type"], sort=False):
        off = 100 * (t.velocity / t.true - 1).abs()
        rows.append(dict(part="pair", site=site, of=f"{records}: {of}", program=program, compared="truth", values=int(t.velocity.notna().sum()),
                         median=off.median(), largest=off.max(), within_5_percent=int((off < 5).sum())))
    model = models()
    model.round({"period": 5, "seis": 3, "original": 3, "original_fine_steps": 3}).to_csv(RESULTS / "oracle_models.csv", index=False)
    for name, program in (("original", "srfdis96"), ("original_fine_steps", "srfdis96, fine steps")):
        off = 100 * (model.seis / model[name] - 1).abs()
        rows.append(dict(part="models", site="both", of="profiles found", program=program, compared="seis's curve of the same layers",
                         values=int(off.notna().sum()), median=off.median(), largest=off.max(),
                         beyond_a_thousandth_percent=int((off > 0.001).sum()), without_a_mode_in_seis=int(model.seis.isna().sum())))
    out = pd.DataFrame(rows).astype({c: "Int64" for c in ("within_5_percent", "within_5_percent_of_a_higher_mode", "beyond_a_thousandth_percent",
                                                         "without_a_mode_in_seis")})
    out.round(4).to_csv(RESULTS / "oracle_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
