# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user does with the records, as seis's guides have it. No truth in here.

    curve_from_shots(records)           an image of the blows, and the curve picked on it
    correlations(records, start)        the noise of an hour: stacks of the line and of the pair
    curve_from_line(stacks)             an image of the line's stack, and the curve picked on it
    curves_from_pair(stacks, model)     phase and group velocities between the two far stations
    curve_from_one(record, distance)    group velocities from one blow at one station
    start_model(curve, kind)            what the inversion starts from: one of two models
    inverted(curve, model)              S velocity by depth: the model, and its layers as a table

What a guide leaves open is chosen once, here, and never changed after a look at the truth.
"""

import warnings

import numpy as np
import pandas as pd

import case
import seis
import seis.waveform as wf
from seis import surface
from seis.core import earth

S, N = case.SHOTS, case.NOISE
#: Trial velocities, evenly spaced in slowness (m/s).
SPEEDS = {"shots": 1 / np.linspace(1 / 100, 1 / 900, 300), "line": 1 / np.linspace(1 / 100, 1 / 1500, 300)}
#: Periods between the far stations, some 20 % apart as the guide asks (s).
PAIR_PERIODS = np.geomspace(0.2, 0.75, 8)
APART = float(np.diff(N["pair"])[0])  # of the two stations
FURTHER_ERROR = 0.01  # added to the uncertainty of each velocity, as the guide does


def caught(function):
    """`function()` and the names of the warnings it gave, each once."""
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        result = function()
    return result, sorted({w.category.__name__ for w in given})


def curve_from_shots(records):
    """`records`: an array (blow, geophone, sample)."""
    spool = seis.spool([
        seis.Patch.from_timeseries(x, start=f"2024-01-01T00:0{k}", step=1 / S["rate"], distance=S["geophones"])
        for k, x in enumerate(records)])
    images = spool.dispersion_phase_shift(SPEEDS["shots"], approx_resolution=1.0, approx_freq=(4.0, 60.0))
    return surface.pick_dispersion(images)


def _prepared(patch):
    return (wf.reject_windows(seis.spool(patch).chunk(time=60))
            .detrend("time").taper(time=0.05)
            .whiten(smooth_size=0.2, time=(0.8, 1.0, 7.5, 9.0))
            .normalize("time", norm="bit"))


def correlations(records, start):
    """`records`: an array (sensor, sample), those of the line first. Gives the stacks of both."""
    n = len(N["line"])
    line = seis.Patch.from_timeseries(records[:n], start=start, step=1 / N["rate"], distance=N["line"])
    pair = seis.Patch.from_timeseries(records[n:], start=start, step=1 / N["rate"], channel=["XX.W..HHZ", "XX.E..HHZ"])
    return (wf.stack(_prepared(line).correlate(distance=0.0, max_lag=8))[0].load(),
            wf.stack(_prepared(pair).correlate(seed_id="XX.W..HHZ", max_lag=40))[0].load())


def curve_from_line(stacks):
    """`stacks`: those of each hour, of which the mean is imaged as if a blow were at the first sensor."""
    whole = wf.stack(seis.spool(stacks))[0].select(lag_time=(0, None))
    image = whole.dispersion_phase_shift(SPEEDS["line"], approx_resolution=0.1, approx_freq=(1.0, 8.0))
    return surface.pick_dispersion(image)


def stations(apart):
    """Two on the equator: only how far apart they are counts."""
    return pd.DataFrame(dict(network="XX", station=["W", "E"], latitude=0.0, longitude=[0.0, apart / 111_319.49], elevation=0.0))


def curves_from_pair(stacks, model):
    """With the profile found on the line as the `model` that tells the number of cycles."""
    whole = wf.stack(seis.spool(stacks))[0]
    return surface.measure_dispersion(whole, PAIR_PERIODS, stations=stations(APART), velocity_model=model,
                                      velocity_min=100.0, velocity_max=2500.0)


def curve_from_one(record, distance):
    """The group velocity of one blow at one station `distance` away."""
    quiet = np.zeros(2 * len(record))  # before and after it, which tell the noise
    patch = seis.Patch.from_timeseries(np.r_[quiet, record, quiet], start="2024-01-01", step=1 / N["rate"], channel=["XX.E..HHZ"])
    time = pd.Timestamp("2024-01-01") + pd.Timedelta(seconds=len(quiet) / N["rate"])
    blow = pd.DataFrame(dict(time=[time], latitude=0.0, longitude=0.0))  # where the station W is
    return surface.measure_dispersion(patch, PAIR_PERIODS, catalog=blow, stations=stations(distance),
                                      velocity_min=100.0, velocity_max=2500.0)


STARTS = ("third", "line")  # see `start_model`


def start_model(curve, kind):
    """The two start models that seis's page on surface waves describes, 20 layers each: 1.1 times
    the phase velocity at a third of its wavelength, or the same straight line for every site. The
    first layer is a quarter of the shortest wavelength thick, the last begins at half the longest."""
    phase = curve[curve.velocity_type == "phase"].sort_values("velocity")
    waves = np.sort(phase.velocity * phase.period)
    bottom = waves[-1] / 2
    first = min(waves[0] / 4, bottom / 19)
    tops = np.r_[0.0, np.cumsum(np.linspace(first, 2 * bottom / 19 - first, 19))]
    middle = np.r_[(tops[1:] + tops[:-1]) / 2, tops[-1]]
    if kind == "third":
        order = np.argsort(phase.velocity * phase.period)
        vs = np.interp(middle, (phase.velocity * phase.period / 3).iloc[order], 1.1 * phase.velocity.iloc[order])
    else:
        vs = np.interp(middle, [0.0, 30.0], [200.0, 700.0])
    vp = earth.vp_from_vs(vs)
    return seis.LayeredModel(depth_min=tops, vp=vp, vs=vs, density=earth.density_from_vp(vp))


def inverted(curve, model, **options):
    """`invert_dispersion` with the further error added."""
    curve = curve.assign(uncertainty=np.hypot(curve.uncertainty, FURTHER_ERROR * curve.velocity))
    return surface.invert_dispersion(curve, model, **options)


def smoother(model):
    """The smoothing length of the guide's own example, as a part of the depth of the layers (its
    default is 1/40 of the longest wave)."""
    return dict(smoothing_length=model.to_frame().depth_min.max() / 6)
