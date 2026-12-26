# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What a user does with the records, as seis's guides have it. No truth in here.

    Records(ground, draw)          the records, as patches of seis
    images(records, start, end)    velocity against frequency of a stretch of the cable, for each blow
    curve(records, start, end)     the dispersion curve picked on their mean
    profile(curve)                 S velocity by depth from it
    soft_depth(profile)            how deep the soft ground goes in it

What a guide leaves open is chosen once, here, and never changed after a look at the truth.
"""

import warnings
from pathlib import Path

import numpy as np

import case
import seis
from seis import surface
from seis.core import earth

DATA = Path(__file__).resolve().parents[1] / "data"
AWAY = 75.0  # m, from a blow to the stretch, as at the ends of the cable
FURTHER_ERROR = 0.01  # added to the uncertainty of each velocity, as the guide does
ZERO = np.datetime64("2024-01-01T00:00:00", "ns")  # of each source


def caught(function):
    """`function()` and the names of the warnings it gave, each once."""
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        result = function()
    return result, sorted({w.category.__name__ for w in given})


class Records:
    def __init__(self, ground, draw):
        with np.load(DATA / "observed" / f"{ground}-{draw}.npz") as f:
            self.x, self.sources = f["x"], list(f["sources"])
            self.start = ZERO + np.timedelta64(round(float(f["begin"]) * 1e9), "ns")
            self.step = 1 / float(f["rate"])
            self._cable, self._stations = f["cable"], f["stations"]

    def cable(self, source):
        """Strain rate, (distance, time)."""
        return seis.Patch.from_timeseries(self._cable[self.sources.index(source)].astype(float), start=self.start,
                                          step=self.step, distance=self.x)

    def stations(self, source, component="X"):
        """Velocity, (seed_id, time), for the stations of case.py in their order."""
        rows = self._stations[self.sources.index(source)][:, "XZ".index(component)]
        return seis.Patch.from_timeseries(rows.astype(float), start=self.start, step=self.step,
                                          channel=[f"XX.{s}..HH{component}" for s in case.STATIONS.station])


def images(records, start, end, way="near"):
    """`way`: the blows of the "near" end of the cable, those of the "far" end, or the one "inside"
    the basin. None where the stretch is not all on one side of the blow, and AWAY from it."""
    middle = (start + end) / 2
    left = (middle < case.CABLE["length"] / 2) == (way == "near")
    blows = {b: x for b, x in case.BLOWS.items() if (x < middle) == left}
    if way == "inside":
        blows = case.INSIDE
        x = next(iter(blows.values()))
        left = x < middle
        if start - x < AWAY and x - end < AWAY:
            return None
    return seis.spool([
        records.cable(blow).select(distance=(start, end)).dispersion_phase_shift(
            case.SPEEDS, approx_resolution=0.1, approx_freq=case.FREQUENCIES,
            direction="increasing" if left else "decreasing")
        for blow in blows])


def curve(records, start, end, way="near"):
    """The strongest curve in the mean of these images, as the guide has it."""
    found = images(records, start, end, way)
    return None if found is None else surface.pick_dispersion(found)


def start_model(phase):
    """The start that seis's page on surface waves describes: 1.1 times the phase velocity at a third
    of its wavelength. 20 layers; the first is a quarter of the shortest wavelength thick, the last
    begins at half the longest."""
    waves = np.sort(phase.velocity * phase.period)
    bottom = waves[-1] / 2
    first = min(waves[0] / 4, bottom / 19)
    tops = np.r_[0.0, np.cumsum(np.linspace(first, 2 * bottom / 19 - first, 19))]
    middle = np.r_[(tops[1:] + tops[:-1]) / 2, tops[-1]]
    order = np.argsort(phase.velocity * phase.period)
    vs = np.interp(middle, (phase.velocity * phase.period / 3).iloc[order], 1.1 * phase.velocity.iloc[order])
    vp = earth.vp_from_vs(vs)
    return seis.LayeredModel(depth_min=tops, vp=vp, vs=vs, density=earth.density_from_vp(vp))


def profile(phase):
    phase = phase.assign(uncertainty=np.hypot(phase.uncertainty, FURTHER_ERROR * phase.velocity))
    return surface.invert_dispersion(phase, start_model(phase)).layers


def soft_depth(model, times=2.0):
    """The top of the first layer with `times` the S velocity of the first one; NaN if there is none."""
    fast = model.vs.to_numpy() >= times * model.vs.iloc[0]
    return float(model.depth_min.to_numpy()[fast.argmax()]) if fast.any() else np.nan
