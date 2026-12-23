# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Calls of other packages, run by the Python that SEIS_DISPERSION_PYTHON names (REPRODUCE.md).

`swprocess`: the image of a line by phase shifts and its largest value at each frequency.
`noisepy`: the group velocity between two stations from a wavelet transform of their correlation.
40_oracles.py sends [name, arguments] as JSON and reads the arrays back.
"""

import ast
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")


def swprocess(x, step, places, velocities, band):
    from swprocess.array1d import Array1D
    from swprocess.sensor1c import Sensor1C
    from swprocess.source import Source
    from swprocess.wavefieldtransforms import WavefieldTransformRegistry

    line = [Sensor1C(t, step, x=p, y=0, z=0) for t, p in zip(x, places)]
    kind = WavefieldTransformRegistry.create_class("phaseshift")
    f, power = kind.transform(Array1D(line, Source(-10, 0, 0)), velocities, {"fmin": band[0], "fmax": band[1]})
    image = kind(f, velocities, power)
    image.normalize()
    return f, image.find_peak_power()


def noisepy(x, step, distance, periods, velocities):
    """`x`: the correlation from lag 0 on."""
    import pycwt
    import scipy.interpolate

    # the one function, as its module imports others that the release lacks, and what
    # noisepy/imaging/dispersion_analysis.py, a script, does before it
    folder = importlib.util.find_spec("noisepy").submodule_search_locations[0]
    source = Path(folder, "functions_2019/noise_module.py").read_text()
    found = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == "extract_dispersion"]
    space = {"np": np}
    exec(compile(ast.Module(found, []), "noise_module.py", "exec"), space)
    k = np.arange(int(distance / velocities[-1] / step), int(distance / velocities[0] / step))
    cwt, _, f, *_ = pycwt.cwt(x[k], step, 1 / 12, -1, -1, "morlet")
    on = (f >= 1 / periods[-1]) & (f <= 1 / periods[0])
    image = scipy.interpolate.interp2d(distance / (k * step), 1 / f[on], np.abs(cwt[on]) ** 2)(velocities, periods)
    return space["extract_dispersion"](image / image.max(axis=1, keepdims=True), periods, velocities)


if __name__ == "__main__":
    name, given = json.load(sys.stdin)
    given = {k: np.array(v) if isinstance(v, list) else v for k, v in given.items()}
    print(json.dumps([np.asarray(a, float).tolist() for a in globals()[name](**given)]))
