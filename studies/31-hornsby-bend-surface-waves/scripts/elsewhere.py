# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""swprocess, run by the Python that SEIS_DISPERSION_PYTHON names (REPRODUCE.md).

Its defaults are the authors' method: frequency-domain beamforming with cylindrical waves and
amplitudes weighed by the square root of the distance. 40_oracles.py sends the settings and the
files as JSON; for each file comes back every peak of the image at each frequency, [velocity,
height], as in the paper, which took all of them.
"""

import json
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")
from swprocess.masw import Masw  # noqa: E402


def peaks(file, farthest, band, speeds):
    settings = Masw.create_settings_dict()
    settings["processing"].update(fmin=band[0], fmax=band[1], vmin=speeds[0], vmax=speeds[1], nvel=speeds[2])
    settings["pre-processing"]["pad"] = dict(apply=True, df=0.5)
    settings["pre-processing"]["offsets"] = dict(min=0.0, max=farthest)
    image = Masw.run([file], settings)
    velocities, power = np.asarray(image.velocities), np.asarray(image.power)
    found = []
    for column in power.T:
        column = column / column.max()
        inside = column[1:-1]
        k = np.flatnonzero((inside >= column[:-2]) & (inside > column[2:])) + 1
        found.append([[float(velocities[i]), float(column[i])] for i in k])
    return dict(frequencies=np.asarray(image.frequencies).tolist(), peaks=found)


if __name__ == "__main__":
    asked = json.load(sys.stdin)
    print(json.dumps([peaks(file, farthest, asked["band"], asked["speeds"]) for file, farthest in asked["files"]]))
