# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The mean image of the geophones' shots, from which the points of case.GUIDE were read, and what
the records hold.

results/guide_points.csv: the ridges of the image (its largest values along velocity) at the three
frequencies, and which of them were taken. results/records.csv: each file, and how much is clipped.
results/gauge.csv: how much of the strain of a wave the cables record.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import records  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def ridges(column):
    """The largest values of the image at one frequency: (velocity, height), those over 0.3."""
    inside = column[1:-1]
    top = np.flatnonzero((inside >= column[:-2]) & (inside > column[2:]) & (inside > 0.3)) + 1
    return [(case.SPEEDS[i], column[i]) for i in top]


def main():
    images, held = [], []
    for source, offset in case.shots():
        for array in case.ARRAYS:
            x, data, step = records.read(records.path(array, source, offset))
            on = x <= case.LINE + 0.1
            about = dict(array=array, source=source, offset=offset, channels=int(on.sum()), seconds=data.shape[1] * step)
            held.append(about)
            if array != "geophones":  # the cables' records were not checked for clipping
                continue
            clipped = np.abs(data[on]) > case.CLIPPED
            hit = clipped.any(axis=1)
            about |= dict(clipped_channels=int(hit.sum()), clipped_to=x[on][hit].max() if hit.any() else np.nan,
                          clipped_percent=100 * clipped.mean(), worst_channel_percent=100 * clipped.mean(axis=1).max())
        image = records.shot("geophones", source, offset).dispersion_phase_shift(case.SPEEDS, normalize=None, **case.IMAGE)
        images.append(image.data / image.data.max(axis=0))  # each frequency to 1, as the picker does
    pd.DataFrame(held).round(2).astype({"clipped_channels": "Int64"}).to_csv(RESULTS / "records.csv", index=False)
    waves = np.array([20.0, 10.0, 5.0, 3.4, 3.0, 2.5, case.GAUGE])  # m; a cable gives the mean strain over its gauge length
    pd.DataFrame(dict(wave=waves, part_recorded=np.abs(np.sinc(case.GAUGE / waves)))).round(2).to_csv(RESULTS / "gauge.csv", index=False)

    mean, hertz = np.mean(images, axis=0), image.get_array("frequency")
    rows = []
    for mode, (f, v) in case.GUIDE.items():
        for velocity, height in ridges(mean[:, np.argmin(np.abs(hertz - f))]):
            rows.append(dict(frequency=f, ridge=velocity, height=height, mode=mode if abs(velocity / v - 1) < 0.01 else pd.NA))
    points = pd.DataFrame(rows).round(2)
    points.to_csv(RESULTS / "guide_points.csv", index=False)
    print(points.to_string(index=False))


if __name__ == "__main__":
    main()
