# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Times, magnitudes and parents of a swarm by the program etas, run by the Python that has it:

    python etas_catalog.py settings.json out.csv

The places that etas gives are left out, as it knows no faults: 01_swarm.py makes them.
"""

import datetime as dt
import json
import sys

import numpy as np
from etas.inversion import branching_ratio, parameter_dict2array, polygon_surface
from etas.simulation import generate_catalog
from shapely.geometry import Polygon

given = json.load(open(sys.argv[1]))
# So wide a region that hardly an aftershock leaves it.
region = Polygon([(44, 5), (44, 11), (48, 11), (48, 5)])
beta = given["b_value"] * np.log(10)
parameters = {**given["etas"], "log10_iota": None, "log10_k0": 0.0,
              "log10_mu": np.log10(given["background"] / polygon_surface(region))}
start = dt.datetime.fromisoformat(given["start"])
unit = branching_ratio(parameter_dict2array(parameters), beta)
parameters["log10_k0"] = np.log10(given["branching"] / unit)
np.random.seed(given["seed"])
catalog = generate_catalog(
    region, start, start + dt.timedelta(days=given["days"]), parameters,
    mc=given["smallest"], beta_main=beta, m_max=given["largest"])
catalog = catalog.rename_axis("etas_id").reset_index().sort_values("time")
catalog[["etas_id", "time", "magnitude", "parent", "is_background"]].to_csv(sys.argv[2], index=False)
