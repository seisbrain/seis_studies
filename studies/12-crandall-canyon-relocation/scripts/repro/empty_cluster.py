# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare HypoDD cluster and event status after removing an above-surface solution."""

import numpy as np
from seis.core.velocity import layered_model
import seis.locate.hypodd as hdd

model = layered_model([0.], [6000.], [3500.])
events = dict(id=np.array([1, 2]), time=np.array([1000000000., 1000000100.]),
              latitude=np.array([39., 39.]), longitude=np.array([-111., -111.]),
              depth=np.array([500., 500.]))
stations = dict(latitude=np.array([39.01, 39.1, 38.9, 39., 39.]),
                longitude=np.array([-111., -111., -111., -111.1, -110.9]),
                elevation=np.zeros(5))
obs = dict(event_1=np.zeros(5, dtype=int), event_2=np.ones(5, dtype=int),
           station=np.arange(5), phase=np.zeros(5, dtype=int), weight=np.ones(5),
           travel_time_1=np.array([.6, 2., 2., 1.5, 1.5]),
           travel_time_2=np.array([.2, 2., 2., 1.5, 1.5]))
result = hdd.relocate_arrays(events, stations, model, catalog_dt=obs, solver="svd",
                             min_obs_ct=4, iterations=[(1,1,.5,-9,-9000,1,.5,-9,-9000,70)])
print("Cluster", [hdd.CLUSTER_STATUS[s] for s in result["clusters"]["status"]])
print("Events", [hdd.STATUS[s] for s in result["events"]["status"]])
print("Successful iterations", result["iterations"]["successful"])
print("Depths", result["events"]["depth"])
