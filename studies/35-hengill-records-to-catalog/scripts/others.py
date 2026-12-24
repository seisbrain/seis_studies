# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Numbers of others that this study uses or compares with. data/SOURCE.md says where each comes from."""

import io

import pandas as pd


def _table(text):
    return pd.read_csv(io.StringIO(text))


#: The published 1D model (Grigoli and others 2022, Table 2): tops in m below sea level, m/s
PUBLISHED_MODEL = _table("""\
depth,vp,vs
-1000,2690,1630
0,3270,1690
550,3720,1890
1100,4260,2150
1600,4850,2770
2200,5770,3350
4200,6790,3800
5330,7000,3900
6470,7000,3980
7600,7010,4060
9470,7400,4060
13200,7400,4070
""").astype(float)

#: Two older models of the area, as printed in the appendix of doi:10.5194/egusphere-2023-2465: velocities at the
#: depths, linear between them. The authors of the published model started from the first (Tryggvason and others 2002);
#: the national network, and the operator, locate with the second (SIL).
START_MODELS = {"Tryggvason": _table("""\
depth,vp,vs
0,3600,2050
1000,4700,2650
2000,5600,3150
3000,6100,3450
4000,6400,3600
5000,6500,3650
6000,6600,3750
9000,6700,3800
14000,6800,3850
""").astype(float), "SIL": _table("""\
depth,vp,vs
0,3530,1980
1000,4470,2510
2000,5160,2900
3000,5600,3150
4000,5960,3350
5000,6220,3490
6000,6500,3650
7000,6600,3710
8000,6660,3740
9000,6730,3780
15000,7000,3930
""").astype(float)}

#: What the paper says of its automatic catalog: the average distance (km) of its events from the operator's, for
#: the low, the medium and the high quality class, and how many of the common ones are within 1 km (%)
PAPER = {"mean_distance_km": {"LQ": 2.6, "MQ": 1.2, "HQ": 0.7}, "within_1_km_percent": 80}
