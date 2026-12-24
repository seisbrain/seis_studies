# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Numbers of others that this study compares with. data/SOURCE.md says where each comes from."""

import io

import numpy as np
import pandas as pd


def _table(text):
    return pd.read_csv(io.StringIO(text))


def _up_south_east(xx, xy, xz, yy, yz, zz):
    """From x north, y east, z down (10^13 N m) to seis's r up, t south, p east (N m)."""
    return np.array([zz, xx, yy, xz, -yz, -xy]) * 1e13


def _from_axes(axes):
    """The tensor of three principal values (N m), each with the azimuth and plunge of its axis (degrees)."""
    m = np.zeros((3, 3))
    for value, azimuth, plunge in axes:
        a, p = np.radians([azimuth, plunge])
        axis = np.array([-np.sin(p), -np.cos(p) * np.cos(a), np.cos(p) * np.sin(a)])
        m += value * np.outer(axis, axis)
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])


# Equation 6 of the paper, and for the earthquake, of which it prints no elements, the axes of its Figure 2
TENSORS = {
    "collapse": _up_south_east(-55.24, -10.51, 20.51, -54.16, 26.55, -182.50),
    "earthquake": _from_axes([(5.14e14, 291, 4), (0.43e14, 129, 86), (-4.76e14, 21, 1)]),
}
# The horizontal crack of its equation 6, which closes: Mxx = Myy = -60.25, Mzz = -171.40
CRACK = _up_south_east(-60.25, 0, 0, -60.25, 0, -171.40)

# The text and Figure 2: the share of the records explained (%), the depth (m), the moment (N m) and Mw
PAPER = _table("""\
event_id,fit,depth,m0,mw
collapse,54.1,1000,1.91e15,4.12
earthquake,65.7,9000,0.53e15,3.75
""").set_index("event_id")

# The dots of the inset of its Figure 8, for the collapse: depth (m) and the share explained (%), read
# off the page to about 0.2, at 600 and 800 m to 0.3
FIT_BY_DEPTH = _table("""\
depth,fit
600,53.2
800,52.7
1000,54.1
2000,49.5
3000,50.7
4000,46.4
5000,44.0
10000,35.6
15000,28.1
""")

# Figures 3 and 4: the largest displacement of each station in the band (10^-7 m)
PEAKS = _table("""\
event_id,station,peak
collapse,US.DUG,6.33
collapse,TA.N18A,6.29
collapse,TA.O11A,3.68
collapse,TA.O16A,8.13
collapse,TA.O18A,10.6
collapse,TA.P13A,4.40
collapse,TA.P16A,18.8
collapse,TA.P17A,14.0
collapse,TA.P18A,10.4
collapse,TA.Q14A,6.18
collapse,TA.Q16A,11.1
collapse,TA.Q18A,8.01
collapse,TA.Q19A,5.32
collapse,TA.R17A,6.64
collapse,TA.S17A,6.28
collapse,TA.T11A,4.11
earthquake,US.BW06,10.6
earthquake,TA.J14A,15.0
earthquake,TA.J15A,9.55
earthquake,TA.K14A,15.4
earthquake,TA.M12A,9.08
earthquake,TA.M13A,13.2
earthquake,TA.M14A,19.7
earthquake,TA.N13A,11.8
earthquake,TA.O12A,10.4
earthquake,TA.O18A,7.86
earthquake,TA.P15A,7.74
earthquake,TA.P16A,10.6
earthquake,TA.P17A,9.10
earthquake,TA.R18A,6.70
earthquake,TA.S17A,5.81
earthquake,UU.SRU,6.15
""")
