# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""EQcorrscan's subspace detector with waveforms that it is given; 40_oracles.py runs this in the
environment of EQcorrscan (SEIS_EQCORRSCAN_PYTHON).

    python -I scripts/run_eqcorrscan.py given.npz out.npz

`given.npz` holds pieces of the record of one station, record<i> (E, N, Z by sample), and its detectors,
basis<j> (dimension, component, sample) with threshold<j>.
"""

import logging
import sys

import numpy as np
from eqcorrscan.core import subspace
from obspy import Stream, Trace, UTCDateTime

logging.disable(logging.CRITICAL)
given = np.load(sys.argv[1])
rate, apart = float(given["rate"]), float(given["apart"])


def stream(data):
    header = {"network": "XX", "station": "S", "sampling_rate": rate, "starttime": UTCDateTime(0)}
    return Stream(Trace(np.ascontiguousarray(x), {**header, "channel": "HH" + c}) for x, c in zip(data, "ENZ"))


rows = []
for i in sorted(int(n[6:]) for n in given if n.startswith("record")):
    one = stream([subspace.multi(stream(given[f"record{i}"]))])
    for j in sorted(int(n[5:]) for n in given if n.startswith("basis")):
        basis = given[f"basis{j}"]
        detector = subspace.Detector(
            name="d", sampling_rate=rate, multiplex=True, stachans=[("S", "HH" + c) for c in "ENZ"],
            data=[basis.transpose(2, 1, 0).reshape(-1, len(basis))], dimension=len(basis))
        for d in detector.detect(one, float(given[f"threshold{j}"]), apart, process=False, cores=1):
            rows.append((i, j, round(d.detect_time.timestamp * rate), d.detect_val))
np.savez(sys.argv[2], rows=np.array(rows, float).reshape(-1, 4))
