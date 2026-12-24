# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The pickers and associators as the study runs them: defaults, but for what case.py says."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
import seis.associate.real as real  # noqa: E402
from seis import pick, taup  # noqa: E402

PICKERS = {
    "PhaseNet": lambda st: pick.model_pick(st),
    "EQTransformer": lambda st: pick.model_pick(st, "eqtransformer"),
    "FilterPicker": lambda st: pick.filterpicker(st, phases=case.PHASES),
    "STA/LTA": lambda st: pick.trigger(st, phases=case.PHASES),
}


def travel_times():
    """REAL takes no layered model but a table of its times."""
    return taup.travel_time_table(case.velocity_model(), max_distance=150_000.0, max_depth=30_000.0)


ASSOCIATORS = {
    "Octo": lambda picks: octo.associate(picks, case.station_table(), case.velocity_model()),
    "REAL": lambda picks: real.associate(picks, case.station_table(), travel_times(), vp0=case.VP, vs0=case.VS, search_radius=case.SEARCH_RADIUS),
}
