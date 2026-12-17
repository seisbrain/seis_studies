# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Download obsplus datasets into OUTDIR with obsplus itself.
Run: python -I fetch_obsplus.py OUTDIR NAME [NAME ...] (crandall_test, bingham_test, ta_test)."""
import os
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.environ["OPSDATA_PATH"] = str(out)
import obsplus  # noqa: E402

for name in sys.argv[2:]:
    ds = obsplus.load_dataset(name)
    print(name, len(ds.event_client.get_events()), "events")
