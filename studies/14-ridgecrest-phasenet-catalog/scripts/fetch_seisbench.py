# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fill a SeisBench model cache with PhaseNet and EQTransformer "original".
Run: python -I fetch_seisbench.py OUTDIR (SeisBench downloads into OUTDIR)."""
import os
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.environ["SEISBENCH_CACHE_ROOT"] = str(out)
import seisbench.models as sbm  # noqa: E402  (reads SEISBENCH_CACHE_ROOT on import)

sbm.PhaseNet.from_pretrained("original", version_str="2")
sbm.EQTransformer.from_pretrained("original", version_str="3")
print("models in", out.name)
