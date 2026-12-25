# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Which seis makes the results: results/seis.json, with its commit and the SHA-256 of its compiled
module.

    python -I scripts/seis_used.py COMMIT           # at the start: stops if the installed seis is of another commit
    python -I scripts/seis_used.py COMMIT --check   # at the end: stops if it changed during the run
"""

import hashlib
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import seis
import seis._seis

FILE = Path(__file__).resolve().parents[1] / "results" / "seis.json"


def commit():
    """The commit that seis was installed from: what pip noted, or that of an editable install's sources."""
    noted = json.loads(metadata.distribution("seis").read_text("direct_url.json") or "{}")
    if "vcs_info" in noted:
        return noted["vcs_info"]["commit_id"]
    if not noted.get("dir_info", {}).get("editable"):
        raise SystemExit("seis is not installed from git: its commit is not known")
    git = ["git", "-C", noted["url"].removeprefix("file://")]
    if subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        raise SystemExit("the sources of the installed seis have changes that are not committed")
    return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


wanted = sys.argv[1]
used = dict(commit=commit(), version=seis.__version__, compiled_module_sha256=hashlib.sha256(Path(seis._seis.__file__).read_bytes()).hexdigest())
if used["commit"] != wanted:
    raise SystemExit(f"seis is installed from {used['commit']}, not from {wanted}")
if "--check" in sys.argv:
    if json.loads(FILE.read_text()) != used:
        raise SystemExit("seis changed during the run")
else:
    FILE.write_text(json.dumps(used, indent=1) + "\n")
    print(FILE.name, used)
