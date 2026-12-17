# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""
Record the environment a case study ran in, as environment.json.

`run_all.sh` calls this as its last step:

    python -I tools/environment.py --out environment.json --started "$START" \
        --program "hypoDD=2.1b"

The record holds the seis version and commit, Python, the key packages,
any reference programs the study ran, the CPU, core count, RAM, GPU and
operating system, the run date and the run time. It holds nothing that
identifies the machine or its user: no user or host name, paths, network
addresses or kernel build strings. Every string of the record, the note
included, is checked for these before it is written; reference programs
must be plain NAME=VERSION and the seis commit a hash.

`--venv` records the packages of another environment from their metadata,
without importing them; with `--after-run` this records a study whose run
did not end with this script (the page then says "recorded after the run").
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path

SCHEMA = 1

# The packages every record lists (distribution names), in this order.
PACKAGES = (
    "obspy",
    "numpy",
    "scipy",
    "pandas",
    "xarray",
    "pyarrow",
    "seisbench",
    "torch",
    "obsplus",
    "matplotlib",
)


def _distributions(venv: Path | None) -> dict[str, metadata.Distribution]:
    """The installed distributions by normalised name, here or in `venv`."""
    if venv is None:
        dists = metadata.distributions()
    else:
        site = sorted(venv.glob("lib/python*/site-packages")) + sorted(venv.glob("Lib/site-packages"))
        if not site:
            raise SystemExit(f"no site-packages in {venv}")
        dists = metadata.distributions(path=[str(p) for p in site])
    out: dict[str, metadata.Distribution] = {}
    for dist in dists:
        name = dist.metadata["Name"]
        if name:
            out.setdefault(re.sub(r"[-_.]+", "-", name).lower(), dist)
    return out


def _python(venv: Path | None) -> str:
    """The Python version and implementation, here or in `venv`."""
    if venv is None:
        return f"{platform.python_version()} ({platform.python_implementation()})"
    cfg = venv / "pyvenv.cfg"
    values = {}
    if cfg.is_file():
        for line in cfg.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep:
                values[key.strip()] = value.strip()
    version = values.get("version_info") or values.get("version")
    if version is None:
        raise SystemExit(f"no Python version in {cfg}")
    return f"{version} ({values.get('implementation', 'CPython')})"


def _seis_commit(dists: dict[str, metadata.Distribution]) -> str | None:
    """The git commit seis was installed from, when its metadata records one."""
    dist = dists.get("seis")
    if dist is None:
        return None
    text = dist.read_text("direct_url.json")
    if not text:
        return None
    info = json.loads(text)
    commit = info.get("vcs_info", {}).get("commit_id")
    if commit:
        return commit
    url = info.get("url", "")
    if info.get("dir_info", {}).get("editable") and url.startswith("file://"):
        git = shutil.which("git")
        if git:
            res = subprocess.run(
                [git, "-C", url.removeprefix("file://"), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                return res.stdout.strip()
    return None


def _lines(cmd: list[str]) -> list[str]:
    """The non-empty output lines of `cmd`, or none when it is missing or fails."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return []
    try:
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()] if res.returncode == 0 else []


def _first_line(cmd: list[str]) -> str | None:
    """The first output line of `cmd`, or None."""
    lines = _lines(cmd)
    return lines[0] if lines else None


def _cpu() -> str | None:
    system = platform.system()
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key.strip() in ("model name", "Model") and value.strip():
                    return value.strip()
        except OSError:
            pass
    elif system == "Darwin":
        brand = _first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    return platform.processor() or None


def _ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        memsize = _first_line(["sysctl", "-n", "hw.memsize"]) if platform.system() == "Darwin" else None
        return round(int(memsize) / 2**30, 1) if memsize and memsize.isdigit() else None
    return round(pages * size / 2**30, 1)


def _gpus() -> list[str]:
    """The names of the NVIDIA GPUs, when nvidia-smi is present."""
    return _lines(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])


def _os_name() -> str:
    """The operating system's name and version, without the kernel build."""
    system = platform.system()
    if system == "Linux":
        try:
            info = platform.freedesktop_os_release()
            return info.get("PRETTY_NAME") or f"{info.get('NAME', 'Linux')} {info.get('VERSION_ID', '')}".strip()
        except OSError:
            return "Linux"
    if system == "Darwin":
        return f"macOS {platform.mac_ver()[0]}".strip()
    if system == "Windows":
        release, version, _, _ = platform.win32_ver()
        return f"Windows {release} ({version})" if version else f"Windows {release}"
    return system


def machine() -> dict[str, object]:
    """The hardware and operating system, nothing that identifies the machine."""
    return {
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpus": _gpus(),
        "os": _os_name(),
        "architecture": platform.machine() or None,
    }


def record(
    *,
    venv: Path | None = None,
    started: float | None = None,
    run_date: str | None = None,
    after_run: bool = False,
    seis_commit: str | None = None,
    programs: dict[str, str] | None = None,
    note: str | None = None,
) -> dict[str, object]:
    """Build the environment record (see the module docstring)."""
    dists = _distributions(venv)
    seis = dists.get("seis")
    now = dt.datetime.now(dt.UTC)
    run_time = None if started is None else round(now.timestamp() - started)
    out: dict[str, object] = {
        "schema": SCHEMA,
        "recorded": "after the run" if after_run else "at the end of the run",
        "run_date": run_date or now.date().isoformat(),
        "run_time_s": run_time,
        "seis": {
            "version": seis.version if seis else None,
            "commit": seis_commit or _seis_commit(dists),
        },
        "python": _python(venv),
        "packages": {name: (dists[name].version if name in dists else None) for name in PACKAGES},
        "programs": dict(programs or {}),
        "machine": machine(),
    }
    if note:
        out["note"] = note
    return out


def _addresses(host: str) -> set[str]:
    """This machine's IP addresses (a UDP connect sends nothing)."""
    out = set()
    try:
        out.update(socket.gethostbyname_ex(host)[2])
    except OSError:
        pass
    for family, probe in ((socket.AF_INET, "192.0.2.1"), (socket.AF_INET6, "2001:db8::1")):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect((probe, 9))
                out.add(sock.getsockname()[0])
        except OSError:
            pass
    return {a for a in out if not a.startswith("127.") and a not in ("::1", "0.0.0.0", "::")}


# What the record's free text may never hold, wherever it comes from.
_ALWAYS = (
    # an absolute path: a slash that starts a word (not km/s, not a URL's //)
    ("path", re.compile(r"(?<![\w.~:/-])/[\w.-]")),
    ("path", re.compile(r"(?<![\w.-])/(?:home|Users|root|tmp|private|scratch|mnt|media)\b")),
    ("path", re.compile(r"(?<![A-Za-z])[A-Za-z]:\\|\\\\")),
    ("file URL", re.compile(r"\bfile:/", re.I)),
    ("home path", re.compile(r"(?<![\w.-])~[\w.-]*/")),
    ("e-mail or user@host", re.compile(r"[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*")),
    ("e-mail", re.compile(r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")),
    # an IPv4 address, also at the end of a sentence ("at 10.1.2.3.")
    ("network address", re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)")),
    (
        "network address",
        re.compile(
            r"(?<!\w)(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}"
            r"|(?:[0-9A-Fa-f]{1,4}:)*[0-9A-Fa-f]{0,4}::(?:[0-9A-Fa-f]{1,4}:)*[0-9A-Fa-f]{0,4})(?![\w:])"
        ),
    ),
    ("MAC address", re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])")),
    # a kernel release or build of any machine (6.8.0-52-generic,
    # 5.15.153.1-microsoft-standard-WSL2, #53-Ubuntu SMP PREEMPT_DYNAMIC, xnu-11215)
    ("kernel release", re.compile(r"\b\d+\.\d+\.\d+(?:\.\d+)?-(?:\d+-)?[A-Za-z][\w.+-]*")),
    ("kernel build", re.compile(r"#\d+\S*\s+SMP|\bSMP\s+PREEMPT|\bPREEMPT_\w+|\bDarwin Kernel\b|\bxnu-\d", re.I)),
)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,39}")  # program names and versions
COMMIT = re.compile(r"[0-9a-f]{7,40}")


def _identifiers() -> list[tuple[str, re.Pattern[str]]]:
    """Patterns for what would identify this machine or its user."""
    found: list[tuple[str, re.Pattern[str]]] = list(_ALWAYS)

    def word(label: str, value: str | None) -> None:
        # Whole words at any length: a one-letter user name is refused only
        # where it stands alone ("run by q"), not inside other words
        if value:
            found.append((label, re.compile(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", re.I)))

    try:
        word("user name", getpass.getuser())
    except (OSError, KeyError):
        pass
    host = socket.gethostname()
    word("host name", host)
    word("host name", host.split(".")[0])
    word("home directory", str(Path.home()))
    word("kernel build", platform.version())
    word("kernel release", platform.release())
    for addr in _addresses(host):
        word("network address", addr)
    mac = uuid.getnode()
    word("MAC address", ":".join(f"{(mac >> s) & 0xFF:02x}" for s in range(40, -1, -8)))
    return found


def _strings(value: object):
    """Every string in a record: keys and values, as they will be read."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def check_anonymous(record: object) -> None:
    """Raise ValueError naming what in `record` could identify the machine or its user.

    Every key and string of the record is checked on its own (a string is
    checked as it is, not as JSON would escape it). The reference programs
    must have plain names and versions, and the seis commit must be a hash.
    """
    patterns = _identifiers()
    hits = {label for text in _strings(record) for label, pattern in patterns if pattern.search(text)}
    if isinstance(record, dict):
        for name, version in dict(record.get("programs") or {}).items():
            if not (NAME.fullmatch(name) and isinstance(version, str) and NAME.fullmatch(version)):
                hits.add(f"a program that is not NAME=VERSION ({NAME.pattern})")
        commit = (record.get("seis") or {}).get("commit") if isinstance(record.get("seis"), dict) else None
        if commit is not None and not COMMIT.fullmatch(str(commit)):
            hits.add("a seis commit that is not a hash")
    if hits:
        raise ValueError("the environment record would contain: " + ", ".join(sorted(hits)))


def _program(text: str) -> tuple[str, str]:
    name, sep, version = text.partition("=")
    if not sep or not name.strip() or not version.strip():
        raise argparse.ArgumentTypeError(f"expected NAME=VERSION, got {text!r}")
    return name.strip(), version.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("environment.json"), help="file to write")
    parser.add_argument("--started", type=float, help="run start, in seconds since the epoch (date +%%s)")
    parser.add_argument("--run-date", help="the run's date (YYYY-MM-DD); default today (UTC)")
    parser.add_argument("--seis-commit", help="the seis commit, when the install does not record it")
    parser.add_argument(
        "--program", action="append", type=_program, default=[], metavar="NAME=VERSION", help="a reference program the study ran"
    )
    parser.add_argument("--venv", type=Path, help="record the packages of this environment instead of the running one")
    parser.add_argument("--after-run", action="store_true", help="the record is made after the run")
    parser.add_argument("--note", help="a line shown with the record")
    args = parser.parse_args(argv)
    if args.run_date is not None:
        dt.date.fromisoformat(args.run_date)
    rec = record(
        venv=args.venv,
        started=args.started,
        run_date=args.run_date,
        after_run=args.after_run,
        seis_commit=args.seis_commit,
        programs=dict(args.program),
        note=args.note,
    )
    text = json.dumps(rec, indent=2, ensure_ascii=False) + "\n"
    try:
        check_anonymous(rec)
    except ValueError as err:
        print(f"environment.py: {err}; nothing written", file=sys.stderr)
        return 1
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
