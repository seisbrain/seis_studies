# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Check that a study's run reproduced its committed results (CHECK_COMMITTED=1 in run_all.sh).

Run from the study folder, after the study's scripts:

    python -I ../../tools/check_committed.py [--timed FILE:PATH ...]

It fails when:

- the study is not in a git checkout, or nothing under results/ is committed at HEAD;
- a file under results/ or fig/ is not tracked (a file the committed run did not write);
- a file under results/, or a CSV under fig/, differs from HEAD, staged or not (the figures'
  PNGs are not compared: their bytes depend on the machine).

A seis step that records wall-clock times makes them differ on every run. List each such value
with --timed FILE:PATH: FILE is a JSON file under results/, PATH the keys from its top level,
joined by dots, where * stands for every key of an object or every item of a list (for example
summary.json:*.seconds). For a CSV file under results/, PATH is a column name instead, where *
stands for any characters (for example timing.csv:total_*); such a column must hold finite
numbers in both files, and at least one column must be left to compare. In a JSON file a PATH must
match the same places in both files, with values of the same type (finite, if numbers), and no
object or list: name the values inside. A timed string, like a timed number, may then change to
any other string. That file
is then compared with HEAD without the values at those paths, and only there, with JSON's types
(5 is not 5.0); a PATH that matches nothing in the committed file is an error.

A seis step that gives each record a new random identifier (a uuid4), or stamps it with the
wall-clock time, makes those values differ on every run too. List each such column of a CSV file
under results/ with --random FILE:COLUMN (* for any characters, as for --timed). Only the uuid or the
time in each value may change (2026-12-17 18:13:00.146307, with a space or a T), and each value must
hold one; the text around it is compared. They must also keep their links: across every file listed
for a column of that name, each value of HEAD becomes one value in this run, no two values of HEAD
become the same one, and an empty cell stays empty.
"""

import argparse
import copy
import csv
import fnmatch
import io
import json
import math
import re
import subprocess
import sys
from pathlib import Path


# What a --random value may change: a uuid, with or without its dashes, or a time of day on a date.
CHANGING = re.compile(r"(?P<uuid>\b[0-9a-f]{8}(?:-?[0-9a-f]{4}){3}-?[0-9a-f]{12}\b)"
                      r"|(?P<time>\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def _timed(text: str) -> tuple[str, list[str]]:
    name, sep, path = text.partition(":")
    if not sep or not name or not path or any(not k for k in path.split(".")) or not name.endswith((".json", ".csv")):
        raise argparse.ArgumentTypeError("expected FILE:PATH (a JSON file under results/ and keys joined by dots, "
                                         f"or a CSV file and a column), got {text!r}")
    return name, path.split(".")


def _random(text: str) -> tuple[str, list[str]]:
    name, path = _timed(text)
    if not name.endswith(".csv"):
        raise argparse.ArgumentTypeError(f"--random takes a CSV file and a column, got {text!r}")
    return name, path


def drop(value, path: list[str]) -> int:
    """Remove the values at `path` from `value` in place; return how many were removed."""
    key, rest = path[0], path[1:]
    if isinstance(value, dict):
        keys = list(value) if key == "*" else [key] if key in value else []
    elif isinstance(value, list):
        keys = range(len(value)) if key == "*" else [int(key)] if key.isdigit() and int(key) < len(value) else []
    else:
        return 0
    if not rest:
        if isinstance(value, dict):
            for k in keys:
                del value[k]
        else:
            for k in sorted(keys, reverse=True):
                value[k] = None  # keep the other items' positions
        return len(keys)
    return sum(drop(value[k], rest) for k in keys)


def drop_columns(rows: list[list[str]], path: list[str]) -> int:
    """Remove the columns of a CSV table (header row first) whose names match `path`, a column name
    where * stands for any characters, in place; return how many were removed."""
    pattern = ".".join(path)
    keep = [i for i, name in enumerate(rows[0] if rows else []) if not fnmatch.fnmatchcase(name, pattern)]
    removed = len(rows[0]) - len(keep) if rows else 0
    rows[:] = [[row[i] for i in keep] for row in rows]
    return removed


def leaves(value, path: list[str], at: tuple = ()) -> dict:
    """The values at `path` in `value`, by their places (tuples of keys and indices)."""
    if not path:
        return {at: value}
    key, rest = path[0], path[1:]
    if isinstance(value, dict):
        keys = list(value) if key == "*" else [key] if key in value else []
    elif isinstance(value, list):
        keys = range(len(value)) if key == "*" else [int(key)] if key.isdigit() and int(key) < len(value) else []
    else:
        return {}
    return {place: v for k in keys for place, v in leaves(value[k], rest, (*at, k)).items()}


def kind(value) -> str:
    """A JSON value's type, numbers as one ("number"), or "bad" for a number that is not finite."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number" if math.isfinite(value) else "bad"
    return type(value).__name__


def number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def fixed(text: str) -> str | None:
    """A --random value without its uuid or time, or None if it holds neither (empty: empty)."""
    rest, found = CHANGING.subn(lambda m: f"<{m.lastgroup}>", text)
    return rest if found or not text else None


def same(a, b) -> bool:
    """Equal JSON values of the same types (5 is not 5.0, 1 is not true); NaN equals NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return (a != a and b != b) or a == b


def problems(timed: list[tuple[str, list[str]]], random: list[tuple[str, list[str]]] = ()) -> list[str]:
    """What keeps this run from being the committed one (empty if nothing)."""
    if git("rev-parse", "--git-dir").returncode:
        return ["CHECK_COMMITTED=1 needs a git checkout"]
    tracked = git("ls-tree", "-r", "--name-only", "HEAD", "--", "results/")
    if tracked.returncode or not tracked.stdout.strip():
        return ["nothing under results/ is committed at HEAD: there is nothing to compare with"]
    out = []
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "results/", "fig/").stdout.split()
    out += [f"{name} is not committed" for name in untracked]
    names = sorted({name for name, _ in [*timed, *random]})
    links: dict[str, tuple[dict, dict]] = {}  # per --random column name: HEAD's value to this run's, and back
    exclude = [f":(exclude)results/{name}" for name in names]
    diff = git("diff", "--name-status", "HEAD", "--", "results/", "fig/*.csv", *exclude)
    if diff.returncode:
        out.append(f"git diff failed: {diff.stderr.strip()}")
    out += [f"{line.split(None, 1)[1]} differs from HEAD ({line.split(None, 1)[0]})" for line in diff.stdout.splitlines()]
    for name in names:
        paths = [p for n, p in timed if n == name]
        shuffled = [p for n, p in random if n == name]
        committed = git("show", f"HEAD:./results/{name}")
        here = Path("results", name)
        if committed.returncode or not here.exists():
            out.append(f"results/{name} is not in both HEAD and this run")
            continue
        if name.endswith(".csv"):
            # The whole header and every row's width are compared first: only values are left out.
            try:
                a, b = (list(csv.reader(io.StringIO(text), strict=True)) for text in (committed.stdout, here.read_text()))
            except csv.Error as error:
                out.append(f"results/{name} is not a well-formed CSV file: {error}")
                continue
            if a[:1] != b[:1] or any(len(row) != len(t[0]) for t in (a, b) for row in t[1:]):
                out.append(f"results/{name} differs from HEAD in its header or in the width of a row")
                continue
            header = a[0] if a else []
            timed_columns = {i for i, column in enumerate(header) for path in paths
                             if fnmatch.fnmatchcase(column, ".".join(path))}
            random_columns = {i for i, column in enumerate(header) for path in shuffled
                              if fnmatch.fnmatchcase(column, ".".join(path))}
            if header and len(timed_columns | random_columns) == len(header):
                out.append(f"the --timed and --random paths leave no column of results/{name} to compare")
                continue
            if not all(number(row[i]) for t in (a, b) for row in t[1:] for i in timed_columns):
                out.append(f"results/{name} has a value in a --timed column that is not a finite number")
                continue
            if len(a) != len(b):
                out.append(f"results/{name} differs from HEAD in its number of rows")
                continue
            for i in sorted(random_columns):
                cells = [(x[i], y[i]) for x, y in zip(a[1:], b[1:])]
                if any(fixed(was) is None or fixed(was) != fixed(now) for was, now in cells if was and now):
                    out.append(f"results/{name}: the --random column {header[i]} has a value without a uuid or a "
                               "time, or one that differs from HEAD's beyond them")
                    continue
                forward, backward = links.setdefault(header[i], ({}, {}))
                for was, now in cells:
                    if (was == "") != (now == "") or forward.setdefault(was, now) != now \
                            or backward.setdefault(now, was) != was:
                        out.append(f"results/{name}: the --random column {header[i]} does not keep its links "
                                   "(a value of HEAD became two in this run, two became one, or an empty cell "
                                   "changed)")
                        break
            paths = paths + shuffled
            remove = drop_columns
        else:
            a, b = json.loads(committed.stdout), json.loads(here.read_text())
            for path in paths:
                was, now = leaves(a, path), leaves(b, path)
                if any(isinstance(v, (dict, list)) for v in was.values()):
                    out.append(f"--timed {name}:{'.'.join(path)} matches an object or a list in HEAD: "
                               "name the values inside it")
                elif was.keys() != now.keys() or any(kind(was[k]) != kind(now[k]) or kind(was[k]) == "bad" for k in was):
                    out.append(f"--timed {name}:{'.'.join(path)} matches other places or types in this run than "
                               "in HEAD, or a number that is not finite")
            remove = drop
        for path in paths:  # each on the committed file as it is, so that paths may overlap
            if not remove(copy.deepcopy(a), path):
                flag = "--random" if path in shuffled else "--timed"
                out.append(f"{flag} {name}:{'.'.join(path)} matches nothing in the committed results/{name}")
        for path in paths:
            remove(a, path)
            remove(b, path)
        if not same(a, b):
            given = (("--timed", any(n == name for n, _ in timed)), ("--random", bool(shuffled)))
            flags = " and ".join(f for f, listed in given if listed)
            out.append(f"results/{name} differs from HEAD beyond the values at {flags} paths")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timed", action="append", type=_timed, default=[], metavar="FILE:PATH",
                        help="wall-clock values in a JSON or CSV file under results/, left out of the comparison")
    parser.add_argument("--random", action="append", type=_random, default=[], metavar="FILE:COLUMN",
                        help="a CSV column of random identifiers or creation times: left out, its links kept")
    args = parser.parse_args(argv)
    found = problems(args.timed, args.random)
    for line in found:
        print(line, file=sys.stderr)
    if found:
        print("CHECK_COMMITTED=1: this run did not reproduce the committed results", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
