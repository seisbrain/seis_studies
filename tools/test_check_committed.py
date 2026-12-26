# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Tests of tools/check_committed.py: run with `python -m unittest discover -s tools`."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "check_committed.py"
ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.org", GIT_COMMITTER_NAME="t",
           GIT_COMMITTER_EMAIL="t@example.org", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
SUMMARY = {"origin": {"seconds": " 7.75"}, "UUSS": {"seconds": 12.3, "events": 5},
           "HypoDD": {"seconds": 40.1, "events": 4}, "runs": [{"seconds": 1.0}, {"seconds": 2.0}]}


class TestCheckCommitted(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        repo = Path(self.tmp.name)
        self.study = repo / "studies" / "01-x"
        (self.study / "results").mkdir(parents=True)
        (self.study / "fig").mkdir()
        self.write("results/a.csv", "x\n1\n")
        self.write("results/summary.json", json.dumps(SUMMARY))
        self.write("fig/f.csv", "y\n2\n")
        self.write("fig/f.png", "png")
        self.git("init", "-q", cwd=repo)
        self.git("add", "-A", cwd=repo)
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "init", cwd=repo)

    def git(self, *args, cwd=None):
        subprocess.run(["git", *args], cwd=cwd or self.study, env=ENV, check=True, capture_output=True)

    def write(self, name, text):
        (self.study / name).write_text(text)

    def check(self, *timed, random=()):
        args = [a for t in timed for a in ("--timed", t)] + [a for t in random for a in ("--random", t)]
        return subprocess.run([sys.executable, "-I", str(TOOL), *args], cwd=self.study, env=ENV,
                              capture_output=True, text=True)

    def assertPasses(self, *timed, random=()):
        r = self.check(*timed, random=random)
        self.assertEqual(r.returncode, 0, r.stderr)

    def assertFails(self, why, *timed, random=()):
        r = self.check(*timed, random=random)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn(why, r.stderr)

    def summary(self, **changes):
        s = json.loads(json.dumps(SUMMARY))
        for path, value in changes.items():
            a, b = path.split("__")
            s[a][b] = value
        self.write("results/summary.json", json.dumps(s))

    def test_an_unchanged_run_passes(self):
        self.assertPasses()

    def test_a_changed_result_fails_staged_or_not(self):
        self.write("results/a.csv", "x\n2\n")
        self.assertFails("results/a.csv differs from HEAD")
        self.git("add", "results/a.csv")
        self.assertFails("results/a.csv differs from HEAD")

    def test_a_deleted_result_fails(self):
        (self.study / "results/a.csv").unlink()
        self.assertFails("results/a.csv differs from HEAD (D)")

    def test_a_new_file_fails(self):
        self.write("results/new.csv", "z\n")
        self.assertFails("results/new.csv is not committed")
        self.write("fig/new.png", "png")
        self.assertFails("fig/new.png is not committed")

    def test_figure_csvs_are_compared_and_pngs_not(self):
        self.write("fig/f.png", "other bytes")
        self.assertPasses()
        self.write("fig/f.csv", "y\n3\n")
        self.assertFails("fig/f.csv differs from HEAD")

    def test_nothing_committed_under_results_fails(self):
        self.git("rm", "-rq", "--cached", "results")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "drop")
        self.assertFails("nothing under results/ is committed at HEAD")

    def test_outside_a_git_checkout_fails(self):
        with tempfile.TemporaryDirectory() as other:
            r = subprocess.run([sys.executable, "-I", str(TOOL)], cwd=other, env=ENV, capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("needs a git checkout", r.stderr)

    def test_timed_values_are_left_out_only_at_their_paths(self):
        self.summary(UUSS__seconds=99.0, HypoDD__seconds=1.5)
        self.assertFails("results/summary.json differs from HEAD")
        self.assertFails("beyond the values at --timed paths", "summary.json:UUSS.seconds")
        self.assertPasses("summary.json:UUSS.seconds", "summary.json:HypoDD.seconds")

    def test_a_value_with_a_timed_key_elsewhere_is_still_compared(self):
        self.summary(UUSS__seconds=99.0, origin__seconds=" 7.80")
        self.assertFails("beyond the values at --timed paths", "summary.json:UUSS.seconds")
        self.assertFails("beyond the values at --timed paths", "summary.json:UUSS.seconds", "summary.json:runs.*.seconds")

    def test_wildcards_cover_objects_and_lists(self):
        s = json.loads(json.dumps(SUMMARY))
        s["UUSS"]["seconds"], s["HypoDD"]["seconds"], s["origin"]["seconds"] = 1.0, 2.0, "x"
        s["runs"] = [{"seconds": 5.0}, {"seconds": 6.0}]
        self.write("results/summary.json", json.dumps(s))
        self.assertPasses("summary.json:*.seconds", "summary.json:runs.*.seconds")
        s["UUSS"]["events"] = 6
        self.write("results/summary.json", json.dumps(s))
        self.assertFails("beyond the values at --timed paths", "summary.json:*.seconds", "summary.json:runs.*.seconds")

    def test_timed_csv_columns_are_left_out_and_the_rest_compared(self):
        self.write("results/timing.csv", "path,total_median,total_max,seconds\nseis,1.0,2.0,3.0\n")
        self.git("add", "results/timing.csv")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "timing")
        self.write("results/timing.csv", "path,total_median,total_max,seconds\nseis,1.5,2.5,3.5\n")
        self.assertFails("results/timing.csv differs from HEAD")
        self.assertFails("beyond the values at --timed paths", "timing.csv:total_*")
        self.assertPasses("timing.csv:total_*", "timing.csv:seconds")
        self.write("results/timing.csv", "path,total_median,total_max,seconds\nObsPy,1.5,2.5,3.5\n")
        self.assertFails("beyond the values at --timed paths", "timing.csv:total_*", "timing.csv:seconds")
        self.assertFails("matches nothing", "timing.csv:total_*", "timing.csv:second")

    def test_a_timed_csv_is_still_checked_for_its_header_widths_and_quoting(self):
        self.write("results/timing.csv", "path,total_median,total_max\nseis,1.0,2.0\n")
        self.git("add", "results/timing.csv")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "timing")
        self.assertPasses("timing.csv:total_*", "timing.csv:total_max")  # overlapping paths
        for text in ("path,total_median,total_min\nseis,1.0,2.0\n", "path,total_median\nseis,1.0\n",
                     "path,total_median,total_max\nseis,1.0\n", "path,total_median,total_max\nseis,1.0,2.0,3.0\n"):
            self.write("results/timing.csv", text)
            self.assertFails("in its header or in the width of a row", "timing.csv:total_*")
        self.write("results/timing.csv", 'path,total_median,total_max\n"sei"s,1.0,2.0\n')
        self.assertFails("is not a well-formed CSV file", "timing.csv:total_*")

    def test_timed_csv_columns_must_hold_numbers_and_leave_a_column(self):
        self.write("results/timing.csv", "path,total_median\nseis,1.0\n")
        self.write("results/runs.csv", "repeat,total\n1,1.0\n")
        self.git("add", "results")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "timing")
        self.write("results/timing.csv", "path,total_median\nSEIS,1.5\n")
        self.assertFails("leave no column", "timing.csv:*")
        self.assertFails("that is not a finite number", "timing.csv:pa*")  # the path column is not a time
        for value in ("", "nan", "inf"):
            self.write("results/timing.csv", f"path,total_median\nseis,{value}\n")
            self.assertFails("that is not a finite number", "timing.csv:total_*")
        self.write("results/timing.csv", "path,total_median\nseis,1.5\n")
        self.assertPasses("timing.csv:total_*")
        self.assertFails("leave no column", "runs.csv:*")

    def picks(self, text):
        """`text` with each pick/a, t0 ... as a pick id with its own uuid and a creation time of its own."""
        ids = {k: f"pick/{n:08x}-0000-4000-8000-000000000000" for n, k in enumerate("abcxyz")}
        for k, uri in ids.items():
            text = text.replace(f"pick/{k}", uri)
        return re.sub(r"\bt(\d)\b", r"2026-12-17 18:13:0\1.146307", text)

    def commit_picks(self):
        self.write("results/picks.csv", self.picks("resource_id,time,created\npick/a,1.0,t0\npick/b,2.0,t0\npick/c,3.0,\n"))
        self.write("results/links.csv", self.picks("event,resource_id\ne1,pick/a\ne1,pick/b\ne2,pick/c\n"))
        self.git("add", "results")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "picks")

    def test_random_columns_are_left_out_if_they_keep_their_links(self):
        self.commit_picks()
        self.write("results/picks.csv", self.picks("resource_id,time,created\npick/x,1.0,t1\npick/y,2.0,t1\npick/z,3.0,\n"))
        self.write("results/links.csv", self.picks("event,resource_id\ne1,pick/x\ne1,pick/y\ne2,pick/z\n"))
        self.assertFails("results/picks.csv differs from HEAD")
        both = ("picks.csv:resource_id", "picks.csv:created", "links.csv:resource_id")
        self.assertPasses(random=both)
        self.assertPasses(random=("picks.csv:resource_id", "picks.csv:cr*", "links.csv:resource_id"))
        self.assertFails("results/links.csv differs from HEAD", random=both[:2])  # links.csv still compared
        self.write("results/links.csv", self.picks("event,resource_id\ne2,pick/x\ne1,pick/y\ne2,pick/z\n"))
        self.assertFails("beyond the values at --random paths", random=both)  # the other columns still count

    def test_random_columns_must_keep_their_links(self):
        self.commit_picks()
        for picks, links in (
                ("pick/x,1.0,t1\npick/y,2.0,t1\npick/z,3.0,\n", "e1,pick/x\ne1,pick/z\ne2,pick/y\n"),  # across files
                ("pick/x,1.0,t1\npick/x,2.0,t1\npick/z,3.0,\n", "e1,pick/x\ne1,pick/x\ne2,pick/z\n"),  # two become one
                ("pick/x,1.0,t1\npick/y,2.0,t2\npick/z,3.0,\n", "e1,pick/x\ne1,pick/y\ne2,pick/z\n"),  # one becomes two
                ("pick/x,1.0,t1\npick/y,2.0,t1\npick/z,3.0,t1\n", "e1,pick/x\ne1,pick/y\ne2,pick/z\n")):  # not empty
            self.write("results/picks.csv", self.picks("resource_id,time,created\n" + picks))
            self.write("results/links.csv", self.picks("event,resource_id\n" + links))
            self.assertFails("does not keep its links",
                             random=("picks.csv:resource_id", "picks.csv:created", "links.csv:resource_id"))

    def test_random_values_change_only_in_their_uuid_or_time(self):
        self.commit_picks()
        new = self.picks("resource_id,time,created\npick/x,1.0,t1\npick/y,2.0,t1\npick/z,3.0,\n")
        random = ("picks.csv:resource_id", "picks.csv:created")
        for now in (new, new.replace("-0000-4000-8000-", "000040008000")):  # a uuid may lose its dashes
            self.write("results/picks.csv", now)
            self.assertPasses(random=random)
        for was, now in (("pick/", "bad/"), ("2026-12-17 18:13:01.146307", "bad"), ("-8000-000000000000", "")):
            self.write("results/picks.csv", new.replace(was, now))
            self.assertFails("or one that differs from HEAD's beyond them", random=random)
        self.git("checkout", "--", "results/picks.csv")
        self.assertFails("has a value without a uuid or a time", random=("links.csv:event",))

    def test_random_columns_are_checked_like_timed_ones(self):
        self.commit_picks()
        self.write("results/picks.csv", self.picks("resource_id,time,created\npick/x,1.0,t1\npick/y,2.0,t1\n"))
        self.assertFails("in its number of rows", random=("picks.csv:resource_id", "picks.csv:created"))
        self.write("results/picks.csv", self.picks("resource_id,time\npick/x,1.0\npick/y,2.0\npick/z,3.0\n"))
        self.assertFails("in its header or in the width of a row", random=("picks.csv:resource_id",))
        self.git("checkout", "--", "results/picks.csv")
        self.assertFails("leave no column", "picks.csv:time", random=("picks.csv:resource_id", "picks.csv:created"))
        self.assertFails("--random picks.csv:id matches nothing", random=("picks.csv:id",))
        r = self.check(random=("summary.json:UUSS.seconds",))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("--random takes a CSV file", r.stderr)

    def test_json_is_compared_with_its_types(self):
        for key, value in (("events", 5.0), ("events", True), ("flag", True)):
            s = json.loads(json.dumps(SUMMARY))
            s["UUSS"]["seconds"], s["UUSS"][key] = 1.0, value
            if key == "flag":  # 1 equals True in Python: commit 1, then write true
                s["UUSS"]["flag"] = 1
                self.write("results/summary.json", json.dumps(s))
                self.git("add", "results")
                self.git("-c", "commit.gpgsign=false", "commit", "-qm", "flag")
                s["UUSS"]["flag"] = True
            self.write("results/summary.json", json.dumps(s))
            self.assertFails("beyond the values at --timed paths", "summary.json:*.seconds", "summary.json:runs.*.seconds")
        s = json.loads(json.dumps(SUMMARY))
        s["UUSS"]["seconds"], s["UUSS"]["extra"] = 1.0, float("nan")
        self.git("add", "results")
        self.write("results/summary.json", json.dumps(s))
        self.git("add", "results")
        self.git("-c", "commit.gpgsign=false", "commit", "-qm", "nan")
        s["UUSS"]["seconds"] = 2.0
        self.write("results/summary.json", json.dumps(s))
        self.assertPasses("summary.json:UUSS.seconds")  # NaN equals NaN

    def test_timed_json_values_must_stay_in_place_and_of_their_type(self):
        for change in ("drop", None, True, {}, "failed", float("nan")):
            s = json.loads(json.dumps(SUMMARY))
            if change == "drop":
                del s["UUSS"]["seconds"]
            else:
                s["UUSS"]["seconds"] = change
            self.write("results/summary.json", json.dumps(s))
            self.assertFails("matches other places or types", "summary.json:*.seconds")
        s = json.loads(json.dumps(SUMMARY))
        s["runs"].append({"seconds": 3.0})
        self.write("results/summary.json", json.dumps(s))
        self.assertFails("matches other places or types", "summary.json:runs.*.seconds")
        s = json.loads(json.dumps(SUMMARY))
        s["UUSS"]["seconds"], s["origin"]["seconds"] = 13, " 8.5"  # an int for a float is the same type
        self.write("results/summary.json", json.dumps(s))
        self.assertPasses("summary.json:*.seconds")

    def test_a_timed_json_path_must_name_values_not_objects_or_lists(self):
        s = json.loads(json.dumps(SUMMARY))
        s["UUSS"] = {"z": 1}
        s["runs"][1] = {"z": 1}
        self.write("results/summary.json", json.dumps(s))
        self.assertFails("matches an object or a list", "summary.json:UUSS")
        self.assertFails("matches an object or a list", "summary.json:runs.*")
        s = json.loads(json.dumps(SUMMARY))
        s["origin"]["seconds"] = "anything at all"  # a timed string may change to any string
        self.write("results/summary.json", json.dumps(s))
        self.assertPasses("summary.json:origin.seconds")

    def test_a_timed_file_must_be_json_or_csv(self):
        r = self.check("timing.tsv:total")
        self.assertEqual(r.returncode, 2)
        self.assertIn("or a CSV file and a column", r.stderr)

    def test_a_timed_path_that_matches_nothing_fails(self):
        self.assertFails("matches nothing", "summary.json:UUSS.second")

    def test_a_deleted_timed_file_fails(self):
        (self.study / "results/summary.json").unlink()
        self.assertFails("is not in both HEAD and this run", "summary.json:UUSS.seconds")

    def test_a_malformed_timed_argument_is_refused(self):
        r = self.check("summary.json")
        self.assertEqual(r.returncode, 2)
        self.assertIn("expected FILE:PATH", r.stderr)


if __name__ == "__main__":
    unittest.main()
