# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Tests of tools/environment.py: run with `python -m unittest discover -s tools`."""

import getpass
import json
import platform
import socket
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import environment  # noqa: E402


class TestRecord(unittest.TestCase):
    def test_record_has_the_fields_and_nothing_identifying(self):
        rec = environment.record(started=0.0, programs={"hypoDD": "2.1b"})
        self.assertEqual(rec["schema"], environment.SCHEMA)
        self.assertEqual(rec["recorded"], "at the end of the run")
        self.assertEqual(list(rec["packages"]), list(environment.PACKAGES))
        self.assertEqual(rec["programs"], {"hypoDD": "2.1b"})
        self.assertGreater(rec["run_time_s"], 0)
        self.assertEqual(set(rec["machine"]), {"cpu", "cpu_count", "ram_gb", "gpus", "os", "architecture"})
        text = json.dumps(rec)
        environment.check_anonymous(rec)
        for value in (getpass.getuser(), socket.gethostname(), str(Path.home()), platform.version()):
            if len(value) >= 3:
                self.assertNotIn(value, text)

    def test_identifying_text_is_refused(self):
        leaks = (str(Path.home()) + "/data", socket.gethostname(), platform.version(), "/tmp/x", "02:42:ac:11:00:02")
        free_text = ("file:///srv/study/data", "see ~/study/out", "ran by someone@example.org", "on alice@workstation",
                     "from /var/home/alice/study", "C:\\Users\\alice\\study", "PATH=/opt/x:/home/alice/bin",
                     "at 10.1.2.3", "at 2001:db8::abc", "at fe80::1", "in /scratch/alice/run", "in `/home/alice/run`",
                     "data in (/srv/data/x)", "\\\\server\\share", "run at 10.1.2.3.", "ip:2001:db8::1",
                     "file /project-alice", "see /Lab Files/team/private", 'contact "a b"@example.org',
                     "on Linux 6.8.0-52-generic #53-Ubuntu SMP", "5.15.153.1-microsoft-standard-WSL2",
                     "Darwin Kernel Version 24.1.0: xnu-11215.41.3~2/RELEASE_ARM64_T6000")
        for leak in leaks + free_text:
            if len(leak) < 3:
                continue
            for where in ({"note": leak}, {"programs": {leak: "1"}}, {leak: 1}):
                with self.subTest(leak=leak, where=where), self.assertRaises(ValueError):
                    environment.check_anonymous(where)

    def test_short_user_and_host_names_are_refused(self):
        with mock.patch.object(environment.getpass, "getuser", return_value="q"), \
                mock.patch.object(environment.socket, "gethostname", return_value="pc"):
            for note in ("run by q", "host pc", "Q: done"):
                with self.subTest(note=note), self.assertRaises(ValueError):
                    environment.check_anonymous({"note": note})
            environment.check_anonymous({"note": "run by a quiet process on a lab computer"})

    def test_programs_and_commit_must_be_plain(self):
        for rec in ({"programs": {"hypoDD": "2.1b run on node7 at noon"}}, {"programs": {"x y": "1"}},
                    {"seis": {"commit": "main of my fork"}}):
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                environment.check_anonymous(rec)
        environment.check_anonymous({"programs": {"hypoDD": "2.1b", "NonLinLoc": "7.00.16"},
                                     "seis": {"commit": "1363348bbbee9f959844b707f34db78aa644b4a0"}})

    def test_plain_notes_pass(self):
        for note in ("Package versions come from the study's Python environment, read after the run.", "seis 0.1.0 (1363348), Python 3.14", "GPU: none; 64 GB RAM",
                     "velocities in km/s, and/or 1/2 of the run; see https://seisbrain.github.io/seis/", "NonLinLoc 7.00.16, numpy 2.3.1"):
            with self.subTest(note=note):
                environment.check_anonymous({"note": note})

    def test_main_writes_nothing_when_the_record_identifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "environment.json"
            code = environment.main(["--out", str(out), "--note", str(Path.home())])
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())
            self.assertEqual(environment.main(["--out", str(out), "--run-date", "2026-12-16", "--after-run"]), 0)
            rec = json.loads(out.read_text())
            self.assertEqual((rec["run_date"], rec["recorded"], rec["run_time_s"]), ("2026-12-16", "after the run", None))

    def test_venv_versions_come_from_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            (venv / "pyvenv.cfg").write_text("implementation = CPython\nversion_info = 3.14.0\n")
            site = venv / "lib" / "python3.14" / "site-packages"
            for name, version in (("seis", "0.1.0"), ("numpy", "2.5.5")):
                info = site / f"{name}-{version}.dist-info"
                info.mkdir(parents=True)
                (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            rec = environment.record(venv=venv, seis_commit="abc1234")
            self.assertEqual(rec["python"], "3.14.0 (CPython)")
            self.assertEqual(rec["seis"], {"version": "0.1.0", "commit": "abc1234"})
            self.assertEqual(rec["packages"]["numpy"], "2.5.5")
            self.assertIsNone(rec["packages"]["obspy"])

    def test_installed_commit_wins_and_a_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            (venv / "pyvenv.cfg").write_text("implementation = CPython\nversion_info = 3.14.0\n")
            info = venv / "lib" / "python3.14" / "site-packages" / "seis-0.1.0.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text("Metadata-Version: 2.1\nName: seis\nVersion: 0.1.0\n")
            (info / "direct_url.json").write_text(json.dumps(
                {"url": "https://example.org/seis", "vcs_info": {"vcs": "git", "commit_id": "abc1234def"}}))
            rec = environment.record(venv=venv, seis_commit="abc1234")
            self.assertEqual(rec["seis"]["commit"], "abc1234def")
            with self.assertRaises(SystemExit):
                environment.record(venv=venv, seis_commit="fff0000")


if __name__ == "__main__":
    unittest.main()
