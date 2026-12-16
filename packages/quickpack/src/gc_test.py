"""Standalone fixture. Run python3 gc_test.py /absolute/path/to/qpk."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

QPK = str(Path(sys.argv.pop(1)).resolve())


class Collection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.history = self.root / ".qpk-history"
        self.live = self.root / ".quickpack"
        self.live.mkdir()
        (self.live / ".qpk-lock").write_text("version: 1\npackages: {}\n")
        (self.live / ".qpk-previous").write_text("qpk-AAAAAA")
        self.head = self.slot("AAAAAA", "BBBBBB")
        self.tail = self.slot("BBBBBB")
        self.orphan = self.slot("CCCCCC", "CCCCCC")

    def slot(self, name, parent=None):
        slot = self.history / ("qpk-" + name)
        store = slot / "store"
        store.mkdir(parents=True)
        (store / ".qpk-lock").write_bytes((self.live / ".qpk-lock").read_bytes())
        if parent:
            (store / ".qpk-previous").write_text("qpk-" + parent)
        return slot

    def gc(self, *args, fail=False):
        result = subprocess.run([QPK, "gc", *args], cwd=self.root, capture_output=True)
        self.assertEqual(result.returncode != 0, fail, result.stderr)

    def test_chain_pins_leases_and_dry_run(self):
        pinned = self.slot("DDDDDD", "EEEEEE")
        ancestor = self.slot("EEEEEE")
        (pinned / ".pin").touch()
        self.gc("--dry-run")
        self.assertTrue(self.orphan.exists())
        for target in (self.orphan, self.orphan / "store"):
            fd = os.open(target, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
                self.gc()
                self.assertTrue(self.orphan.exists())
            finally:
                os.close(fd)
        self.gc()
        self.assertFalse(self.orphan.exists())
        self.gc()
        for path in (self.live, self.head, self.tail, pinned, ancestor):
            self.assertTrue(path.is_dir())

    def test_refuse_pending_invalid_chain_and_busy_project(self):
        pending = self.history / "pending"
        pending.touch()
        self.gc(fail=True)
        pending.unlink()
        fd = os.open(self.root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            self.gc(fail=True)
        finally:
            os.close(fd)
        (self.head / "store/.qpk-previous").write_text("../outside")
        self.gc(fail=True)
        self.assertTrue(self.orphan.exists())

    def test_unknown_and_external_paths_survive(self):
        unknown = self.history / "qpk-XXXXXX"
        unknown.mkdir()
        (unknown / "user").touch()
        (self.history / "qpk-YYYYYY").symlink_to(self.live)
        (self.orphan / "store/link").symlink_to(self.live)
        self.gc()
        self.assertTrue((unknown / "user").exists())
        self.assertTrue((self.history / "qpk-YYYYYY").is_symlink())
        self.assertTrue((self.live / ".qpk-lock").exists())

    def test_real_rollbacks_after_collection(self):
        project = self.root / "project"
        upstream = project / "upstream"
        upstream.mkdir(parents=True)
        (upstream / "LICENSE").write_text(
            "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
        )
        (project / "quickpack.yaml").write_text(
            "package:\n  name: demo\nlibs:\n  fixture:\n    source: path\n    path: upstream\n"
        )

        def run(*args):
            env = os.environ.copy()
            env.pop("QPK_RECIPES", None)
            subprocess.run([QPK, *args], cwd=project, env=env, check=True)

        for version in ("one", "two", "three"):
            (upstream / "data").write_text(version)
            run("install")
        displaced = (project / ".quickpack/.qpk-previous").read_text()
        upstream.rename(project / "offline")
        run("gc")
        run("rollback")
        run("gc")
        self.assertFalse((project / ".qpk-history" / displaced).exists())
        self.assertEqual((project / ".quickpack/libs/fixture/data").read_text(), "two")
        run("rollback")
        self.assertEqual((project / ".quickpack/libs/fixture/data").read_text(), "one")


if __name__ == "__main__":
    unittest.main()
