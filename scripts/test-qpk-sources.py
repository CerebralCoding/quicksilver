"""Exercise path and URL sources with a disposable loopback server."""
import hashlib
import http.server
import io
import os
import random
import re
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading
import unittest
import zipfile

qpk = Path("zig-out/bin/qpk").resolve()
data = b"SPDX-License-Identifier: MIT\nsample\n"
digest = hashlib.sha256(data).hexdigest()


class Inputs(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.project = Path(root.name) / "project with spaces"
        self.project.mkdir()
        self.lib = self.project.parent / "math"
        self.lib.mkdir()
        (self.lib/"LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
        (self.lib/"data.txt").write_bytes(data)
        self.call("init", "demo")

    def call(self, *args, reject=False):
        r = subprocess.run([qpk, *args], cwd=self.project, capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode != 0, reject, r.stderr[:600])
        return r.stdout.strip()

    def test_paths(self):
        self.call("add", "../math")
        self.call("add", self.lib, "--name", "absolute")
        self.call("install", self.lib.as_uri())
        self.call("add", "../math/data.txt", "--name", "file", "--kind", "asset")
        for name in ("math", "absolute", "file"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)
        self.call("verify")

    def test_file_uri(self):
        target = self.lib.rename(self.lib.parent/"two words")
        self.call("add", target.as_uri(), "--name", "uri")
        self.assertEqual((self.project/self.call("path", "uri")/"data.txt").read_bytes(), data)
        self.call("add", target.as_uri()+"%00", "--name", "bad", reject=True)

    def test_named_replay(self):
        self.call("add", "path:../math")
        self.call("install", "--offline")
        self.call("install", "math")
        self.call("install", "--frozen")

    def test_filtered_install_preserves_drift(self):
        self.call("add", "../math")
        self.call("add", "../math", "--name", "second")
        manifest = self.project/"quickpack.yaml"
        alternate = self.lib.parent/"alternate"
        alternate.mkdir()
        (alternate/"LICENSE").write_bytes((self.lib/"LICENSE").read_bytes())
        (alternate/"data.txt").write_bytes(data+b"changed")
        manifest.write_text(manifest.read_text().replace("../math", "../alternate", 1))
        self.call("install", "second")
        self.call("install", "--frozen", reject=True)
        self.call("install")
        self.call("install", "--offline")
        self.assertEqual((self.project/self.call("path", "math")/"data.txt").read_bytes(), data+b"changed")

    def test_remove_offline(self):
        self.call("add", "../math")
        self.call("add", "../math", "--name", "second")
        self.lib.rename(self.lib.parent/"missing")
        self.call("remove", "math")
        self.call("path", "math", reject=True)
        self.assertFalse((self.project/".quickpack/libs/math").exists())
        self.assertTrue((self.project/".quickpack/libs/second").is_dir())
        self.call("install", "--offline")
        self.call("remove", "second")
        self.call("verify")
        self.call("install", "--offline")

    def test_batch(self):
        manifest = self.project/"quickpack.yaml"
        before = manifest.read_bytes()
        self.call("install", "../math", "../missing", reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertFalse((self.project/"quickpack.lock").exists())
        self.assertFalse((self.project/".quickpack/libs/math").exists())
        self.call("install", "../math", "unknown", reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.call("install", "../math", self.lib.as_uri(), reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.call("install", "../math", "../math/data.txt")
        self.call("install", "--offline")
        for name in ("math", "data_txt"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)

    def test_bad_add_flags(self):
        for args in (("--sha265", digest), ("--sha256",), ("--name",), ("--extra",)):
            self.call("add", "../math", *args, reject=True)
        self.assertFalse((self.project/"quickpack.lock").exists())

    def test_project_lifecycle(self):
        """Compare incremental state to an independent set and periodic full installs."""
        rng = random.Random(192)
        names = [f"lib{i}" for i in range(24)]
        for name in names:
            root = self.project/name
            root.mkdir()
            (root/"LICENSE").write_bytes((self.lib/"LICENSE").read_bytes())
            (root/"value").write_text(name)

        def snapshot():
            return tuple((self.project/f).read_bytes() for f in ("quickpack.yaml", "quickpack.lock"))

        active = set(names[:12])
        self.call("install", *("./"+name for name in sorted(active)))
        store = self.project/".quickpack/libs"
        for step in range(60):
            name = rng.choice(names)
            with self.subTest(step=step, name=name):
                if step % 6 == 0:
                    before = snapshot()
                    self.call("install", "./"+name, "./missing", reject=True)
                    self.assertEqual(before, snapshot())
                elif name in active and step % 2 == 0:
                    self.call("remove", name)
                    active.remove(name)
                else:
                    self.call("install", name if name in active else "./"+name)
                    active.add(name)
                self.assertEqual({f.name for f in store.iterdir()}, active)
                for installed in active:
                    self.assertEqual((store/installed/"value").read_text(), installed)
                self.call("install", "--offline")
                if step % 10 == 9:
                    before = snapshot()
                    self.call("install")
                    self.assertEqual(before, snapshot())
                    self.call("verify")

    def test_typo(self):
        self.call("install", "typo", reject=True)
        self.assertFalse((self.project/"quickpack.lock").exists())

    def test_failed_add(self):
        path = self.project/"quickpack.yaml"
        original = path.read_bytes()
        self.call("add", "path:../missing", reject=True)
        self.assertEqual(path.read_bytes(), original)

    def test_skill_install_matches_print(self):
        printed = subprocess.run([qpk, "skill", "print"], cwd=self.project, capture_output=True, timeout=30)
        self.assertEqual(printed.returncode, 0, printed.stderr[:600])
        self.call("skill", "install", "--local")
        installed = self.project/".agents/skills/quickpack/SKILL.md"
        self.assertEqual(installed.read_bytes(), printed.stdout)

    def test_init_run_info(self):
        out = self.call("run", "info")
        self.assertRegex(out, r"QUICKPACK_ROOT=(.+?)/\.quickpack QPK_ENDPOINT=(\S+) "
                              r"QUICKSILVER_BACKEND_PATH=(.+?)/\.quickpack/backends(?: |$)")

    def test_skill_paths_exist(self):
        root = qpk.parents[2]
        skill = (root/"packages/quickpack/skills/quickpack/SKILL.md").read_text()
        paths = set(re.findall(r"recipes/[A-Za-z0-9_./-]+\.yaml", skill))
        self.assertIn("recipes/m5-ultra-512.yaml", paths)
        for rel in sorted(paths):
            self.assertTrue((root/rel).is_file(), rel)
        for doc in (skill, (root/"README.md").read_text()):
            self.assertIn("qpk approve", doc)
            self.assertIn("--allow-builds", doc)
        readme = (root/"README.md").read_text()
        rev = re.search(r"github:davidtai/turbonax@([0-9a-f]{40})", readme)
        self.assertIsNotNone(rev)
        self.assertIn(f"rev: {rev.group(1)}", (root/"recipes/m5-ultra-512.yaml").read_text())

    def test_http(self):
        archive = self.lib.parent/"demo.tar.gz"
        with tarfile.open(archive, "w:gz") as out:
            out.add(self.lib, arcname="nested/math")
        requests = []
        def serve(*args, **kw):
            requests.append(True)
            return http.server.SimpleHTTPRequestHandler(*args, directory=self.lib.parent, **kw)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                for suffix in ("", "#sha256=abc", "#sha256="+"z"*64):
                    self.call("add", f"{url}/math/data.txt{suffix}", "--name", "invalid", reject=True)
                self.assertEqual(requests, [])
                (self.lib.parent/"invalid.tar.gz").write_bytes(b"invalid archive")
                bad = subprocess.run([qpk, "install", f"{url}/invalid.tar.gz//nested/math#sha256={'0'*64}"],
                                     cwd=self.project, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("SHA-256 mismatch", bad.stderr)
                self.call("add", f"{url}/math/data.txt#sha256={digest}", "--name", "text")
                self.call("add", f"{url}/demo.tar.gz//nested/math", "--name", "archive",
                          "--sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
                self.call("add", f"{url}/math/data.txt#sha256={'0'*64}", "--name", "wrong", reject=True)
                self.assertNotIn("wrong", (self.project/"quickpack.yaml").read_text())
            finally:
                server.shutdown()
                thread.join()
        for name in ("text", "archive"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)
        self.call("install", "--offline")
        self.call("verify")

    def test_archive_default_limits(self):
        """Default limits admit repositories above 4096 entries."""
        served = self.lib.parent
        many = served/"many.zip"
        with zipfile.ZipFile(many, "w", compression=zipfile.ZIP_STORED) as out:
            out.writestr("pkg/LICENSE", (self.lib/"LICENSE").read_text())
            for i in range(4200):
                out.writestr(f"pkg/f{i}", "")
        digest = hashlib.sha256(many.read_bytes()).hexdigest()

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                self.call("install", f"{url}/many.zip//pkg#sha256={digest}")
            finally:
                server.shutdown()
                thread.join()
        installed = self.project/self.call("path", "pkg")
        self.assertTrue((installed/"LICENSE").is_file())
        self.assertTrue((installed/"f4199").is_file())
        self.assertNotIn("limits:", (self.project/"quickpack.lock").read_text())
        self.call("install", "--frozen")
        self.call("install", "--offline")
        self.call("verify")

    def test_archive_limits(self):
        """Manifest limits reject crafted archives before staging, and are recorded in the lock."""
        served = self.lib.parent

        class Zeros(io.RawIOBase):
            def __init__(self, size):
                self.left = size

            def readable(self):
                return True

            def read(self, size=-1):
                if self.left <= 0:
                    return b""
                n = self.left if size is None or size < 0 else min(size, self.left)
                self.left -= n
                return b"\0" * n

        # A tiny tar.gz that expands past a lowered uncompressed byte limit.
        bomb = served/"bomb.tar.gz"
        with tarfile.open(bomb, "w:gz", compresslevel=1) as out:
            info = tarfile.TarInfo("pkg/big.bin")
            info.size = 8 * 1024 * 1024
            out.addfile(info, Zeros(info.size))
        many = served/"many.zip"
        with zipfile.ZipFile(many, "w", compression=zipfile.ZIP_STORED) as out:
            out.writestr("pkg/LICENSE", (self.lib/"LICENSE").read_text())
            for i in range(40):
                out.writestr(f"pkg/f{i}", "")
        bomb_sha = hashlib.sha256(bomb.read_bytes()).hexdigest()
        many_sha = hashlib.sha256(many.read_bytes()).hexdigest()

        def manifest(limits):
            return ("package:\n  name: demo\n  version: 0.1.0\nlibs:\n  pkg:\n"
                    f"    source: url\n    url: {url}/many.zip//pkg\n"
                    f"    sha256: {many_sha}\n{limits}")

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                # Invalid overrides are rejected before any lock or staging exists.
                for bad in ("    limits: {}\n", "    limits:\n      entries: 0\n",
                            "    limits:\n      bytes: -1\n", "    limits:\n      entries: many\n",
                            "    limits:\n      other: 5\n", "    limits: 5\n"):
                    (self.project/"quickpack.yaml").write_text(manifest(bad))
                    self.call("install", reject=True)
                    self.assertFalse((self.project/"quickpack.lock").exists(), bad)
                    self.assertEqual(list(self.project.rglob(".staging")), [], bad)

                # Over the entry limit: fails with ArchiveTooLarge and leaves no residue.
                (self.project/"quickpack.yaml").write_text(manifest("    limits:\n      entries: 10\n"))
                r = subprocess.run([qpk, "install"], cwd=self.project, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("ArchiveTooLarge", r.stderr)
                self.assertEqual(list(self.project.rglob(".staging")), [])
                self.assertEqual(list((self.project/".qpk-history").glob("qpk-*"))
                                 if (self.project/".qpk-history").exists() else [], [])
                self.assertFalse((self.project/"quickpack.lock").exists())

                # Over the byte limit: a decompression bomb fails before extraction.
                (self.project/"quickpack.yaml").write_text(
                    "package:\n  name: demo\n  version: 0.1.0\nlibs:\n  pkg:\n"
                    f"    source: url\n    url: {url}/bomb.tar.gz//pkg\n    sha256: {bomb_sha}\n"
                    "    limits:\n      bytes: 1048576\n")
                r = subprocess.run([qpk, "install"], cwd=self.project, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("ArchiveTooLarge", r.stderr)
                self.assertEqual(list(self.project.rglob(".staging")), [])
                self.assertFalse((self.project/"quickpack.lock").exists())

                # A sufficient override installs and is recorded in the lock.
                (self.project/"quickpack.yaml").write_text(manifest("    limits:\n      entries: 100\n      bytes: 4096\n"))
                self.call("install")
                lock = (self.project/"quickpack.lock").read_text()
                self.assertIn("    limits:\n      entries: 100\n      bytes: 4096\n", lock)
                self.call("install", "--frozen")
                self.call("install", "--offline")
                self.call("verify")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
