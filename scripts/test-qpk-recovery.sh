#!/usr/bin/env bash
# bash scripts/test-qpk-recovery.sh /absolute/path/to/test-qpk
# Requires Python 3.9+ and a test build implementing QPK_TEST_FAILPOINT.
# crash:locked (after recover), staged, draft, pending, exchanged, published
# exit immediately with status 86. enospc:stage, draft, publish return
# NoSpaceLeft before writes/rename, exercising ordinary cleanup and swap-back.
set -euo pipefail
exec python3 -I - "${1:-./zig-out/bin/qpk}" <<'PY'
import os
import json
import shlex
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

binary = Path(sys.argv[1]).resolve(strict=True)
install = ("install",)
rollback = ("rollback",)
data = "kernels/fixture/data"
lock = Path("quickpack.lock")
pending = Path(".qpk-history/pending")
journal_meta = Path(".qpk-history/journal")
epoch_file = Path(".qpk-history/epoch")
draft = Path(".qpk-history/draft")
patch = Path("replacement")
source = Path("upstream/data")


def require(ok, message):
    if not ok:
        raise RuntimeError(f"{Path.cwd().name}: {message}")


def start(args, fault=None, extra_env=None):
    env = dict(PATH=os.environ["PATH"], HOME=str(Path.cwd() / "home"),
               QUICKPACK_HOME=str(Path.cwd() / "qpk-home"),
               TMPDIR=str(Path.cwd() / "tmp"), LC_ALL="C")
    if fault:
        env["QPK_TEST_FAILPOINT"] = fault
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen([binary, *args], env=env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True)


def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.communicate(timeout=5)


def finish(proc, fault=None):
    try:
        log, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        stop(proc)
        raise
    code = proc.returncode
    if fault in ("InstallBusy", "InstallConflict", "NoSpaceLeft"):
        ok = code > 0 and code != 86 and fault in log
    else:
        ok = code == (86 if fault else 0)
    require(ok, f"{proc.args} expected {fault or 'success'}, exit {code}\n{log}")


def run(args=install, fault=None):
    finish(start(args, fault), "NoSpaceLeft" if fault and fault.startswith("enospc:") else fault)


def snapshot(fd):
    def read(path):
        with os.fdopen(os.open(path, os.O_RDONLY, dir_fd=fd), "rb") as f:
            return f.read()
    return read(data), read(".qpk-lock"), read("THIRD_PARTY_NOTICES.md")


def live():
    fd = os.open(".quickpack", os.O_RDONLY | os.O_DIRECTORY)
    try:
        return snapshot(fd)
    finally:
        os.close(fd)


def consistent(expected):
    require(live() == expected, "unexpected live generation")
    require(lock.read_bytes() == expected[1], "external lock differs from generation")
    require(not pending.exists(), "pending journal survived recovery")
    require(not journal_meta.exists(), "journal metadata survived recovery")
    require(source.read_bytes() == b"original\n", "patch modified upstream")


def seed(root, name):
    project = root / name
    project.mkdir()
    os.chdir(project)
    for d in ("home", "tmp", "upstream", "qpk-home"):
        Path(d).mkdir()
    source.write_text("original\n")
    Path("upstream/LICENSE").write_text(
        "MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    # The approved command names its own barrier. Build HOME is disposable.
    barrier = shlex.quote(str(project / "home"))
    command = f"echo ready > {barrier}/ready; read token < {barrier}/gate"
    Path("quickpack.yaml").write_text(f"""package:
  name: recovery
  version: 0.1.0
kernels:
  fixture:
    source: path
    path: upstream
    build: {json.dumps(command)}
    patches:
      - replace: data
        path: replacement
""")
    patch.write_text("old\n")
    run()
    old = live()
    require(old[0] == b"old\n" and old[1] and old[2], "invalid baseline")
    consistent(old)
    patch.write_text("new\n")
    return old


def inject(root, args, fault):
    name = args[0] + "-" + fault.replace(":", "-")
    old = seed(root, name)
    before = old
    if args == rollback:
        run()
        before = live()
        require(before[0] == b"new\n" and before[1] != old[1], "upgrade missing")
        consistent(before)
    run(args, fault)
    after = live()
    if fault in ("crash:exchanged", "crash:published"):
        if args == rollback:
            require(after == old, "rollback exposed unexpected generation")
        else:
            require(after[0] == b"new\n" and after[1] != old[1] and after[2],
                    "incomplete upgrade")
    else:
        require(after == before, "failed transaction changed live state")
    external = after if fault == "crash:published" else before
    require(lock.read_bytes() == external[1], "wrong pre-recovery external lock")
    require(pending.exists() == (fault in ("crash:pending", "crash:exchanged")),
            "unexpected pending state")
    if pending.exists():
        journal = pending.read_bytes()
        require(journal and journal != before[1], "invalid journal candidate")
        if fault == "crash:exchanged":
            require(journal == after[1], "journal differs from exchanged lock")
    require(draft.exists() == (fault == "crash:draft"), "unexpected draft state")
    # Force recovery twice without permitting an install to hide journal errors.
    for _ in range(2):
        run(install, "crash:locked")
        consistent(after)
    if after == old:
        run()
        upgraded = live()
        require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "retry failed")
        consistent(upgraded)
        require(not draft.exists(), "stale draft after retry")
    Path("upstream").rename("unavailable")
    patch.unlink()
    run(rollback)
    require(live() == old and lock.read_bytes() == old[1] and not pending.exists(),
            "offline rollback failed")
    print("PASS", name, flush=True)


def contention(root):
    old = seed(root, "contention")
    run(("approve", "fixture"))
    os.mkfifo("home/gate")
    gate = os.open("home/gate", os.O_RDWR | os.O_NONBLOCK)
    reader = os.open(".quickpack", os.O_RDONLY | os.O_DIRECTORY)
    writer = start(("install", "--allow-builds"))
    try:
        deadline = time.monotonic() + 30
        while not Path("home/ready").exists():
            if writer.poll() is not None:
                finish(writer)
                raise RuntimeError("fixture build never reached barrier")
            require(time.monotonic() < deadline, "writer barrier timeout")
            time.sleep(0.01)
        for args in (install, rollback):
            finish(start(args), "InstallBusy")
            consistent(old)
        os.write(gate, b"go\n")
        seen = set()
        deadline = time.monotonic() + 30
        while writer.poll() is None:
            require(time.monotonic() < deadline, "writer completion timeout")
            seen.add(live())
            time.sleep(0.001)
        finish(writer)
        new = live()
        require(new[0] == b"new\n" and new[1] != old[1], "winning writer failed")
        consistent(new)
        require(snapshot(reader) == old, "pinned reader lost its generation")
        require(seen <= {old, new}, "reader observed mixed generation")
    finally:
        os.close(gate)
        os.close(reader)
        if writer.poll() is None:
            stop(writer)
    run(rollback)
    consistent(old)
    print("PASS contention", flush=True)


def corrupt_exchanged_restores_prior(root):
    for mode in ("payload", "marker"):
        old = seed(root, f"corrupt-exchanged-{mode}")
        run(install, "crash:exchanged")
        require(pending.exists() and journal_meta.exists(), "missing journal state after exchange")
        if mode == "payload":
            (Path(".quickpack") / data).write_bytes(b"corrupted\n")
        else:
            Path(".quickpack/.qpk-lock").write_bytes(b"not-valid-lock\n")
        for _ in range(2):
            run(install, "crash:locked")
            consistent(old)
        run()
        upgraded = live()
        require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "retry after corrupt restore failed")
        consistent(upgraded)
        print(f"PASS corrupt-exchanged-{mode}", flush=True)


def stale_after_rollback(root):
    old = seed(root, "stale-after-rollback")
    require(int(epoch_file.read_text().strip()) == 1, "unexpected baseline epoch")
    ready = Path.cwd() / "home/pause_ready"
    gate_path = Path.cwd() / "home/pause_gate"
    os.mkfifo(gate_path)
    gate = os.open(gate_path, os.O_RDWR | os.O_NONBLOCK)
    writer = start(install, "pause:before-lock", extra_env={
        "QPK_TEST_PAUSE_READY": str(ready),
        "QPK_TEST_PAUSE_GATE": str(gate_path),
    })
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            if writer.poll() is not None:
                finish(writer)
                raise RuntimeError("stale writer never reached pause barrier")
            require(time.monotonic() < deadline, "stale writer barrier timeout")
            time.sleep(0.01)
        run()
        new = live()
        require(new[0] == b"new\n" and new[1] != old[1], "intervening install failed")
        consistent(new)
        run(rollback)
        consistent(old)
        require(lock.read_bytes() == old[1], "rollback lock bytes mismatch")
        require(int(epoch_file.read_text().strip()) == 3, "epoch did not advance across install+rollback")
        os.write(gate, b"g")
        finish(writer, "InstallConflict")
        consistent(old)
        require(int(epoch_file.read_text().strip()) == 3, "rejected writer mutated epoch")
    finally:
        os.close(gate)
        if writer.poll() is None:
            stop(writer)
    print("PASS stale-after-rollback", flush=True)


original = Path.cwd()
with tempfile.TemporaryDirectory(prefix="qpk-recovery-") as tmp:
    root = Path(tmp).resolve()
    try:
        for args in (install, rollback):
            if args == install:
                for fault in ("crash:locked", "crash:staged", "enospc:stage"):
                    inject(root, args, fault)
            for fault in ("crash:draft", "crash:pending", "crash:exchanged",
                          "crash:published", "enospc:draft", "enospc:publish"):
                inject(root, args, fault)
        contention(root)
        corrupt_exchanged_restores_prior(root)
        stale_after_rollback(root)
    finally:
        os.chdir(original)
PY
