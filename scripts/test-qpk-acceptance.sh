#!/usr/bin/env bash
# Q6 local acceptance. Pass a NEW evidence directory, or use the printed temp path.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exec python3 -I - "$root" "$@" <<'PY'
import datetime, hashlib, json, os, platform, re, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path

if len(sys.argv) not in (2, 3):
    raise SystemExit("usage: test-qpk-acceptance.sh [NEW_EVIDENCE_DIR]")
os.umask(0o077)
if len(sys.argv) == 3:
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=False)
else:
    out = Path(tempfile.mkdtemp(prefix="qpk-acceptance-")).resolve()
print("Acceptance evidence:", out, flush=True)
bin_dir = Path(sys.argv[1]) / "zig-out/bin"
tools = {name: Path(os.getenv(name.upper(), bin_dir / name)).resolve()
         for name in ("qpk", "quickdevice")}
log = out / "transcript.txt"
log.touch()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

receipt = dict(schema=1, status="failed", started=now(), endpoint="cpu",
               os=platform.system().lower(), arch=platform.machine(),
               ci={k: os.environ[k] for k in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT",
                                              "GITHUB_SHA", "GITHUB_JOB") if k in os.environ},
               tools={}, steps=[], snapshots={}, trust={
                   "cli": "operator-supplied local binaries, publisher identity unchecked",
                   "source": "generated local MIT fixture only",
                   "build": "default denied, explicit fixture approval for fixed local marker"})
def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def run(label, tool, *args, reject=False):
    command = [str(tools[tool]), *args]
    result = subprocess.run(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    stdout = result.stdout.decode(errors="replace")
    stderr = result.stderr.decode(errors="replace")
    receipt["steps"].append(dict(label=label, argv=command, expected="reject" if reject else "accept",
                                 exit_code=result.returncode, allow_builds="--allow-builds" in args))
    with log.open("a") as f:
        print("\n#", label, "\n$", " ".join(map(shlex.quote, command)), file=f)
        print(stdout, stderr, "exit", result.returncode, file=f)
    require(result.returncode > 0 if reject else result.returncode == 0,
            label + " unexpected exit " + str(result.returncode))
    return stdout, stderr

def snapshot(label, expected, approved):
    run(label + "-verify", "qpk", "verify")
    run(label + "-notices", "qpk", "notices", "--write")
    notices = work / "THIRD_PARTY_NOTICES.md"
    require("fixture" in notices.read_text(), "missing fixture attribution")
    require((pkg / "data").read_text() == expected, "incorrect patched data")
    marker = pkg / "marker"
    require(marker.read_text() == "approved\n" if approved else not marker.exists(),
            "unexpected build authorization result")
    require(sha(patch) in lock.read_text(), "patch digest absent from lock")
    dest = out / label
    dest.mkdir()
    for path in (manifest, lock, patch, notices):
        shutil.copyfile(path, dest / path.name)
    inventory = {str(p.relative_to(pkg)): sha(p) for p in sorted(pkg.rglob("*")) if p.is_file()}
    record = dict(files=inventory, lock_sha256=sha(lock), manifest_sha256=sha(manifest),
                  patch_sha256=sha(patch), notices_sha256=sha(notices), marker=approved)
    receipt["snapshots"][label] = record
    return record

try:
    if os.getenv("QPK_ARCHIVE"):
        receipt["archive_sha256"] = sha(Path(os.environ["QPK_ARCHIVE"]))
    with tempfile.TemporaryDirectory(prefix="qpk local ") as tmp:
        work = Path(tmp)
        home = work / "home"
        home.mkdir()
        quickpack_home = home / ".quickpack"
        quickpack_home.mkdir()
        env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", HOME=str(home), LC_ALL="C",
                   QUICKPACK_HOME=str(quickpack_home),
                   GIT_ALLOW_PROTOCOL="", GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
        for name, path in tools.items():
            digest = sha(path)
            supplied = os.getenv(name.upper() + "_SHA256")
            receipt["tools"][name] = dict(path=str(path), sha256=digest, expected_sha256=supplied)
            require(supplied is None or digest == supplied.lower(), name + " digest mismatch")
            version = " ".join(run(name + "-version", name, "--version")).strip()
            require(name in version.lower() and re.search(r"\d+\.\d+\.\d+", version),
                    "invalid version response from " + name)
            receipt["tools"][name]["version"] = version
        stdout, stderr = run("profile", "quickdevice", "probe", "--json", "--no-overlay", "--no-metal")
        profile = json.loads(stdout or stderr)
        require(isinstance(profile, dict) and profile, "empty device profile")
        (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
        receipt["profile_sha256"] = sha(out / "profile.json")

        src = work / "upstream"
        src.mkdir()
        (src / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
        (src / "data").write_text("original\n")
        manifest = work / "quickpack.yaml"
        manifest.write_text("""package:
  name: acceptance
  version: 0.1.0
kernels:
  fixture:
    source: path
    path: upstream
    endpoints: [cpu]
    build: "echo approved > marker"
    patches:
      - replace: data
        path: replacement
""")
        patch = work / "replacement"
        patch.write_text("first\n")
        lock = work / "quickpack.lock"
        pkg = work / ".quickpack/kernels/fixture"
        target = ("--endpoint", "cpu")
        run("default-deny", "qpk", "install", *target)
        first = snapshot("first", "first\n", False)
        (work / ".quickpack").rename(work / "cold-backup")
        miss = "".join(run("offline-miss", "qpk", "install", *target, "--offline", reject=True))
        require("fixture" in miss and re.search(r"sha256=[0-9a-f]{64}", miss),
                "offline miss lacks digest or dependency")
        require(not pkg.exists() and sha(lock) == first["lock_sha256"], "offline miss mutated state")
        run("cold-frozen", "qpk", "install", *target, "--frozen")
        require(snapshot("cold", "first\n", False) == first, "cold replay drift")
        hidden = work / "unavailable"
        src.rename(hidden)
        run("warm-frozen-offline", "qpk", "install", *target, "--frozen", "--offline")
        require(snapshot("warm", "first\n", False) == first, "warm replay drift")
        hidden.rename(src)
        patch.write_text("second\n")
        run("reject-drift", "qpk", "install", *target, "--frozen", reject=True)
        require(sha(lock) == first["lock_sha256"] and (pkg / "data").read_text() == "first\n",
                "frozen drift changed active state")
        run("approve-build", "qpk", "approve", "fixture", *target)
        run("approved-upgrade", "qpk", "update", *target, "--allow-builds")
        second = snapshot("second", "second\n", True)
        require(second["lock_sha256"] != first["lock_sha256"], "upgrade reused old lock")
        src.rename(hidden)
        failure = "".join(run("missing-source-upgrade", "qpk", "update", *target, reject=True))
        require("upstream" in failure or "FileNotFound" in failure or "CommandFailed" in failure,
                "upgrade failed for an unexpected reason")
        require(snapshot("preserved", "second\n", True) == second, "failed upgrade changed state")
        patch.unlink()
        run("rollback-without-inputs", "qpk", "rollback")
        require(sha(lock) == first["lock_sha256"], "rollback restored wrong lock")
        shutil.copyfile(out / "first/replacement", patch)
        require(snapshot("restored", "first\n", False) == first, "rollback mismatch")
        run("restored-offline", "qpk", "install", *target, "--offline", "--frozen")
        require((hidden / "data").read_text() == "original\n", "source mutated")
        for name, path in tools.items():
            require(sha(path) == receipt["tools"][name]["sha256"], name + " changed during run")
    receipt["status"] = "passed"
except BaseException as exc:
    receipt["error"] = str(exc)
    raise
finally:
    receipt["finished"] = now()
    receipt["transcript_sha256"] = sha(log)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(receipt["status"], out / "receipt.json")
PY
