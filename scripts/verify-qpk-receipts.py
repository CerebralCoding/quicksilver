"""Match native acceptance evidence to the exact archives before signing."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

hosts = {"darwin-arm64": ("darwin", "arm64"), "linux-arm64": ("linux", "aarch64"),
         "linux-x86_64": ("linux", "x86_64")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version(package):
    manifest = Path("packages", package, "quickpack.yaml")
    return next(line.split()[1] for line in manifest.read_text().splitlines()
                if line.startswith("  version: "))


def require(ok, field):
    if not ok:
        raise ValueError(field)


def verify(dist, evidence, target):
    system, machine = hosts[target]
    directory = evidence / ("acceptance-" + target)
    path = directory / "receipt.json"
    receipt = json.loads(path.read_text())
    require(receipt["schema"] == 1 and receipt["status"] == "passed", "acceptance")
    require((receipt["os"], receipt["arch"]) == (system, machine), "host")
    for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA"):
        require(receipt["ci"][key] == os.environ[key], key)
    require(receipt["ci"]["GITHUB_JOB"] == "stage", "job")
    for name, filename in (("profile", "profile.json"), ("transcript", "transcript.txt")):
        require(sha(directory / filename) == receipt[name + "_sha256"], name)
    profile = json.loads((directory / "profile.json").read_text())
    require(profile["schema_version"] == 1 and profile["provenance"]["arch"] == "host"
            and profile["os"] == ("macos" if system == "darwin" else system)
            and profile["arch"] == target.split("-")[1], "native profile")
    steps = {step["label"]: step["exit_code"] for step in receipt["steps"]}
    for label in ("qpk-version", "quickdevice-version", "profile", "cold-frozen",
                  "warm-frozen-offline", "approved-upgrade", "rollback-without-inputs",
                  "restored-offline"):
        require(steps[label] == 0, label)
    for label in ("offline-miss", "reject-drift", "missing-source-upgrade"):
        require(steps[label] > 0, label)
    states = receipt["snapshots"]
    require(states["first"] == states["warm"] == states["cold"] == states["restored"]
            and states["second"] == states["preserved"] != states["first"], "replay")
    versions = {"qpk": version("quickpack"), "quickdevice": version("quickdevice")}
    archive = dist / f"qpk-{versions['qpk']}-{target}.tar.gz"
    require(sha(archive) == receipt["archive_sha256"], "archive digest")
    with tarfile.open(archive, "r:gz") as bundle:
        require(sorted(bundle.getnames()) == sorted(versions), "archive members")
        for tool, expected in versions.items():
            entry = bundle.getmember(tool)
            require(entry.isfile() and entry.mode & 0o111, tool)
            record = receipt["tools"][tool]
            require(record["version"].split()[:2] == [tool, expected], tool + " version")
            with bundle.extractfile(entry) as stream:
                require(hashlib.sha256(stream.read()).hexdigest() == record["sha256"], tool + " digest")
    return {"archive_sha256": receipt["archive_sha256"], "receipt_sha256": sha(path),
            "profile_sha256": receipt["profile_sha256"]}


if __name__ == "__main__":
    try:
        dist, evidence = map(Path, sys.argv[1:3])
        targets = [sys.argv[3]] if len(sys.argv) == 4 else hosts
        print(json.dumps({t: verify(dist, evidence, t) for t in targets}, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError, tarfile.TarError, StopIteration) as error:
        sys.exit(f"Native evidence rejected: {error}")
