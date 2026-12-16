"""Challenge the release gate with mutations of an actual native receipt."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

archive, evidence = map(Path, sys.argv[1:])
receipt = json.loads((evidence / "receipt.json").read_text())
assert "archive_sha256" in receipt, "native receipt lacks archive digest"
target = evidence.name.removeprefix("acceptance-")
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    copy = root / evidence.name
    copy.mkdir()
    for name in ("profile.json", "transcript.txt"):
        (copy / name).write_bytes((evidence / name).read_bytes())
    path = copy / "receipt.json"

    def check(valid=False):
        result = subprocess.run([sys.executable, "scripts/verify-qpk-receipts.py",
                                 str(archive.parent), folder, target], capture_output=True, text=True)
        if result.returncode != (0 if valid else 1) or (not valid and "rejected" not in result.stderr):
            raise AssertionError(result.stderr or result.stdout)

    check()
    path.write_text(json.dumps(receipt))
    check(True)
    for keys in ("status", "archive_sha256", "os", "arch", "ci.GITHUB_SHA", "ci.GITHUB_RUN_ID",
                 "ci.GITHUB_RUN_ATTEMPT", "tools.qpk.sha256", "tools.quickdevice.version",
                 "transcript_sha256", "profile_sha256", "steps", "snapshots.restored"):
        altered = json.loads(json.dumps(receipt))
        obj = altered
        for field in keys.split(".")[:-1]:
            obj = obj[field]
        del obj[keys.split(".")[-1]]
        path.write_text(json.dumps(altered))
        check()
    receipt["archive_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt))
    check()
    print("Verified native receipt and rejected 15 missing or mismatched inputs")
