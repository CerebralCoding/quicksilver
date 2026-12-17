"""Require each weakened policy to fail in its named theorem, after a green baseline."""
from pathlib import Path
import subprocess
import re
import tempfile
import sys

source = (Path(__file__).parent / "QuicksilverProofs/Quickpack.lean").read_text()
cases = [
    ("untouched_pin", "slot ∈ selectedClosure", "True"),
    ("shared_pin", "slot ∉ retainedClosure", "True"),
    ("unknown_rejected", "observation == some true", "observation != some false"),
    ("first_wins", "candidate.score ≥ other.score", "candidate.score > other.score"),
    ("winner_sound", "if eligible candidate then", "if true then"),
    ("offline_plan", "else .refuse", "else .fetch"),
    ("frozen_preserves", "⟨decision, disk⟩", "⟨decision, some wanted⟩"),
    ("canonical_twice", "ids.mergeSort", "(0 :: ids).mergeSort"),
    ("release_exists", "if fits wanted v then some v", "if false then some v"),
    ("override_last", "if change.applies then change.choice else current", "current"),
    ("exact_source", "candidate.repo = wanted.repo", "True"),
    ("exact_source", "candidate.tag = wanted.tag", "True"),
    ("range_sound", "wanted.lower ≤ version", "True"),
    ("range_sound", "version < wanted.upper", "True"),
    ("sharing_exact", "left.pin = right.pin", "True"),
    ("sharing_exact", "left.version = right.version", "True"),

    ("offline_exact", "decide (disk = some wanted)", "true"),
    ("offline_exact", "decide (entry.1 ∈ cache)", "true"),
    ("patch_revokes", "decide (c.approval = some c.pin)", "true"),
    ("interrupted", "a.durable = true", "True"),
    ("switched", "a.candidate, r.active", "a.candidate, a.candidate"),
    ("stale_after_rollback", "⟨r.epoch + 1, r.backup", "⟨0, r.backup"),
    ("protected_survive", "r.active :: r.backup ::", "r.active ::"),
    ("protected_survive", "(pins ++ leases)", "pins"),
    ("frozen_invalid", "decide (disk = some wanted) then .fetch else .refuse", "true then .fetch else .refuse"),
    ("highest_compatible", "chosen ≥ v", "True"),
    ("override_miss", "else current", "else change.choice"),
    ("rejected_keeps_roots", "(reject : allowed bad = false)", "(reject : True)"),
]

covered = {theorem for theorem, _, _ in cases}
declared = set(re.findall(r"^theorem (\S+) ", source, re.M))
uncovered = sorted(declared - covered)
if uncovered:
    sys.exit(f"Uncovered theorem: {', '.join(uncovered)}")

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "Mutant.lean"

    def check(code):
        path.write_text(code)
        return subprocess.run([sys.argv[1], "env", "lean", str(path)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    baseline = check(source)
    if baseline.returncode:
        sys.exit(baseline.stdout)
    for theorem, old, new in cases:
        if old not in source:
            sys.exit(f"Missing mutation site: {old}")
        mutated = source.replace(old, new, 1)
        lines = mutated.splitlines()
        start = next(i for i, s in enumerate(lines, 1) if s.startswith("theorem " + theorem + " "))
        end = next(i for i, s in enumerate(lines, 1)
                   if i > start and s.startswith(("theorem ", "structure ", "end ", "def ")))
        result = check(mutated)
        err = re.search(r"Mutant\.lean:(\d+):\d+: error", result.stdout)
        if result.returncode != 1 or not err or not start <= int(err[1]) < end:
            sys.exit(f"Expected rejection by {theorem} for {old}\n{result.stdout}")
        print(f"Rejected by {theorem}: {old} -> {new}")
