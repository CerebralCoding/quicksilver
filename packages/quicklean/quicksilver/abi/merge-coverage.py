#!/usr/bin/env python3
"""Combine compiler-AST outputs from clanglean and ziglean into docs/MLX-COVERAGE.tsv.

Zero regex over C or Zig sources: all C/Zig declarations, signatures, and call sites
come from clanglean and ziglean AST JSONL/TSV outputs. Python bindings tests are
parsed via stdlib `ast`.
"""
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys


def tree_sha256(root: Path, glob_pat: str) -> str:
    h = hashlib.sha256()
    for p in sorted(root.glob(glob_pat)):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            fh = hashlib.sha256(p.read_bytes()).hexdigest()
            h.update(rel.encode() + b"\x00" + fh.encode() + b"\n")
    return h.hexdigest()


def verify_pin(pin: dict, checkout: Path, label: str) -> None:
    sub = checkout / pin["subdir"]
    if not sub.is_dir():
        sys.exit(f"Missing pinned {label} directory: {sub}")
    got = tree_sha256(sub, pin["glob"])
    if got != pin["tree_sha256"]:
        sys.exit(
            f"Pinned {label} digest mismatch: expected {pin['tree_sha256']}, got {got}"
        )


def write_parity_generated_inc(c_sigs: dict, exports: set, out_path: Path) -> None:
    """Emit generated.inc for scripts/abi/parity.c from AST-extracted signatures."""
    calls = []
    for name in sorted(exports):
        sig = c_sigs.get(name, "")
        if not sig.startswith("int (mlx_array *, const mlx_array, ") or not sig.endswith(
            "const mlx_stream)"
        ):
            continue
        if name in {"mlx_matmul", "mlx_take"}:
            continue
        mid = sig.removeprefix("int (mlx_array *, const mlx_array, ").removesuffix(
            "const mlx_stream)"
        )
        inputs = {
            "": "x",
            "const mlx_array, ": "x,b",
            "int, bool, ": "x,1,true",
            "bool, ": "x,true",
            "int, ": "x,1",
        }.get(mid)
        if name in {
            "mlx_left_shift",
            "mlx_right_shift",
            "mlx_bitwise_xor",
            "mlx_bitwise_and",
        }:
            inputs = "i,j"
        if inputs and name not in {
            "mlx_expand_dims",
            "mlx_repeat_axis",
            "mlx_topk",
            "mlx_argpartition_axis",
        }:
            calls.append(f'RUN("{name}",{name}(&y,{inputs},s));')
    out_path.write_text("\n".join(calls) + "\n", encoding="utf-8")


def scan_python_binding_tests(repo_root: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = defaultdict(set)
    py_dir = repo_root / "bindings" / "python" / "tests"
    if not py_dir.is_dir():
        return found
    for path in sorted(py_dir.glob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    if isinstance(child, ast.Call):
                        fn = child.func
                        name = None
                        if isinstance(fn, ast.Name):
                            name = fn.id
                        elif isinstance(fn, ast.Attribute):
                            name = fn.attr
                        if name and name.startswith("mlx_"):
                            found[name].add(f"{rel}:{node.name}")
    return found


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "--verify-pins":
        pins = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        verify_pin(pins["mlx_c"], Path(sys.argv[3]), "mlx-c")
        verify_pin(pins["qwen4_hint8"], Path(sys.argv[4]), "qwen4_hint8")
        return

    if cmd == "--gen-parity-inc":
        c_sigs = {}
        for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sym, sig = line.split("\t", 1)
            c_sigs[sym] = sig
        exports = set(
            line.strip()
            for line in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        write_parity_generated_inc(c_sigs, exports, Path(sys.argv[4]))
        return

    if cmd != "--merge":
        sys.exit(f"Unknown mode: {cmd}")

    repo_root = Path(sys.argv[2]).resolve()
    pins = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    scope_path = Path(sys.argv[4])
    c_abi_tsv = Path(sys.argv[5])
    zig_abi_jsonl = Path(sys.argv[6])
    exports_txt = Path(sys.argv[7])
    qwen_calls_jsonl = Path(sys.argv[8])
    zig_test_calls_jsonl = Path(sys.argv[9])
    c_test_calls_jsonl = Path(sys.argv[10])
    audit_log_path = Path(sys.argv[11]) if sys.argv[11] else None
    out_path = Path(sys.argv[12])

    # 1. Load scope policy decisions (fail-closed if any symbol lacks scope).
    scopes: dict[str, str] = {}
    for idx, line in enumerate(scope_path.read_text(encoding="utf-8").splitlines()):
        if idx == 0:
            continue
        if not line.strip():
            continue
        sym, scope = line.split("\t", 1)
        if sym in scopes:
            sys.exit(f"Duplicate scope entry for {sym}")
        scopes[sym] = scope

    # 2. Load clanglean C header declarations.
    c_sigs: dict[str, str] = {}
    for line in c_abi_tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sym, sig = line.split("\t", 1)
        c_sigs[sym] = sig

    # 3. Load ziglean mlx.zig function signatures & exports.zig allowlist.
    zig_fns: dict[str, dict] = {}
    for line in zig_abi_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        zig_fns[rec["name"]] = rec

    exports = set(
        line.strip()
        for line in exports_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    aliases: dict[str, str] = pins["export_aliases"]
    extensions = set(pins["extensions"])

    # 4. Load qwen4_hint8 consumer call sites (ziglean AST).
    qwen_prefix = pins["qwen4_hint8"]["subdir"].rstrip("/") + "/"
    qwen_usage: dict[str, set[str]] = defaultdict(set)
    for line in qwen_calls_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rel = rec["file"]
        if qwen_prefix in rel:
            rel = rel.split(qwen_prefix, 1)[1]
        for sym in rec["calls"]:
            qwen_usage[sym].add(rel)

    # 5. Load test call sites (ziglean AST + clanglean AST + Python AST).
    tests_by_sym: dict[str, set[str]] = defaultdict(set)
    device_parity_syms: set[str] = set()
    headless_parity_syms: set[str] = set()

    for line in zig_test_calls_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["kind"] != "test":
            continue
        label = f"{rec['file']}:{rec['name']}"
        for sym in rec["calls"]:
            tests_by_sym[sym].add(label)

    for line in c_test_calls_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cfile = rec["file"]
        label = f"{cfile}:{rec['fn']}"
        for sym in rec["calls"]:
            tests_by_sym[sym].add(label)
            if cfile in {"scripts/abi/parity.c", "scripts/math-order.c"}:
                device_parity_syms.add(sym)

    for sym, labels in scan_python_binding_tests(repo_root).items():
        tests_by_sym[sym].update(labels)

    # 6. Load audited Lean match status if audit.log is provided.
    abi_proved: set[str] = set()
    paired_proved: set[str] = set()
    if audit_log_path and audit_log_path.is_file():
        for line in audit_log_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[0] == "QUICKLEAN_PAIRED":
                sym, level = parts[1], parts[2]
                if level == "abi":
                    abi_proved.add(sym)
                elif level == "paired-proof":
                    paired_proved.add(sym)

    all_symbols = sorted(set(c_sigs.keys()) | extensions)
    missing_scopes = [s for s in all_symbols if s not in scopes]
    if missing_scopes:
        sys.exit(
            "Fail-closed: missing scope.tsv entries for: "
            + ", ".join(missing_scopes[:20])
        )

    lines = [
        "\t".join(
            [
                "symbol",
                "scope",
                "mlx_c_signature",
                "quicksilver_export",
                "zig_signature",
                "used_by_qwen4_hint8",
                "tests",
                "parity_kind",
                "match",
            ]
        )
    ]

    for sym in all_symbols:
        c_sig = c_sigs.get(sym, "-")
        impl_name = aliases.get(sym, sym)
        zig_rec = zig_fns.get(impl_name)

        if sym in exports or sym in extensions:
            if zig_rec is None or zig_rec.get("callconv") != "c":
                sys.exit(
                    f"Exported symbol {sym} (impl {impl_name}) missing callconv(.c) in mlx.zig"
                )
            qs_export = "native"
            zig_sig = zig_rec["sig"]
        elif zig_rec is not None:
            qs_export = "fallback"
            zig_sig = zig_rec["sig"]
        else:
            qs_export = "missing"
            zig_sig = "-"

        qwen_files = ",".join(sorted(qwen_usage.get(sym, ()))) or "-"
        test_list = ",".join(sorted(tests_by_sym.get(sym, ()))) or "-"

        if sym in headless_parity_syms:
            parity = "headless"
        elif sym in device_parity_syms:
            parity = "device"
        else:
            parity = "none"

        if sym in abi_proved and sym in paired_proved:
            match = "paired-proof"
        elif sym in abi_proved and parity in {"headless", "device"}:
            match = "abi+test"
        elif sym in abi_proved:
            match = "abi-only"
        else:
            match = "none"

        lines.append(
            "\t".join(
                [
                    sym,
                    scopes[sym],
                    c_sig,
                    qs_export,
                    zig_sig,
                    qwen_files,
                    test_list,
                    parity,
                    match,
                ]
            )
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
