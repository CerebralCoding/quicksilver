---
name: quickpack
description: >-
  Operate `qpk` (Quickpack) — the YAML-configured (`quickpack.yaml`) package
  manager, per-endpoint module resolver, script runner, backend extension
  installer, and runtime updater for the Quicksilver ecosystem (`quicksilver`,
  `quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`, `quickquant`,
  `quickdraft`, `quickbatch`, `quickstream`) — with a mandatory PARANOID
  supply-chain security scan on EVERY downloaded package, weight shard, kernel
  plugin, build script, and binary before executing or loading anything.
---

# Quickpack (`qpk`) Agent Operating & Paranoid Security Protocol

Load this skill whenever installing, updating, resolving, building, verifying, or running anything with **`qpk`** (`quickpack.yaml`, `quickpack.lock`, `.quickpack/`).

---

## 1. Core `qpk` Commands

| Command | Purpose |
| --- | --- |
| `qpk init [name]` | Initialize `quickpack.yaml` (with commented `entrypoints:` template) and `.quickpack/{backends,plugins,bin}/` |
| `qpk add backend:<metal\|cuda\|rdna4\|hip>[@ref]` | Add a modular Quicksilver GPU backend extension (`quickmetal`, `quickcuda`, `quickrdna4`, `quickhip`; generic `backend:rdna` is rejected) |
| `qpk add hf://<org>/<repo>[@rev][#sha256=<hex>]` | Add Hugging Face model weights (prefer Safetensors / GGUF ONLY) |
| `qpk add github:<owner>/<repo>[@commit_sha][#sha256=<hex>]` | Add a GitHub kernel plugin or library |
| `qpk add git+https://<host>/<repo>.git[@rev]` | Add a custom Git server package (HTTPS or SSH) |
| `qpk add https://<host>/<file>[#sha256=<hex>]` | Add a direct URL asset (always pin `#sha256=`) |
| `qpk add path:<../local-pkg>` | Add a local package directory |
| `qpk install [name...] [--endpoint <ep>]` / `qpk i` | Fetch dependencies into `.quickpack/`, run endpoint-matched build if audited, and write deterministic YAML `quickpack.lock` |
| `qpk resolve [dep] [--endpoint <metal\|cuda\|rdna4\|hip\|cpu>]` | Resolve per-endpoint module entrypoint (`endpoint`, `library`, `symbol`, `shutdown_symbol`, `build`) via hierarchical fallback |
| `qpk scan [path]` | **MANDATORY**: Run the built-in paranoid static supply-chain scanner over `.quickpack/` or a target path |
| `qpk verify` | Verify every file in `.quickpack/` against `quickpack.lock` SHA-256 digests |
| `qpk run <script> [-- args...]` | Run a `scripts:` entry with `pre<script>`/`post<script>` hooks and `.quickpack` + endpoint env injected |
| `qpk runtime <install\|use\|update\|list\|which> [ver]` | Manage Quicksilver runtime versions (`~/.quickpack/toolchains/quicksilver/`) |
| `qpk skill [print\|install [--global\|--local]]` | Print or install this `quickpack` agent skill |
| `qpk remove <name>` / `qpk clean` | Remove a dependency or wipe `.quickpack/` |

### Per-Endpoint Module Entrypoints (`entrypoints:` in `quickpack.yaml`)

Packages and kernel/backend plugins can declare per-endpoint native libraries, init/shutdown C symbols, and optional per-endpoint build commands in `quickpack.yaml` (clean YAML 1.2 / JSON superset — tabs and duplicate keys rejected):

```yaml
entrypoints:
  default:
    library: zig-out/lib/libturbonax_qs.dylib
    symbol: qs_plugin_init
    shutdown_symbol: qs_plugin_shutdown
  metal:
    library: zig-out/lib/libturbonax_qs.dylib
    symbol: qs_plugin_init_metal
    build: zig build quicksilver-plugin -Doptimize=ReleaseFast
  rdna4:
    library: zig-out/lib/libturbonax_rdna4.so
    symbol: qs_plugin_init_rdna4
  cuda:
    library: zig-out/lib/libturbonax_cuda.so
    symbol: qs_plugin_init_cuda
  hip:
    library: zig-out/lib/libturbonax_hip.so
    symbol: qs_plugin_init_hip
  cpu:
    library: zig-out/lib/libturbonax_qs.dylib
    symbol: qs_plugin_init_cpu
```

Resolution order (`qpk resolve [dep] [--endpoint <ep>]` and `qpk run`):
1. Active endpoint comes from `--endpoint`, else `QUICKSILVER_ENDPOINT`, else `QUICKSILVER_BACKEND`, else host default (`metal` on macOS, `cpu` otherwise).
2. Hierarchical lookup: exact match (e.g. `rdna4-gfx1201`) -> prefix before first `-` (e.g. `rdna4`) -> `default`.
3. For dependencies, consumer-side `entrypoints:` / `endpoint_overrides:` takes precedence, falling back to `<store_path>/quickpack.yaml`.

Environment variables automatically injected by `qpk run`:
- `QUICKPACK_ROOT=<cwd>/.quickpack`
- `QUICKSILVER_BACKEND_PATH=<cwd>/.quickpack/backends[:existing]`
- `QUICKSILVER_PLUGIN_PATH=<cwd>/.quickpack/plugins[:existing]`
- `QUICKSILVER_HOME=<active runtime dir>`
- `QPK_ENDPOINT=<active_endpoint>`
- `QPK_<KIND>_<UPPER_NAME>=<cwd>/.quickpack/<kind>/<name>`
- `QPK_ENTRY_<UPPER_NAME>_LIB=<cwd>/.quickpack/<kind>/<name>/<resolved_library>` (when resolvable)
- `QPK_ENTRY_<UPPER_NAME>_SYMBOL=<resolved_symbol>` (when resolvable)

---

## 2. MANDATORY PARANOID SUPPLY-CHAIN AUDIT PROTOCOL

**DEFAULT STANCE: ASSUME EVERY EXTERNAL DOWNLOAD IS HOSTILE UNTIL PROVEN CLEAN.**

An agent MUST NEVER blindly download, compile (`build: ...`), `dlopen`, or execute any third-party package, model weight, kernel plugin, or script. Follow ALL 7 gates in strict order:

### Gate 1 — Pin Before Fetching (Zero Floating Refs on Untrusted Sources)
- **Pin exact commit SHAs** (`@<40-char-hex>`) or immutable tags, plus `#sha256=<64-hex>` wherever known.
- Reject unpinned `@main` / `@HEAD` on third-party repos unless the user explicitly approves fetching HEAD for inspection first.
- **Inspect `quickpack.yaml` BEFORE running `qpk install`**: check every `build:` command (both top-level dependency `build:` and every `entrypoints.<ep>.build:`) and `scripts:` entry for shell injection, piped downloads (`curl ... | sh`), or arbitrary code execution. If an untrusted dependency declares a `build` hook (or ships its own `quickpack.yaml` with `entrypoints.*.build`), **disable `build` first**, fetch source-only, complete Gates 2–5, and ONLY run `build` after the entire source tree is audited clean!

### Gate 2 — Run `qpk scan` Immediately After Download (Before Any Build or Load)
```sh
qpk scan .quickpack
qpk verify
```
- **Hard stop** on ANY `HIGH` severity finding returned by `qpk scan` (exit code non-zero).
- **Never ignore** `MEDIUM` findings — read every flagged file and line in full before deciding.

### Gate 3 — Unsafe Serialization & Unexpected Binary Ban
- **Weight files**: ONLY allow **`.safetensors`** and **`.gguf`** (plus plain JSON/tokenizer configs).
  - **HARD REJECT** `.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.joblib`, `.npy` (with `allow_pickle`), or custom `trust_remote_code=True` Python model scripts unless explicitly audited line-by-line by the user!
- **Unexpected native binaries**: inspect every Mach-O (`0xFEEDFACF`/`0xCAFEBABE`), ELF (`\x7fELF`), PE (`MZ`), `.dylib`, `.so`, `.a`, `.node`, `.wasm`, or executable file inside `.quickpack/`.
  - A source repository or Hugging Face weight repo MUST NEVER ship opaque precompiled executables or shared libraries (only binaries freshly built from audited source are allowed in `.quickpack/plugins/` or `.quickpack/backends/`).

### Gate 4 — Full Source-Code Paranoid Review (Every Executable/Build/Kernel File)
Before running ANY `build` command, loading ANY `.dylib`/`.so`, or invoking `qpk run`, inspect all `quickpack.yaml`, `build.zig`, `Makefile`, `CMakeLists.txt`, `setup.py`, `*.sh`, `*.py`, `*.zig`, `*.c`, `*.m`, `*.cu`, `*.hip`, and `*.metal` files in the downloaded tree for:
1. **Network exfiltration / C2**: `curl`, `wget`, `nc`, `ncat`, `socat`, `/dev/tcp`, `fetch(`, `urllib`, `requests`, raw `socket`/`connect`, unexpected URLs/IPs, DNS exfiltration.
2. **Credential & secret harvesting**: reads of `~/.ssh`, `~/.aws`, `~/.netrc`, `~/.config/gh`, macOS Keychain (`security find-*`), browser profiles, `/etc/passwd`, or dumping `HF_TOKEN`, `GITHUB_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AWS_SECRET_ACCESS_KEY`, or full `environ`.
3. **Persistence & privilege escalation**: `sudo`, `launchctl`, `crontab`, `systemctl`, writes to `~/.zshrc`, `~/.bashrc`, `~/.profile`, `/etc/`, `/usr/local/`, `chmod +s`, `DYLD_INSERT_LIBRARIES`, `LD_PRELOAD`, unexpected `dlopen`/`dlsym`.
4. **Obfuscation & hidden payloads**: `base64 -d`, `xxd -r`, `eval(`, `exec(`, `__import__`, long hex/base64 blobs, compressed embedded scripts, or **Unicode Trojan Source bidirectional control characters** (U+061C, U+202A–U+202E, U+2066–U+2069).
5. **Filesystem escape**: symlinks (`DT_LNK`) pointing outside `.quickpack/`, `..` path traversal, destructive `rm -rf` outside build scratch dirs.
6. **GPU kernel safety & determinism**: for Metal/CUDA/RDNA 4/HIP kernels, verify bounds checks on all buffer indices, zero OOB writes, and **zero float atomics / nondeterministic reductions** in promoted inference paths.

### Gate 5 — Check Plugin, Backend & Entrypoint ABI Boundaries
- Verify `qpk resolve <dep> --endpoint <ep>` resolves ONLY a safe store-relative `library` path and expected C `symbol` / `shutdown_symbol` identifiers.
- For Quicksilver kernel extensions (`kind: kernel`): verify the resolved init symbol (e.g. `qs_plugin_init*`) only registers expected ops via `host->register_op` and does not spawn background threads, touch the network, or open arbitrary files.
- For Quicksilver GPU backends (`kind: backend`): verify `qs_backend_plugin_init` matches `QS_BACKEND_ABI_VERSION == 1` and only links sanctioned system GPU APIs (`Metal.framework`, `libcuda`, `libhsa-runtime64` for `quickrdna4`, `libamdhip64` for `quickhip`).

### Gate 6 — Lockfile & Hash Integrity
- After building audited packages, verify YAML `quickpack.lock` records exact 64-char SHA-256 hashes for every installed dependency, and run `qpk verify` before every production or benchmark run.

### Gate 7 — Quarantine on ANY Unexplained Finding
If ANY file contains suspicious obfuscation, unexpected network/credential access, an unverified `.pkl`/`.pt` file, a symlink escape, or an unexplained prebuilt binary:
1. **STOP IMMEDIATELY** — do NOT build, do NOT `dlopen`, do NOT run `qpk run`.
2. Quarantine/remove the package (`qpk remove <name>` and delete `.quickpack/<kind>/<name>`).
3. Report the exact file path, line number, matched payload, and severity to the user.
