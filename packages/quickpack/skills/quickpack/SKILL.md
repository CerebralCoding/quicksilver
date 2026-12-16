---
name: quickpack
description: >-
  Operate `qpk` (Quickpack) — the YAML-configured (`quickpack.yaml`) package
  manager, per-endpoint module resolver, script runner, backend extension
  installer, and runtime updater for the Quicksilver ecosystem (`quicksilver`,
  `quickmetal`, `quickcuda`, `quickquant`,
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
| `qpk add backend:<metal\|cuda>[@ref\|^range]` | Add a modular Quicksilver GPU backend extension (`quickmetal`, `quickcuda`; generic `backend:rdna` is rejected) |
| `qpk add hf://<org>/<repo>[//subdir][@rev][#sha256=<hex>]` | Add Hugging Face model weights (prefer Safetensors / GGUF ONLY) |
| `qpk add github:<owner>/<repo>[//subdir][@ref\|^range] [--subdir <p>] [--version <r>]` | Add a GitHub kernel plugin, backend, or monorepo subdir (supports SemVer ranges & sparse-checkout) |
| `qpk add git:https://<host>/<repo>.git[//subdir][@ref\|^range]` | Add a custom Git server package (also accepts `git+https://` / `git+ssh://`) |
| `qpk add https://<host>/<file>[//subdir][#sha256=<hex>]` | Add a direct URL asset or archive/tarball subdir (always pin `#sha256=`) |
| `qpk add path:<../local-pkg>[//subdir]` | Add a local package directory or monorepo subdir |
| `qpk approve <name> [--endpoint <ep>] [--recipe <path>]` | Review and record a local permit for that package's exact build inputs (stages inputs, runs no build) |
| `qpk install [name\|spec...] [--endpoint <ep>]` / `qpk i` | Fetch dependencies into `.quickpack/` (honoring pinned `quickpack.lock`, sparse-checkout + paranoid scan on subdirs), **deny builds by default** unless `--allow-builds` runs approved builds (`--no-build` skips), and write deterministic YAML `quickpack.lock` |
| `qpk update [name...] [--endpoint <ep>]` | Re-resolve highest satisfying SemVer tag within manifest range (like `npm update`), run paranoid scan, and refresh `quickpack.lock` (or `qpk update quicksilver` for runtime) |
| `qpk list` / `qpk ls` / `qpk status` | List entrypoints, dependencies (including `subdir`, SemVer `version` range, and locked version/commit), and scripts |
| `qpk resolve [dep] [--endpoint <metal\|cuda\|cpu>]` | Resolve per-endpoint module entrypoint (`endpoint`, `library`, `symbol`, `shutdown_symbol`, `build`) via hierarchical fallback |
| `qpk scan [path]` | **MANDATORY**: Run the built-in paranoid static supply-chain scanner over `.quickpack/` or a target path |
| `qpk verify` | Verify every file in `.quickpack/` against `quickpack.lock` SHA-256 digests |
| `qpk run <script> [-- args...]` | Run a `scripts:` entry with `pre<script>`/`post<script>` hooks and `.quickpack` + endpoint env injected |
| `qpk runtime <install\|use\|update\|list\|which> [ver]` | Manage Quicksilver runtime versions (`~/.quickpack/toolchains/quicksilver/`) |
| `qpk skill [print\|install [--global\|--local]]` | Print or install this `quickpack` agent skill |
| `qpk remove <name>` / `qpk clean` | Remove a dependency or wipe `.quickpack/` |

### Monorepo Subpaths (`//subdir` / `subdir:`) & npm-Like SemVer Ranges (`version:`)

`qpk` supports first-class monorepo package extraction and npm-style SemVer 2.0 version ranges across `qpk add`, `qpk install`, `qpk update`, `qpk list`/`qpk status`, `quickpack.yaml`, and `quickpack.lock`:

- **Monorepo `//` shorthand & `--subdir` / `subdir:`**:
  - `qpk add github:quicksilver-ai/quicksilver//packages/backends/quickmetal@^0.2.0`
  - `qpk add github:davidtai/plugins//plugins/qwen4_hint8@feat/quicksilver-metal`
  - `qpk add git:https://host/org/repo.git//sub/pkg@v1.0`
  - `qpk add https://releases.example/monorepo.tar.gz//packages/pkg#sha256=<hex>`
  - Or pass explicit `--subdir <path>` and `--version <range>` flags to `qpk add`.
  - Strict traversal guard rejects `..`, leading `/`, `\`, NUL/control bytes, `:`, `.` escapes, and `.git` paths.
  - Git sources use blobless cone sparse-checkout (`--filter=blob:none --no-checkout` + `git sparse-checkout`, falling back to shallow clone), verify `realpath` containment with zero escaping symlinks, run the **paranoid security scanner** on `<staging>/<subdir>`, compute deterministic SHA-256 over `<staging>/<subdir>`, and install ONLY that subdir into `.quickpack/<kind>/<name>/`.
- **npm-like SemVer 2.0 Ranges**:
  - Exact (`1.2.3`, `=1.2.3`), Caret (`^1.2.3`, `^0.2.3`, `^0.0.3`), Tilde (`~1.2.3`, `~1.2`), Comparators & AND/OR (`>=1.0.0 <2.0.0`, `^1.2.0 || ^2.0.0`), Hyphen (`1.2.3 - 2.3.4`), Wildcards (`*`, `1.x`, `1.2.x`, `1.*`), and npm prerelease tuple matching (`^1.2.3-beta.2`).
  - Queries `git ls-remote --tags` and matches both root tags (`v1.2.3`, `1.2.3`) and monorepo package-scoped tags (`<pkg>@1.2.3`, `<pkg>-v1.2.3`, `<pkg>/v1.2.3`), deterministically selecting the highest satisfying tag and locking `version` + `commit` + `subdir` + `sha256` in `quickpack.lock`.
  - `qpk install` honors already-locked `quickpack.lock` commits when still within the manifest range; `qpk update [pkg]` re-resolves the highest satisfying tag within range and refreshes `quickpack.lock` after paranoid scanning.
- **Recursive Transitive Dependency Resolution**:
  - After installing each package into `.quickpack/<kind>/<name>/`, `qpk` inspects `<installed_dir>/quickpack.yaml` and recursively resolves & installs transitive dependencies (`backends`, `weights`, `kernels`, `models`, `libs`, `assets`) with the same paranoid security scan, containment checks, and SemVer range resolution.
  - Handles cycles cleanly without infinite recursion and verifies diamond dependencies satisfy all requesters' SemVer ranges (returning `DependencyVersionConflict` naming both requesters and ranges on conflict).
  - Records `transitive: true` and `required_by: [...]` deterministically in `quickpack.lock` so `qpk list` / `qpk status` displays the dependency tree and `qpk verify` verifies every direct and transitive package bit-for-bit.
- **Package Adapter Layer (`adapter:` / `endpoints:` / `qpk adapt`)**:
  - Pull in, adapt, build, and expose non-Quicksilver upstream repos (Cargo/Rust, CMake/C/C++/HIP/CUDA, Zig `build.zig`/`build.zig.zon`, Make, HuggingFace models, or raw C-ABI libs) without forking upstream repos.
  - Supports inline `adapter:` maps (fields: `kind`, `language`, `build`, `library`, `symbol`, `shutdown_symbol`, `include`, `header`, `shim`, `env:`, `entrypoints:`, `extra_deps:`) or external recipe files (`adapter: recipes/adapters/mlx-serve-primitives.yaml`), plus `endpoints: [cuda, hip]` filtering so platform-specific external deps are skipped cleanly on non-matching endpoints.
  - Synthesizes `.quickpack-adapted.yaml` (read automatically by `qpk resolve`, `qpk list`, `qpk run`, `qpk verify`, and transitive resolution) and records `adapter:` in `quickpack.lock`.
  - Use `qpk adapt <dir> [--write]` to inspect and emit a synthesized `quickpack.yaml` for any upstream repository.
  - Paranoid scanner (`qpk scan` & install gate) flags hostile Cargo `build.rs` (network/shell/env exfil), `CMakeLists.txt` (`file(DOWNLOAD)` / `execute_process` with curl/wget/sh), and `Makefile` (`curl`/`wget`/`bash -c`) BEFORE any adapter `build:` executes.
- **Mandatory License Compliance & Automated Attribution (`licenses:` / `qpk licenses` / `qpk notices` / `qpk publish`)**:
  - Runs unconditionally on **ALL** packages (native Quicksilver, adapted third-party, monorepo subdirs, direct, and transitive) during `qpk install`, `qpk add`, `qpk update`, `qpk adapt`, `qpk scan`, and `qpk publish`.
  - Simple top-level `licenses:` config in `quickpack.yaml` (alias `license_policy:`): `allow: [...]`, `deny: [...]`, `check: true | false` (default `true`; default allowlist = permissive SPDX licenses; `check: false` or `allow: ["*"]` disables blocking while STILL detecting SPDX, recording `license:` in `quickpack.lock`, preserving `LICENSE`/`NOTICE`, and generating attribution).
  - Detects SPDX from `package.license`, `LICENSE*`/`COPYING*`/`UNLICENSE*` fingerprinting, `Cargo.toml`/`package.json`/`pyproject.toml`, AND per-file `SPDX-License-Identifier:` source headers (catches GPL-infected files inside an otherwise MIT repo!).
  - Automatically preserves monorepo root `LICENSE` & `NOTICE` files when extracting subdirs, records `license:` in `quickpack.lock`, generates deterministic `THIRD_PARTY_NOTICES.md` (`qpk notices --write` / `qpk licenses --write-notices`), and runs fail-closed security + license + notices checks before creating annotated SemVer tags in `qpk publish` (`<pkg>@<ver>` in monorepo subdirs, `v<ver>` at repo root; dry-run by default; never auto-pushes).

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
  cuda:
    library: zig-out/lib/libturbonax_cuda.so
    symbol: qs_plugin_init_cuda
  cpu:
    library: zig-out/lib/libturbonax_qs.dylib
    symbol: qs_plugin_init_cpu
```

Resolution order (`qpk resolve [dep] [--endpoint <ep>]` and `qpk run`):
1. Active endpoint comes from `--endpoint`, else `QUICKSILVER_ENDPOINT`, else `QUICKSILVER_BACKEND`, else host default (`metal` on macOS, `cpu` otherwise).
2. Hierarchical lookup: exact match (e.g. `cuda-sm86`) -> prefix before first `-` (e.g. `cuda`) -> `default`.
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
- `QPK_DEVICE=<active_device>` (when set via `--device`, `QPK_DEVICE`, or `quickdevice.yaml`)
- Recipe `env:` variables and `QPK_SETTING_<UPPER_KEY>=<val>` from matched external device recipes

### External Device Recipes & Safe Dependency Patching

Keep hardware-specific tuning, dependency overrides, and patches **outside** the repo's base `quickpack.yaml` using external recipe files (e.g. `recipes/m5-ultra-512.yaml`):

```sh
qpk recipe inspect recipes/m5-ultra-512.yaml --device quickdevice.yaml
qpk recipe apply recipes/m5-ultra-512.yaml --device quickdevice.yaml
qpk install --recipe recipes/m5-ultra-512.yaml --device quickdevice.yaml
qpk run --recipe recipes/m5-ultra-512.yaml --device quickdevice.yaml bench
qpk verify --recipe recipes/m5-ultra-512.yaml
```

- **Device capability matching (`quickdevice.yaml`)**: `--device <path/to/quickdevice.yaml>` (or auto-loaded `./quickdevice.yaml` / `~/.quickdevice/device.yaml`, or `--device <name>`) evaluates recipe `target:` predicates: `device_id` / `chip` / `devices` (glob `*`), `vendor`, `arch`, `os`, `endpoint` / `endpoints` / `endpoints_any`, `gpu_family` (glob `*`), `min_vram_gb` (`min_memory_gib`), `max_vram_gb`, `min_gpu_cores`, `unified_memory`, `features` / `required_features`, and `tags` / `required_tags`. Non-matching recipes are skipped cleanly; ordered recipes (`QPK_RECIPES` + repeatable `--recipe`) merge deterministically (later wins) without modifying `quickpack.yaml`.
- **Safe dependency patching (`patches:`)**: Supports pure-Zig unified diff `.patch` files (strict context matching, create/modify/delete, zero shell invocation) and file overlays (`{ replace: target/file.c, path: patches/file.c }`). Fail-closed security invariants:
  1. Rejects path traversal (`..`, leading `/`, `.git/`, symlink escape via `lstat`/`realpath`).
  2. Runs the paranoid security scanner on every `.patch` / overlay file **before** applying.
  3. Re-runs the paranoid security scanner AND fail-closed license compliance check on the **post-patch** dependency tree **after** applying.
  4. Computes the post-patch SHA-256 and locks `recipe:` + every patch's `{ path, sha256 }` in `quickpack.lock` so `qpk verify` catches tampered patches or modified files bit-for-bit.

---

## 2. MANDATORY PARANOID SUPPLY-CHAIN AUDIT PROTOCOL

**DEFAULT STANCE: ASSUME EVERY EXTERNAL DOWNLOAD IS HOSTILE UNTIL PROVEN CLEAN.**

An agent MUST NEVER blindly download, compile (`build: ...`), `dlopen`, or execute any third-party package, model weight, kernel plugin, or script. Follow ALL 7 gates in strict order:

### Gate 1 — Pin Before Fetching (Zero Floating Refs on Untrusted Sources)
- **Pin exact commit SHAs** (`@<40-char-hex>`) or immutable tags, plus `#sha256=<64-hex>` wherever known (e.g. `qpk add github:davidtai/turbonax@9392872688c4f6f79f021165c8f8227e6983b8bc`).
- Reject unpinned `@main` / `@HEAD` on third-party repos unless the user explicitly approves fetching HEAD for inspection first.
- **Inspect `quickpack.yaml` BEFORE running `qpk install`**: check every `build:` command (both top-level dependency `build:` and every `entrypoints.<ep>.build:`) and `scripts:` entry for shell injection, piped downloads (`curl ... | sh`), or arbitrary code execution.
- **Builds are denied by default**: `qpk install` and `qpk update` stage sources and skip all build commands unless `--allow-builds` is passed. Fetch source-only, complete Gates 2–5, then run `qpk approve <slot>` with the same `--endpoint`, `--device` and `--recipe` inputs to grant a local permit (it stages inputs and runs no build). Only then run `qpk install --allow-builds` with the same target and recipes. Direct and transitive packages each require their own permit; any change to the build command, source, patch, prepared files or `PATH` requires fresh approval. A recipe or downloaded lockfile cannot grant permission.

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
- For Quicksilver GPU backends (`kind: backend`): verify `qs_backend_plugin_init` matches `QS_BACKEND_ABI_VERSION == 1` and only links sanctioned system GPU APIs (`Metal.framework`, `libcuda`).

### Gate 6 — Lockfile & Hash Integrity
- After building audited packages, verify YAML `quickpack.lock` records exact 64-char SHA-256 hashes for every installed dependency, and run `qpk verify` before every production or benchmark run.

### Gate 7 — Quarantine on ANY Unexplained Finding
If ANY file contains suspicious obfuscation, unexpected network/credential access, an unverified `.pkl`/`.pt` file, a symlink escape, or an unexplained prebuilt binary:
1. **STOP IMMEDIATELY** — do NOT build, do NOT `dlopen`, do NOT run `qpk run`.
2. Quarantine/remove the package (`qpk remove <name>` and delete `.quickpack/<kind>/<name>`).
3. Report the exact file path, line number, matched payload, and severity to the user.
