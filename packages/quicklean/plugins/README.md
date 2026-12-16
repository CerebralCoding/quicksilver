# QuickLean plugin API v1

A pipeline is a trusted JSON file. Commands are executable code with the
caller's permissions. Review a pipeline before running it. QuickLean never
downloads plugins or looks for executable files in a project automatically.

Run the [minimal example](example/pipeline.json) from the package directory.

```sh
ruby plugins/run.rb plugins/example/pipeline.json . /tmp/quicklean-example
```

The third argument is optional and must be a new directory. The same runner
accepts any language or prover. The [default pipeline](../pipeline.json)
contains the Quicksilver-specific source and proof checks.

## Contract

The manifest has `api` equal to `quicklean/v1` and an ordered `plugins` array.
Each entry declares five fields.

| Field | Meaning |
|---|---|
| name | Unique identifier |
| role | `generator` or `verifier` |
| command | Executable and argument array, run in the manifest directory |
| inputs | Names of files produced by earlier steps |
| outputs | Unique names of nonempty files this step must produce |

Names use ASCII letters, digits, underscores, periods and hyphens and start
with a letter or digit. Use one filename per artifact. Each generator must
produce at least one artifact. Generators run before verifiers. Each verifier
must consume at least one artifact and the pipeline needs at least one verifier.
Validation runs before launching commands.

| Environment variable | Value |
|---|---|
| QL_API | quicklean/v1 |
| QL_NAME | This plugin's name |
| QL_ROLE | This plugin's role |
| QL_SOURCE | Absolute source tree supplied by the caller |
| QL_INPUT | Private directory with copies of the declared inputs |
| QL_OUTPUT | Private directory for this plugin's outputs |

Exit zero on success. A nonzero exit, missing file, symlink output or
invalid manifest fails the pipeline. Logs go to stderr. Stdout carries
one JSON receipt with the API, overall status and ordered plugin records
including name, role, exit code and SHA-256 digest per accepted output.
A failed pipeline does not publish plugin results. Files are isolated
for convenience, without a security sandbox. The runner cannot tell
whether a custom verifier's checks are sufficient for a particular claim.

A new generator may reuse an existing verifier by emitting the same named
artifacts. A new verifier can consume the same files without generator
changes. The example runs Lean directly. The default verifier additionally
builds the package, audits theorem dependencies and checks upstream pins
when MLX_SRC is provided. Coverage is optional and uses project-specific
source links, outside this generic interface.
