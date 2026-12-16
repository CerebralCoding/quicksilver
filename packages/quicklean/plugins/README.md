# QuickLean plugin API v1

A pipeline is a trusted JSON file. Commands are executable code with the
caller's permissions. Review a pipeline before running it. QuickLean never
downloads plugins or looks for executable files in a project automatically.

Run the [minimal example](example/pipeline.json) from the package directory.

```sh
work=$(mktemp -d)
ruby plugins/run.rb plugins/example/pipeline.json . "$work/evidence" > "$work/receipt.json"
cat "$work/evidence/Example.lean"
cat "$work/receipt.json"
```

The example needs Ruby, Bash and Lean on PATH. Its [generator](example/generate.sh)
writes a Lean example to `QL_OUTPUT/Example.lean`. The [verifier](example/verify.sh)
checks the copy in `QL_INPUT`. The receipt records the same digest for the
generator output and verifier input. Omit the third argument to discard the
artifacts after the run, or pass a directory that does not yet exist.

## Where language support belongs

The runner invokes a command for each stage. A generator can import
[ZigLean](https://github.com/davidtai/ziglean) or
[MetaLean](https://github.com/davidtai/metalean) directly. Neither library
requires a runner registration or a change to the manifest schema.

In the [default pipeline](../pipeline.json), `source-contracts` runs
`extract.sh --test` and publishes two Lean modules and `links.tsv`.
`lean-audit` consumes the modules and produces `audit.log`. The two [Quickpack dependencies](../quickpack.yaml) own function selection, leaf bindings and cast handling. The [RMSNorm example](../README.md#follow-the-weighted-bf16-rmsnorm-proof)
shows how one theorem compares the resulting terms. A different project can
replace both commands and their artifacts while retaining the same runner
and receipt format.

## Contract

The manifest has `api` equal to `quicklean/v1` and an ordered `plugins` array.
Each entry declares five fields.

| Field | Meaning |
|---|---|
| name | Unique identifier |
| role | `input-receiver`, `generator`, `verifier` or `result-receiver` |
| command | Executable and argument array, run in the manifest directory |
| inputs | Names of files produced by earlier steps |
| outputs | Unique names of nonempty files this step must produce |

Names use ASCII letters, digits, underscores, periods and hyphens and start
with a letter or digit. Use one filename per artifact. Each generator must
produce at least one artifact. Phases run in the order shown above. Each verifier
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

## Receivers

Both receiver roles are optional. See [the example](receivers/pipeline.json).
From the package directory, run a trusted Lean source file through it with

```sh
ruby plugins/run.rb plugins/receivers/pipeline.json /path/containing/Source.lean new-results
```

An **input-receiver** reads from QL_SOURCE and supplies one or more named
files through QL_OUTPUT. It takes no pipeline inputs. A verifier may check
ready-made Lean files directly. Use a generator between the two to translate
other input formats.

A **result-receiver** gets QL_RECEIPT, the path to a JSON snapshot of the
check results. Each receiver gets the same snapshot, even after a failed
input, generator, verifier or earlier receiver. An invalid manifest runs no
plugins. When a producer fails, its outputs are unavailable. Receivers must
handle missing input files on failure. Use stderr for diagnostics. Report
files are published to the destination only if every stage succeeds.

The snapshot reports verification status before receiver execution. The
final stdout receipt also includes each receiver's own status. A receiver
failure fails the pipeline and cannot turn a failed check into a pass.

`qpk run test-plugins` runs success and failure fixtures for both roles.
Ruby's Coverage module combines executed line numbers across the runner
processes and fails below 95% of executable lines in each of run.rb, pipeline.rb and receipt.rb. This excludes
the individual plugin scripts and does not measure branch coverage.

## Verification receipts

[QuickLean::Receipt](receipt.rb) defines the shared `quicklean/receipt/v1`
record. It contains the manifest SHA-256, phase, overall status and ordered
plugin entries. Each entry records the role, name, status, exit code when
available, and SHA-256 digests of the declared input and output files.
A verification snapshot omits result receivers. A final receipt includes
them. Failed receipts are diagnostic evidence and cannot be reused as passes.

Run from this package with an empty destination path and a trusted manifest.

```sh
ruby plugins/run.rb pipeline.json ../.. evidence > receipt.json
qpk run verify-receipt -- receipt.json pipeline.json evidence
```

The verifier reconstructs the expected successful record from the exact
manifest bytes and saved files. It rejects missing or changed evidence,
failed or incomplete checks, different schema versions, and snapshots
submitted as final receipts. The coverage command keeps these files in
`quicklean-coverage/proofs` alongside the receipt in the report directory.

This check establishes consistency. A receipt is unsigned. It cannot
authenticate the producer, establish freshness of the source checkout,
or replace running the proof gate. The report summary and site inventory
are derived after verification and are outside the receipt.
