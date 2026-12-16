# Quicksilver engineering tracks

These tracks ship independently. Each design describes proposed behavior. The [architecture guide](ARCHITECTURE.md) describes the implementation surface.

| Track | Start here | Release decision |
|---|---|---|
| Quicksilver Metal | [Epic](METAL-EPIC.md) · [Design](METAL-DESIGN.md) · [Baseline history](DESIGN.md) | Can stock mlx-serve run the workload correctly, safely and within the measured budgets? |
| Quickpack and Quickdevice | [Epic](QUICKPACK-EPIC.md) · [Design](QUICKPACK-DESIGN.md) | Can a clean host reproduce a trusted installation and recover from an interrupted upgrade? |
| Lean verification | [Epic](LEAN-EPIC.md) · [Design and evidence](LEAN-VERIFICATION.md) | Which claims are checked against source, proven in a model or still awaiting runtime evidence? |

The [Qwen4 architecture diagram](QWEN4-PORT.md) maps the Metal port to the serving plugin and its runtime modes.

## Shared boundary

Quickdevice reports observed capabilities and unknowns. Quickpack resolves a target and installs immutable artifacts. The runtime validates the actual device and ABI before loading or scheduling work. It owns kernel selection and live memory admission. A recipe cannot grant a missing hardware capability. Running a model must never trigger a package download or build.

The proposed installation record carries the target OS and architecture, endpoint, artifact digest, backend ABI range, required features, recipe digest and schema version. Keep volatile observations such as free memory out of package identity. A local source build can provide the same metadata without requiring qpk on the inference path.

| Integration fixture | Expected outcome |
|---|---|
| Compatible Metal artifact and matching host | Resolve offline, open the backend, execute a known operation and report the selected variant |
| NAX recipe on a host without NAX | Reject that variant before dispatch. Use a compatible locked variant only if policy permits it |
| ABI mismatch or unknown required capability | Identify the failed requirement, keep the previous installation active and submit no work |
| Upgrade during in-flight decode | Existing sessions retain the old generation. New sessions see the complete new generation after activation |

Each track owns its half of these fixtures. Use saved device profiles for resolver checks and actual hardware for execution claims. A stub endpoint can pass resolution checks without qualifying for runtime support.

## Engine and backend roadmap

See [engine workflows and compatibility epics](ENGINE-WORKFLOWS.md).
