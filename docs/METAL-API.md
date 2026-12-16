# Metal API scope after the Qwen4 port

**Release decision** Protect the Qwen4 path and keep the current native surface stable. Add new inference operations when a model or application needs them. Only explicitly non-LLM work on Apple Metal is eligible for stock MLX. No additional package or runtime dependency is required for inference.

[Full inventory of 676 upstream names](METAL-API.tsv) · [Qwen4 architecture](QWEN4-PORT.md) · [Metal epic](METAL-EPIC.md)

| Action | Names | What to do |
|---|---:|---|
| protect-qwen | 134 | Direct model references. Require a native implementation, wrapper coverage and regression evidence. Also protect the Quicksilver extension `mlx_slice_update_inplace` outside the upstream count. |
| retain-native | 107 | Keep existing exports. Of these, 24 also occur in the pinned TurboNAX tree, 56 more have SDK references and 27 have neither signal. Check external C callers before considering removal. |
| inference-extension | 15 | Native entry points with targeted Metal tests. See [math order and execution evidence](LEAN-VERIFICATION.md#math-order). |
| mlx-non-llm | 75 | Leave FFT, general linear algebra, signal windows and training transforms with upstream MLX for non-LLM callers. This is a candidate list, not automatic dispatch. |
| defer | 330 | No demonstrated Qwen4 need. Leave unimplemented for now. Includes container helpers, additional indexing, model I/O, distributed execution and convolutions. Revisit by workload. |
| outside-metal | 15 | CUDA-specific APIs stay outside the Metal plan. |

## Qualifying a model

Run `python3 scripts/abi/check-model.py path/to/model/src` on model sources. Missing direct calls fail with file and line. The scanner recognizes Zig calls through `mlx` and `qs_mlx` and C-family call syntax. Review aliases, wrapper branches, inline tests and indirect dispatch separately. Run the native checks below before approving a new use. Keep the Qwen4 plugin and its existing optimized paths independent of these additions.

The SDK contains 32 explicit zero-mode error returns among the upstream names. None overlaps the direct Qwen4 call inventory. Three are now exported by Quicksilver but still rejected in that SDK (layer norm and both FP8 conversions). Keep explicit failures visible. In particular, a rejected `mlx_load_safetensors` call is consistent with the port's native weight source.

## Fallback contract

An unsupported name is never enough to authorize fallback. For a non-LLM operation such as a standalone FFT, let the existing MLX host own the inputs, call, stream and outputs. A missing LLM operation is a visible porting issue. If a future LLM requires an operation in the candidate list, promote that use to native review. Do not send Quicksilver-owned handles into upstream functions or switch providers in a captured graph. This policy adds no loader or fallback implementation.

## Evidence and limits

The inventory uses the pinned MLX-C header manifest, Qwen4 worktree at `c6c09604` plus local edits, and TurboNAX `aa0091957f28c48d1923234ad29e6eeda053dca2` from the plugin manifest. Regenerate from Quicksilver with the following command.

```sh
python3 scripts/abi/scope.py ../.worktrees/cs/feat-quicksilver-metal/plugins/qwen4_hint8 ../turbonax > docs/METAL-API.tsv
```

The scan counts direct Zig call spellings in model sources and separately identifies wrapper delegation, explicit refusals and TurboNAX references. It omits dedicated test files, the SDK wrapper, host Metal launch and bridge internals from the model column. Inline tests and inactive paths can appear. Indirect dispatch, aliases and runtime frequencies require tracing. The TurboNAX column covers the library, including code outside Qwen4. A zero indicates no matching pattern in this scan.

Existing M1 receipts under `~/qwen4-work/run-zero-mlx-smoke1/runs` show identical P01 text SHA-256 for `W12_DET_STOCK`, `W12_DET_QS_PG0` and `W12_DET_QS_PG1` with the same plugin digest prefix `ba0fbedccac6`, 17,725 prompt tokens and 1,024 completion tokens. The output hash was `87ee1b39ed94758fd6ca5b9d22424c381830d81b874713ba2a5794eb5c773fd7`. A different build (`6b2c4164c17d`) diverged in `W12_QS_P01_FULL` and matched in `W12_OK_P01_FULL` with precompilation disabled. Preserve build and flags with each parity claim. Text hashes do not establish logit equivalence.

## Native verification

Use the [per-symbol test map](METAL-TESTS.tsv) to find the test sources for each export. The [verification guide](LEAN-VERIFICATION.md#differential-testing) distinguishes generated call sites, device comparisons and Lean claims. The [model receipt](QWEN4-PORT.md#2026-12-15-verification) records the separate end-to-end check. Changing the model or dispatch settings requires a new receipt.
