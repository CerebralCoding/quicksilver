# Quicksilver Metal execution design

**Proposal.** This refines the decode flow in [DESIGN.md](DESIGN.md) for Apple Silicon. Keep direct Zig encoding, flat CPU replay and the existing MLX boundary. Put lifetime and validation decisions in one submission layer shared by eager execution and replay. The types below describe proposed internal contracts.

See [NEON’s Qwen4 port](QWEN4-PORT.md) for the implementation map and Metal-only fallback policy.

## Submission and ownership

A stream owns a bounded ring of submission slots. Each slot holds a command buffer, scratch arena, completion record and preallocated resource references. Reserve a free slot before encoding. If all slots are busy, return backpressure or wait for the oldest submission according to caller policy. Never reset a busy arena on a shape change.

1. **Recording.** Acquire strong references to the model generation, graph, pipelines, events, backing allocations and owners of wrapped host memory. Freeze input ranges against host writes. Use retained Metal references by default. Allow the unretained path in [qs_metal.m](../src/c/qs_metal.m) only when the slot owns every referenced object. Abort an incomplete recording without committing it.
2. **Submitted.** End encoding and call [CommandBuffer.commitAsync](../src/encoder.zig). Transfer exclusive command buffer ownership to a stream worker that calls `wait` once. Return a ticket containing stream, slot and generation. Keep ticket results independently reference counted so slot reuse cannot change an earlier result.
3. **Terminal.** Publish success or GPU error to all waiters. Permit host reads only after successful completion and any required coherence operation. Exported arrays retain independent backing storage through their final release. Copy scratch outputs before retirement. Release pins and recycle the slot only after confirmed completion. A caller timeout leaves ownership intact.

Charge live allocations once per device, including persistent weights, state, scratch, exports and cached resources. Cap both bytes and slots. Under pressure evict idle graphs and buffers, then retry allocation once. Report requested and available bytes on failure. Unload closes admission, invalidates lookup entries and drains outstanding work before destroying resources.

## Replay validity and ordering

Extend [ReplayGraph](../src/replay.zig) with an immutable binding schema. Capture through `Encoder.attachRecorder` and publish only after the first execution succeeds. Key by device, model and pipeline generations, math order, specialization, quantization, shapes or validated buckets, layouts, state pool generation and speculative mode. Include baked constants. Compare full descriptors on hash hits. Bind arena offsets relative to the acquired slot or restrict a graph with absolute scratch addresses to its original arena generation.

Before encoding any dispatch, validate every patch ID, device, dtype, shape, stride, alignment, access mode and byte range using checked arithmetic including relative offsets. Compare actual overlap against captured alias groups, including external buffers, following [MLX capture](../src/mlx_compat/mlx.zig). Reject malformed inputs. For legal mismatches, encode eagerly and recapture. Never replay a partially submitted state update.

Default to serial encoding. Concurrent waves require proven independence across backing ranges, including scratch after compaction. Separate conflicting reads and writes with barriers. Unknown access forces serial execution. Across queues use monotonic shared events per producer for ordering. For fallible dependencies defer consumer submission until producer success so a failed signal cannot strand a queue.

## Inference state and recovery

Give each request a generation, committed token position and exclusive writer. Reserve KV pages and stage recurrent updates privately. Share immutable prefix pages by reference and copy before writing. Publish accepted tokens, KV mappings and matching recurrent state together only on success with a live generation. For partial speculative acceptance restore the accepted checkpoint or recompute from the committed state. Cancellation closes publication immediately and defers reclamation until retirement.

On GPU failure discard staged writes, fail dependent tickets and invalidate affected captures. Quarantine resources if completion is uncertain. Recreate a failed device context under a new generation before admitting work. Record stream, generation, failing operation when known, Metal error, memory high-water mark and replay decision.

## Compatibility and verification

Keep ticket mechanics behind existing synchronous MLX calls. Document each supported C symbol against a pinned MLX revision with ownership, stream, dtype, broadcasting, view and error semantics. Reject unsupported options explicitly. Check device features and pipeline limits before dispatch. Use a compatible serial kernel when available or return an unsupported-operation error.

- Compare eager, captured and concurrent results with fixed inputs. Require bitwise repeatability within a fixed configuration. Check designated exact operations against MLX in `mlx` order. Publish per-operation tolerances and model-level logit, KLD and greedy agreement limits before promoting `fast_lossless`.
- Exercise delayed completion, slot wraparound, held exports, unload, allocation failure, changed aliases, stale generations and cancellation at every state transition. Require bounded memory, no stale reads and identical committed state to serial decoding.
- Gate timing on targeted and full tests passing. Record hardware, OS, model digest, precision, corpus, context and warmup. Report 16-lane client wall throughput, first-token and inter-token latency percentiles, cold start, peak bytes and replay misses separately from GPU timing.
