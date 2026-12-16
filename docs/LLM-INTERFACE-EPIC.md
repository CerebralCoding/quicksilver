# Native LLM interface

Let new engines build prefill and decode from high-level Quicksilver operations without vendor branches. Keep model parsing and token sampling in the engine.

## Acceptance criteria

- [ ] Document tensor strides, ownership, dtype conversion, streams, cache lifetime and error behavior. Ship a minimal engine fixture.
- [ ] Use shared kernels for projections, normalization, attention, recurrent state, KV updates and sampling inputs. Keep device choices in recipes.
- [ ] Run the same engine source with generic and tuned recipes. Compare shape, logits and greedy tokens on each qualified backend.
- [ ] Reject unsupported operators before allocating persistent state. Test context reuse, cancellation and teardown.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in #11.
