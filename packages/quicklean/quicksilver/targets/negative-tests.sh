#!/usr/bin/env bash
set -euo pipefail
work=$1
host=$2
reference=$3
elem=$4
ops=$5

# A valid Zig edit outside the modeled guards must fail before Lean generation.
bash "$ZIGLEAN/mutate.sh" "$host" 'for (i + 1..n_in)' 'for (i + 2..n_in)' "$work/skip.zig"
if "$work/ziglean-extract" targets/zig.json "$work" host="$work/skip.zig" reference="$reference" 2>"$work/error"; then
    echo 'Unexpectedly accepted a skipped replay pair' >&2
    exit 1
fi
grep -q '^unreviewed skeleton for hasUnmodeledReplayAlias:' "$work/error"
echo 'Rejected unreviewed replay traversal'

# Unknown Metal indices must be rejected before lowering, even if stripping
# the subscript would leave the same multiplication tree.
bash "$METALEAN/mutate.sh" "$ops" 'wv[i] * bfloat16_t(float(cached_x[i])' 'wv[0] * bfloat16_t(float(cached_x[i])' "$work/lane.metal"
bash "$METALEAN/dump.sh" --std 3.2 --prefix qs_ --select targets/metal.json "$work/lane.metal" > "$work/lane.json"
if "$work/metalean-extract" targets/metal.json "$work" "$elem" "$work/elem" "$work/lane.metal" "$work/lane.json" 2>"$work/error"; then
    echo 'Unexpectedly accepted a different RMSNorm weight lane' >&2
    exit 1
fi
grep -q 'qs_rms_norm_mlx_bf16: UnknownLeaf' "$work/error"
echo 'Rejected unmodeled RMSNorm lane'
