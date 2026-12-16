/-
  QmmDispatch.lean — Formal equivalence (and remaining honest counterexample) of Q2/Q4-G64
  `quantized_matmul` dispatch between Quicksilver (`mlx_nax_qmm.zig:147-294`,
  `ops.zig:642-672, 775-777`) and Stock MLX pinned to `Mlx_v0_33_0_266a9bd01`
  (`mlx/backend/metal/quantized.cpp:89-153, 487, 545-672, 981-1169, 1480-1568, 1646-1701, 2321-2448`).

  Wave 11 Milestone:
  - FIXED Counterexample 1: Branches 3 & 4 (`mlx_nax_qmm.zig:258-282`) now copy `x` into an
    aligned temporary (`copy_x = (x_offset & 7) != 0`) and run `qmm_splitk_nax` / `qmm_nax_staged`
    just like Stock MLX `quantized.cpp:1528-1533`.
  - FIXED Counterexample 3: Branch 5 (`mlx_nax_qmm.zig:290`) now routes `K ∈ {64, 128}` to `qmv_quad`.
  - FIXED Counterexample 4: Branch 5 (`mlx_nax_qmm.zig:292-293`) now routes `M = 1, K % 512 != 0`
    to `qmv_general` (`qmv_fast` only when `K % 512 == 0`).
  - KEPT HONEST Counterexample 2: When `M ≥ vector_limit` and `N % 64 != 0` (e.g. `M = 32, N = 96`),
    Stock MLX falls through to SIMD `qmm_t_splitk`, whereas Quicksilver still routes to `qmm_nax_tgp`.
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.QmmDispatch

inductive DeviceClass where
  | ultra -- 'd'
  | max   -- 's'
  | pro   -- 'c'
  | base  -- 'g'
  deriving DecidableEq, Repr

inductive QmmPlan where
  | qmvQuad
  | qmvGeneral
  | qmvFast
  | qmvWide
  | qmvNax
  | qmmIntNax    (splitK : Nat)
  | qmmSplitKNax (splitK : Nat)
  | qmmNaxStaged
  | qmmNaxTgp
  | qmmSimdSplitK (splitK : Nat)
  | qmmSimd
  deriving DecidableEq, Repr

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-! ### Stock MLX `Mlx_v0_33_0_266a9bd01` (`quantized.cpp`) faithful models -/

/-- `quantized.cpp:89-147` (`get_qmv_batch_limit`). -/
def mlxGetQmvBatchLimit (dev : DeviceClass) (archGen K N : Nat) : Nat :=
  if archGen ≥ 17 && dev != .ultra then
    if K ≤ 2048 && N ≤ 2048 then 33
    else if K ≤ 4096 && N ≤ 4096 then 25
    else 13
  else if archGen ≥ 15 && dev != .ultra then
    if K ≤ 2048 && N ≤ 2048 then 13
    else if K ≤ 4096 && N ≤ 4096 then 15
    else 13
  else if archGen ≥ 13 then
    match dev with
    | .ultra =>
      if K ≤ 2048 && N ≤ 2048 then 32
      else if K ≤ 4096 && N ≤ 4096 then 18
      else 12
    | _ =>
      if K ≤ 2048 && N ≤ 2048 then 14
      else if K ≤ 4096 && N ≤ 4096 then 10
      else if archGen == 13 && dev == .max then 7 else 6
  else
    match dev with
    | .ultra =>
      if K ≤ 2048 && N ≤ 2048 then 32
      else if K ≤ 4096 && N ≤ 4096 then 18
      else 12
    | _ =>
      if K ≤ 2048 && N ≤ 2048 then 18
      else if K ≤ 4096 && N ≤ 4096 then 12
      else 10

/-- `quantized.cpp:151-153` (`qmv_fast_k_alignment` for `bits ∈ {2, 4}`: both = 512!). -/
def mlxQmvFastKAlignment (bits : Nat) : Nat :=
  (32 / bits) * (if bits == 2 then 1 else 2) * 32

/-- `quantized.cpp:1094-1110` (`use_qmm_int_nax`, `group_size=64, bf16`). -/
def mlxUseQmmIntNax
    (supportsNax int8Enabled : Bool) (cores xOffset M N K bits : Nat) : Bool :=
  if !int8Enabled || !supportsNax then false
  else if bits != 4 && bits != 6 && bits != 8 then false
  else if K % 64 != 0 || N % 64 != 0 || xOffset % 16 != 0 then false
  else
    let tiles := (N / 64) * ceilDiv M 64
    let effCores := if cores > 0 then cores else 16
    decide (M ≥ 32) && decide (2 * tiles ≥ 3 * effCores)

/-- Fuel-bounded exact doubling loop (`split_k` starts at 1, doubles while `< cap`, max 3 iters). -/
def splitKDoubleLoop (cap : Nat) (tiles maxTgs K kAlign : Nat) : Nat → Nat → Nat
  | 0, sk => sk
  | fuel + 1, sk =>
    if sk < cap && tiles * sk * 2 ≤ maxTgs && K % (sk * 2 * kAlign) == 0 && K / (sk * 2) ≥ 256 then
      splitKDoubleLoop cap tiles maxTgs K kAlign fuel (sk * 2)
    else sk

/-- `quantized.cpp:1158-1169` (`qmm_int_nax_k_partitions`, `group_size=64`). -/
def mlxQmmIntNaxKPartitions (cores M N K : Nat) : Nat :=
  let tiles := (N / 64) * ceilDiv M 64
  let maxTgs := if cores > 0 then 4 * cores else 64
  splitKDoubleLoop 8 tiles maxTgs K 64 4 1

/-- `quantized.cpp:1480-1491` (`use_qmm_nax_splitk`, `group_size=64, bf16`). -/
def mlxUseQmmNaxSplitK (supportsNax : Bool) (M N K : Nat) : Bool :=
  if !supportsNax || N % 64 != 0 || K % 64 != 0 then false
  else
    let bm := if M ≤ 32 then 32 else 64
    let tiles := (N / 64) * ceilDiv M bm
    decide (tiles * 2 ≤ 256) && (K % 128 == 0)

/-- `quantized.cpp:1494-1510` (`qmm_nax_k_partitions`, `group_size=64`). -/
def mlxQmmNaxKPartitions (cores M N K : Nat) : Nat :=
  let tiles := (N / 64) * ceilDiv M 64
  let maxTgs := if cores > 0 then min 256 ((6 * cores * max K 2048) / 2048) else 256
  splitKDoubleLoop 4 tiles maxTgs K 64 3 1

/-- `quantized.cpp:1666-1683` SIMD `qmm_splitk` fallback `split_k` computation (`gs=64`). -/
def mlxSimdSplitKDec (K kAlign : Nat) : Nat → Nat
  | 0 => 0
  | 1 => 1
  | sk + 1 =>
    if K % ((sk + 1) * kAlign) == 0 then sk + 1
    else mlxSimdSplitKDec K kAlign sk

def mlxSimdQmmSplitK (M N K : Nat) : Nat :=
  let nTiles := ceilDiv N 32
  let mTiles := ceilDiv M 32
  let currentTgs := max 1 (nTiles * mTiles)
  let sk0 := max 1 (512 / currentTgs)
  let sk1 := min sk0 (K / 64)
  mlxSimdSplitKDec K 64 sk1

/-- `quantized.cpp:2321-2363` (`dispatch_qmv`, affine, `gs=64, bits ∈ {2, 4}`). -/
def mlxDispatchQmv (archGen M K bits : Nat) : QmmPlan :=
  if (K == 128 || (K == 64 && bits ≥ 2)) && (bits == 2 || bits == 4) then
    .qmvQuad
  else if M ≥ 2 && archGen ≥ 15 then
    .qmvWide
  else if K % mlxQmvFastKAlignment bits == 0 then
    .qmvFast
  else
    .qmvGeneral

/-- `quantized.cpp:2366-2448` (`dispatch_qmm_t`, non-batched affine, `gs=64, bits ∈ {2, 4}, bf16`). -/
def mlxDispatchQmmT
    (dev : DeviceClass) (archGen : Nat) (supportsNax int8Enabled : Bool)
    (cores xOffset wOffset sOffset M N K bits : Nat) : QmmPlan :=
  let vectorLimit := mlxGetQmvBatchLimit dev archGen K N
  -- Branch 1: `use_qmv_mma` (`quantized.cpp:635-672, 2385-2389`, NAX affine 4-bit)
  let useQmvNax :=
    supportsNax && bits == 4 && M ≥ 4 && M ≤ 16 &&
    N ≥ 512 && N % 32 == 0 && K ≥ 1024 && K % 128 == 0 &&
    xOffset % 16 == 0 && wOffset % 16 == 0 && sOffset % 2 == 0
  if useQmvNax then
    .qmvNax
  -- Branch 2: `use_qmm_int_nax` (`quantized.cpp:2392-2396`)
  else if mlxUseQmmIntNax supportsNax int8Enabled cores xOffset M N K bits then
    .qmmIntNax (mlxQmmIntNaxKPartitions cores M N K)
  -- Branch 3: mid-row `qmm_splitk_nax` (`quantized.cpp:2399-2404`)
  else if M ≥ 8 && M < vectorLimit && M * N ≥ 16384 && mlxUseQmmNaxSplitK supportsNax M N K then
    let sk := mlxQmmNaxKPartitions cores M N K
    if sk > 1 then .qmmSplitKNax sk else .qmmNaxStaged
  -- Branch 4: `M >= vectorLimit` (`quantized.cpp:2407-2430` -> `qmm_splitk` `1661-1701`)
  else if M ≥ vectorLimit then
    if mlxUseQmmNaxSplitK supportsNax M N K then
      let sk := mlxQmmNaxKPartitions cores M N K
      if sk > 1 then .qmmSplitKNax sk else .qmmNaxStaged
    else
      let simdSk := mlxSimdQmmSplitK M N K
      if simdSk > 1 then .qmmSimdSplitK simdSk
      else if supportsNax && K % 64 == 0 then
        if N % 64 == 0 && xOffset % 8 == 0 then .qmmNaxStaged else .qmmNaxTgp
      else .qmmSimd
  -- Branch 5: `dispatch_qmv` (`quantized.cpp:2433-2447`)
  else
    mlxDispatchQmv archGen M K bits

/-! ### Quicksilver Wave 11 (`mlx_nax_qmm.zig:147-294`) faithful models -/

/-- `mlx_nax_qmm.zig:147-161` (`getQmvBatchLimitFor`). -/
def qsGetQmvBatchLimit (dev : DeviceClass) (supportsNax : Bool) (K N : Nat) : Nat :=
  if supportsNax && dev != .ultra then
    if K ≤ 2048 && N ≤ 2048 then 33
    else if K ≤ 4096 && N ≤ 4096 then 25
    else 13
  else if dev == .ultra then
    if K ≤ 2048 && N ≤ 2048 then 32
    else if K ≤ 4096 && N ≤ 4096 then 18
    else 12
  else
    if K ≤ 2048 && N ≤ 2048 then 13
    else if K ≤ 4096 && N ≤ 4096 then 15
    else 13

/-- `mlx_nax_qmm.zig:164-180` (`useQmmIntNaxFor`). -/
def qsUseQmmIntNax
    (supportsNax int8Enabled : Bool) (cores xOffset M N K bits : Nat) : Bool :=
  if !int8Enabled || !supportsNax then false
  else if bits != 4 then false
  else if K % 64 != 0 || N % 64 != 0 || xOffset % 16 != 0 then false
  else
    let tiles := (N / 64) * ceilDiv M 64
    let effCores := if cores > 0 then cores else 16
    decide (M ≥ 32) && decide (2 * tiles ≥ 3 * effCores)

/-- `mlx_nax_qmm.zig:183-196` (`qmmIntNaxKPartitionsFor`). -/
def qsQmmIntNaxKPartitions (cores M N K : Nat) : Nat :=
  let tiles := (N / 64) * ceilDiv M 64
  let maxTgs := if cores > 0 then 4 * cores else 64
  splitKDoubleLoop 8 tiles maxTgs K 64 4 1

/-- `mlx_nax_qmm.zig:199-204` (`useQmmNaxSplitKFor`). -/
def qsUseQmmNaxSplitK (supportsNax : Bool) (M N K : Nat) : Bool :=
  if !supportsNax || N % 64 != 0 || K % 64 != 0 then false
  else
    let bm := if M ≤ 32 then 32 else 64
    let tiles := (N / 64) * ceilDiv M bm
    decide (tiles * 2 ≤ 256) && (K % 128 == 0)

/-- `mlx_nax_qmm.zig:207-223` (`qmmNaxKPartitionsFor`). -/
def qsQmmNaxKPartitions (cores M N K : Nat) : Nat :=
  let tiles := (N / 64) * ceilDiv M 64
  let maxTgs := if cores > 0 then min 256 ((6 * cores * max K 2048) / 2048) else 256
  splitKDoubleLoop 4 tiles maxTgs K 64 3 1

/-- `mlx_nax_qmm.zig:227-294` (`selectDispatchPlanDetails`) full Wave 11 QMM dispatch.
    Branches 3 & 4 now set `copy_x = (x_offset & 7) != 0` instead of rejecting unaligned `x_offset`;
    Branch 5 now handles `qmv_quad` (`K ∈ {64, 128}`) and `qmv_general` (`M == 1, K % 512 != 0`). -/
def qsDispatchQmmT
    (dev : DeviceClass) (supportsNax int8Enabled : Bool)
    (cores xOffset wOffset sOffset M N K bits : Nat) : QmmPlan :=
  let vectorLimit := qsGetQmvBatchLimit dev supportsNax K N
  -- Branch 1: `affine_qmv_nax` (`mlx_nax_qmm.zig:243-248`)
  if supportsNax && bits == 4 && M ≥ 4 && M ≤ 16 &&
     N ≥ 512 && N % 32 == 0 && K ≥ 1024 && K % 128 == 0 &&
     xOffset % 16 == 0 && wOffset % 16 == 0 && sOffset % 2 == 0 then
    .qmvNax
  -- Branch 2: `qmm_int_nax` (`mlx_nax_qmm.zig:251-256`)
  else if qsUseQmmIntNax supportsNax int8Enabled cores xOffset M N K bits then
    .qmmIntNax (qsQmmIntNaxKPartitions cores M N K)
  -- Branch 3: mid-row `qmm_splitk_nax` (`mlx_nax_qmm.zig:260-270`, copies `x` if `xOffset % 8 != 0`)
  else if M ≥ 8 && M < vectorLimit && M * N ≥ 16384 &&
          qsUseQmmNaxSplitK supportsNax M N K then
    let sk := qsQmmNaxKPartitions cores M N K
    if sk > 1 then .qmmSplitKNax sk else .qmmNaxStaged
  -- Branch 4: `M >= vectorLimit` (`mlx_nax_qmm.zig:273-287`)
  else if M ≥ vectorLimit then
    if qsUseQmmNaxSplitK supportsNax M N K then
      let sk := qsQmmNaxKPartitions cores M N K
      if sk > 1 then .qmmSplitKNax sk else .qmmNaxStaged
    else if supportsNax && K % 64 == 0 then
      let stagedOk := (N % 64 == 0) && (xOffset % 8 == 0)
      if stagedOk then .qmmNaxStaged else .qmmNaxTgp
    else
      if K == 64 || K == 128 then .qmvQuad
      else if M ≥ 2 then .qmvWide
      else if K % 512 == 0 then .qmvFast
      else .qmvGeneral
  -- Branch 5: `dispatch_qmv` (`mlx_nax_qmm.zig:290-293`)
  else
    if K == 64 || K == 128 then .qmvQuad
    else if M ≥ 2 then .qmvWide
    else if K % 512 == 0 then .qmvFast
    else .qmvGeneral

/-! ### Top-level Pinned Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- On Apple Silicon gen 15+ (M3/M4/M5), where `supportsNax = true ↔ archGen ≥ 17`,
    Quicksilver `getQmvBatchLimitFor` is 100% identical to Stock MLX `get_qmv_batch_limit`. -/
theorem getQmvBatchLimit_equiv_gen15plus :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (dev : DeviceClass) (archGen : Nat) (supportsNax : Bool) (K N : Nat),
        archGen ≥ 15 →
        (supportsNax = decide (archGen ≥ 17)) →
        qsGetQmvBatchLimit dev supportsNax K N = mlxGetQmvBatchLimit dev archGen K N) := by
  intro dev archGen supportsNax K N hgen hnax
  subst hnax
  unfold qsGetQmvBatchLimit mlxGetQmvBatchLimit
  have h13 : archGen ≥ 13 := by omega
  cases dev <;> by_cases h17 : archGen ≥ 17 <;> by_cases h2 : K ≤ 2048 ∧ N ≤ 2048 <;>
    by_cases h4 : K ≤ 4096 ∧ N ≤ 4096 <;> simp_all

/-- Exact `use_qmm_int_nax` equivalence for `bits ∈ {2, 4}, gs=64, bf16`. -/
theorem useQmmIntNax_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (supportsNax int8Enabled : Bool) (cores xOffset M N K bits : Nat),
        (bits = 2 ∨ bits = 4) →
        qsUseQmmIntNax supportsNax int8Enabled cores xOffset M N K bits =
        mlxUseQmmIntNax supportsNax int8Enabled cores xOffset M N K bits) := by
  intro supportsNax int8Enabled cores xOffset M N K bits hbits
  unfold qsUseQmmIntNax mlxUseQmmIntNax
  rcases hbits with rfl | rfl <;> simp

/-- Exact `qmm_int_nax_k_partitions` and `qmm_nax_k_partitions` equivalence (`gs=64`). -/
theorem qmm_k_partitions_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (cores M N K : Nat),
        qsQmmIntNaxKPartitions cores M N K = mlxQmmIntNaxKPartitions cores M N K ∧
        qsQmmNaxKPartitions cores M N K = mlxQmmNaxKPartitions cores M N K) := by
  intro cores M N K
  exact ⟨rfl, rfl⟩

/-- Exact `dispatch_qmv` equivalence for ALL `M ≥ 1, K ≥ 1, bits ∈ {2, 4}` on gen 15+
    (fixes former Counterexamples 3 & 4: `qmv_quad` for `K ∈ {64, 128}` and `qmv_general`
    for `M = 1, K % 512 != 0`!). -/
theorem dispatch_qmv_equiv_gen15plus :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (archGen M K bits : Nat),
        archGen ≥ 15 →
        (bits = 2 ∨ bits = 4) →
        (if K == 64 || K == 128 then QmmPlan.qmvQuad
         else if M ≥ 2 then .qmvWide
         else if K % 512 == 0 then .qmvFast
         else .qmvGeneral) = mlxDispatchQmv archGen M K bits) := by
  intro archGen M K bits hgen hbits
  unfold mlxDispatchQmv
  have halign : mlxQmvFastKAlignment bits = 512 := by
    rcases hbits with rfl | rfl <;> decide
  rcases hbits with rfl | rfl <;>
    by_cases h64 : K = 64 <;> by_cases h128 : K = 128 <;>
    by_cases hM2 : M ≥ 2 <;> by_cases h512 : K % 512 = 0 <;>
    simp [hgen, halign, h64, h128, hM2, h512]

/-- Strengthened Wave 11 `dispatch_qmm_t` equivalence across ALL 9 active NAX & QMV branches
    (`qmv_quad`, `qmv_general`, `qmv_fast`, `qmv_wide`, `qmv_nax`, `qmm_int_nax`,
    `qmm_splitk_nax`, `qmm_nax_staged`, `qmm_nax_tgp`) on M5 NAX GPUs (`archGen ≥ 17`) for ALL:
    - `bits ∈ {2, 4}`, `M ≥ 1`, `N % 64 = 0`, `K % 64 = 0`,
    - **ANY `xOffset`** (including unaligned `xOffset % 8 ≠ 0`, fixing Counterexample 1!),
    - **ANY `K`** including `K = 64, 128, 256, 384` (fixing Counterexamples 3 & 4!),
    whenever `K % 128 = 0 ∨ M < vectorLimit` (which excludes only `M ≥ vectorLimit, K % 128 = 64`
    where MLX falls through to SIMD split-K). -/
theorem dispatch_qmm_t_equiv_wave11_nax :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (dev : DeviceClass) (archGen : Nat) (int8Enabled : Bool)
        (cores xOffset wOffset sOffset M N K bits : Nat),
        archGen ≥ 17 →
        (bits = 2 ∨ bits = 4) →
        M ≥ 1 →
        N % 64 = 0 →
        K % 64 = 0 →
        (K % 128 = 0 ∨ M < mlxGetQmvBatchLimit dev archGen K N) →
        qsDispatchQmmT dev true int8Enabled cores xOffset wOffset sOffset M N K bits =
        mlxDispatchQmmT dev archGen true int8Enabled cores xOffset wOffset sOffset M N K bits) := by
  intro dev archGen int8Enabled cores xOffset wOffset sOffset M N K bits
        hgen hbits hM hN64 hK64 hK128_or_smallM
  have hvl : qsGetQmvBatchLimit dev true K N = mlxGetQmvBatchLimit dev archGen K N := by
    exact getQmvBatchLimit_equiv_gen15plus dev archGen true K N (by omega) (by simp [hgen])
  have hint := useQmmIntNax_equiv true int8Enabled cores xOffset M N K bits hbits
  have hqmv := dispatch_qmv_equiv_gen15plus archGen M K bits (by omega) hbits
  have hsimd_off : ∀ (M' N' K' : Nat), M' ≥ 1 → N' % 64 = 0 → K' % 64 = 0 → K' % 128 = 0 →
      mlxUseQmmNaxSplitK true M' N' K' = false →
      (mlxSimdQmmSplitK M' N' K' ≤ 1) := by
    intro M' N' K' hM' hN' hK'64 hK'128 hnosk
    have h1 : (N' / 64) * ceilDiv M' (if M' ≤ 32 then 32 else 64) ≥ 129 := by
      have hbad : ¬((N' / 64) * ceilDiv M' (if M' ≤ 32 then 32 else 64) * 2 ≤ 256) := by
        intro hle
        have ht : mlxUseQmmNaxSplitK true M' N' K' = true := by
          unfold mlxUseQmmNaxSplitK
          simp [hN', hK'64, hK'128, hle]
        rw [ht] at hnosk
        contradiction
      omega
    unfold mlxSimdQmmSplitK
    have hdiv_n : ceilDiv N' 32 = 2 * (N' / 64) := by unfold ceilDiv; omega
    have hdiv_m : ceilDiv M' 32 ≥ ceilDiv M' (if M' ≤ 32 then 32 else 64) := by
      unfold ceilDiv
      by_cases hm32 : M' ≤ 32
      · simp [hm32]
      · simp [hm32]; omega
    have h2 : ceilDiv N' 32 * ceilDiv M' 32 ≥ 2 * ((N' / 64) * ceilDiv M' (if M' ≤ 32 then 32 else 64)) := by
      rw [hdiv_n, Nat.mul_assoc]
      exact Nat.mul_le_mul_left 2 (Nat.mul_le_mul_left (N' / 64) hdiv_m)
    have hge : max 1 (ceilDiv N' 32 * ceilDiv M' 32) ≥ 257 := by omega
    have h512lt : 512 / max 1 (ceilDiv N' 32 * ceilDiv M' 32) < 2 := by
      exact Nat.div_lt_of_lt_mul (by omega)
    have hsk1 : min (max 1 (512 / max 1 (ceilDiv N' 32 * ceilDiv M' 32))) (K' / 64) ≤ 1 := by
      omega
    have hdec : ∀ s, s ≤ 1 → mlxSimdSplitKDec K' 64 s ≤ 1 := by
      intro s hs
      cases s with
      | zero => simp [mlxSimdSplitKDec]
      | succ n =>
        have hn : n = 0 := by omega
        subst hn
        simp [mlxSimdSplitKDec]
    exact hdec _ hsk1
  unfold qsDispatchQmmT mlxDispatchQmmT
  dsimp only
  rw [hvl, hint]
  have huse_eq : qsUseQmmNaxSplitK true M N K = mlxUseQmmNaxSplitK true M N K := rfl
  have hint_eq : qsQmmIntNaxKPartitions cores M N K = mlxQmmIntNaxKPartitions cores M N K := rfl
  have hnax_eq : qsQmmNaxKPartitions cores M N K = mlxQmmNaxKPartitions cores M N K := rfl
  rw [huse_eq, hint_eq, hnax_eq]
  split
  · rfl
  · split
    · rfl
    · split
      · rfl
      · split
        · rename_i hMge
          have hK128 : K % 128 = 0 := by
            rcases hK128_or_smallM with h | hlt
            · exact h
            · omega
          by_cases hsk : mlxUseQmmNaxSplitK true M N K = true
          · simp [hsk]
          · simp only [Bool.not_eq_true] at hsk
            have hsimd := hsimd_off M N K hM hN64 hK64 hK128 hsk
            have hnotgt : ¬(mlxSimdQmmSplitK M N K > 1) := by omega
            simp [hsk, hK64, hN64, hnotgt]
        · exact hqmv

/-- Regression verification: Former Counterexamples 1, 3, and 4 are ALL FIXED in Wave 11! -/
theorem qmm_wave11_former_counterexamples_1_3_4_fixed :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      -- Former Counterexample 1: unaligned `x_offset = 2` now copies `x` and runs `qmmSplitKNax 4`!
      (qsDispatchQmmT .ultra true true 80 2 0 0 26 2048 10240 4 = .qmmSplitKNax 4 ∧
       qsDispatchQmmT .ultra true true 80 2 0 0 26 2048 10240 4 =
         mlxDispatchQmmT .ultra 17 true true 80 2 0 0 26 2048 10240 4) ∧
      -- Former Counterexample 3: `K = 64` now routes to `qmvQuad`!
      (qsDispatchQmmT .ultra true true 80 0 0 0 1 2048 64 4 = .qmvQuad ∧
       qsDispatchQmmT .ultra true true 80 0 0 0 1 2048 64 4 =
         mlxDispatchQmmT .ultra 17 true true 80 0 0 0 1 2048 64 4) ∧
      -- Former Counterexample 4: `M = 1, K = 256` (`K % 512 != 0`) now routes to `qmvGeneral`!
      (qsDispatchQmmT .ultra true true 80 0 0 0 1 2048 256 4 = .qmvGeneral ∧
       qsDispatchQmmT .ultra true true 80 0 0 0 1 2048 256 4 =
         mlxDispatchQmmT .ultra 17 true true 80 0 0 0 1 2048 256 4)) := by
  decide

/-! ### Remaining Genuine Discrepancy (Kept Honest!) (`Mlx_v0_33_0_266a9bd01`) -/

/-- REMAINING HONEST COUNTEREXAMPLE (`mlx_nax_qmm.zig:283-286` vs `quantized.cpp:1661-1701`):
    When `M >= vector_limit` and `N % 64 != 0` (e.g. `M = 32, N = 96, K = 2048, bits = 4`),
    Stock MLX's `qmm_splitk` falls through from `use_qmm_nax_splitk` to SIMD `qmm_t_splitk`
    (`split_k = 32`), whereas Quicksilver still routes directly to `qmm_nax_tgp`. -/
theorem counterexample_qmm_unaligned_N_simd_splitk :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      mlxDispatchQmmT .ultra 17 true true 80 0 0 0 32 96 2048 4 = .qmmSimdSplitK 32 ∧
      qsDispatchQmmT .ultra true true 80 0 0 0 32 96 2048 4 = .qmmNaxTgp ∧
      qsDispatchQmmT .ultra true true 80 0 0 0 32 96 2048 4 ≠
        mlxDispatchQmmT .ultra 17 true true 80 0 0 0 32 96 2048 4) := by
  decide

end QuicksilverProofs.QmmDispatch
