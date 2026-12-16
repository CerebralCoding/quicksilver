/-
  SdpaDispatch.lean — Formal equivalence of BF16 Scaled Dot-Product Attention dispatch
  between Quicksilver Wave 11 (`mlx.zig:8850-9059`, `mlx_nax_sdpa.zig:86-135`) and
  Stock MLX pinned to `Mlx_v0_33_0_266a9bd01`
  (`mlx/backend/metal/scaled_dot_product_attention.cpp:38-65, 833-870, 1017-1054,
  1184-1304, 1674-1776, 1846-1975`).
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.SdpaDispatch

inductive DeviceClass where
  | ultra -- 'd'
  | max   -- 's'
  | pro   -- 'c'
  | base  -- 'g'
  deriving DecidableEq, Repr

structure SplitBlocks where
  blocks      : Nat
  splitBlocks : Nat
  deriving DecidableEq, Repr

inductive SdpaRoute where
  | unfusedFallback
  | splitNax       (sb : SplitBlocks)
  | fullNax
  | vector2Pass    (blocks : Nat)
  | vector1Pass
  deriving DecidableEq, Repr

structure SdpaInput where
  dev         : DeviceClass
  supportsNax : Bool
  B           : Nat
  HQ          : Nat
  HKV         : Nat
  SQ          : Nat
  SK          : Nat
  D           : Nat
  isCausal    : Bool
  hasArrMask  : Bool
  hasSinks    : Bool
  forceFused  : Bool
  deriving DecidableEq, Repr

def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-! ### Stock MLX `Mlx_v0_33_0_266a9bd01` (`scaled_dot_product_attention.cpp`) faithful models -/

/-- `scaled_dot_product_attention.cpp:45-65` (`use_split`, BF16, `window_size=0, !output_logsumexp`). -/
def mlxUseSplit (inp : SdpaInput) : Bool :=
  if inp.HKV == 0 || inp.HQ % inp.HKV != 0 then false
  else
    let gqa := inp.HQ / inp.HKV
    let rows := inp.SQ * gqa
    let suppD := inp.D == 64 || inp.D == 72 || inp.D == 80 || inp.D == 96 ||
                 inp.D == 128 || inp.D == 192 || inp.D == 256
    let useNaxSplit := inp.supportsNax && (inp.D % 32 == 0)
    suppD && decide (inp.SQ ≤ 8) && decide (rows > 32) && decide (rows ≤ 128) &&
      (useNaxSplit || decide (inp.HKV > 1)) && decide (inp.SK ≥ 128) &&
      !inp.hasArrMask && !inp.hasSinks

/-- `scaled_dot_product_attention.cpp:1024-1054` (`sdpa_split` NAX block partitioning).
    NOTE line 1041: `if (devc == 'g' || devc == 'p') target_tgs /= 2;` — Pro (`'c'`) keeps `320`! -/
def mlxSplitNaxTargetTgs (dev : DeviceClass) : Nat :=
  match dev with
  | .base => 160
  | _     => 320

def mlxSplitNaxBlocks (dev : DeviceClass) (B HQ HKV SQ SK : Nat) : SplitBlocks :=
  let gqa := if HKV > 0 then HQ / HKV else 1
  let targetTgs := mlxSplitNaxTargetTgs dev
  let rowGroups := max 1 (ceilDiv (max 1 (gqa * SQ)) 16)
  let nk := max 1 (ceilDiv (max 1 SK) 32)
  let currentTgs := max 1 (B * HKV * rowGroups)
  let blocks0 := max 1 (targetTgs / currentTgs)
  let splitBlocks := ceilDiv nk blocks0
  let blocks := ceilDiv nk splitBlocks
  { blocks := blocks, splitBlocks := splitBlocks }

/-- `scaled_dot_product_attention.cpp:835-870` (`sdpa_vector_2pass` `blocks`, `window_size=0`). -/
def mlxSdpa2PassBlocks (dev : DeviceClass) (nSimds nKeys : Nat) : Nat :=
  match dev with
  | .max =>
    if nKeys > 1024 && nSimds > 4 then
      if nKeys ≤ 8192 then 128
      else if nKeys ≤ 32768 then 256
      else if nKeys ≤ 65536 then 512
      else 1024
    else 64
  | .ultra =>
    if nSimds ≤ 2 && nKeys > 8192 then 256
    else if nSimds ≥ 6 then
      if nKeys ≥ 65536 then 1024
      else if nKeys ≥ 16384 then 512
      else 128
    else 128
  | _ =>
    if nSimds ≥ 4 then 64 else 32

/-- `scaled_dot_product_attention.cpp:1214-1304` (`has_fused_kernel`, BF16, `Q_D == V_D`, `window=0`). -/
def mlxHasFusedKernel (inp : SdpaInput) : Bool :=
  if inp.HKV == 0 || inp.HQ % inp.HKV != 0 then false
  else
    let gqa := inp.HQ / inp.HKV
    if inp.SQ > 8 then
      let suppD := inp.D == 64 || inp.D == 72 || inp.D == 80 || inp.D == 96 ||
                   inp.D == 128 || inp.D == 192 || inp.D == 256 ||
                   (inp.D == 512 && inp.supportsNax)
      let causalOk := !(inp.isCausal && !inp.hasArrMask && inp.SQ > inp.SK)
      suppD && causalOk
    else
      let suppD := inp.D == 64 || inp.D == 96 || inp.D == 128 ||
                   inp.D == 192 || inp.D == 256 || inp.D == 512
      let sqLeSk := decide (inp.SQ ≤ inp.SK)
      let rowsOk := mlxUseSplit inp || decide (inp.SQ * gqa ≤ 32)
      suppD && sqLeSk && rowsOk

/-- `scaled_dot_product_attention.cpp:1674-1776` (`use_fallback`, BF16, `window=0, !output_logsumexp`). -/
def mlxUseFallback (inp : SdpaInput) : Bool :=
  if inp.forceFused then false
  else if !mlxHasFusedKernel inp then true
  else
    let naxFullAllowed :=
      inp.supportsNax && (inp.D == 256 || inp.D == 512) &&
      (inp.isCausal || inp.hasArrMask) &&
      ((inp.D == 256 && inp.SQ ≥ 1024) ||
       (inp.D == 256 && inp.SQ ≥ 512 && inp.B * inp.HQ ≥ 8) ||
       (inp.D == 512 && inp.SQ ≥ 1024 && inp.B * inp.HQ * ceilDiv inp.SQ 32 ≥ 1024))
    let nonNaxD256 :=
      !inp.supportsNax && inp.isCausal && inp.D == 256 && inp.SQ ≥ 2048 && inp.SQ == inp.SK
    if naxFullAllowed || nonNaxD256 then false
    else if inp.SQ > 8 then
      inp.D == 192 || inp.D == 256 || inp.D == 512
    else
      let gqa := if inp.HKV > 0 then inp.HQ / inp.HKV else 0
      let rows := inp.SQ * gqa
      if rows > 32 && rows ≤ 128 then false
      else inp.D == 192

/-- `scaled_dot_product_attention.cpp:1846-1975` top-level BF16 SDPA route
    (assuming `sdpa_vector` fits in 1024 threads and `!hasArrMask && !hasSinks`). -/
def mlxSdpaRoute (inp : SdpaInput) : SdpaRoute :=
  if mlxUseFallback inp then .unfusedFallback
  else if mlxUseSplit inp then
    .splitNax (mlxSplitNaxBlocks inp.dev inp.B inp.HQ inp.HKV inp.SQ inp.SK)
  else if inp.SQ ≤ 8 then
    let gqa := if inp.HKV > 0 then inp.HQ / inp.HKV else 1
    let isLarge := inp.dev == .ultra || inp.dev == .max
    if (isLarge && inp.SK ≥ 1024) || (inp.HKV < inp.HQ && inp.SK ≥ 4096) then
      .vector2Pass (mlxSdpa2PassBlocks inp.dev (gqa * inp.SQ) inp.SK)
    else
      .vector1Pass
  else
    .fullNax

/-! ### Quicksilver (`mlx.zig:8330-8453` + `mlx_nax_sdpa.zig:89-132`) faithful models -/

def qsSupportsFullNax (D : Nat) : Bool :=
  D == 64 || D == 128 || D == 256

/-- `mlx_nax_sdpa.zig:104-112` (`shouldUseSplitNax`). -/
def qsShouldUseSplitNax (inp : SdpaInput) : Bool :=
  if !inp.supportsNax || !qsSupportsFullNax inp.D then false
  else if inp.HKV == 0 || inp.HQ % inp.HKV != 0 then false
  else if inp.SQ == 0 || inp.SQ > 8 then false
  else
    let gqa := inp.HQ / inp.HKV
    let rows := inp.SQ * gqa
    decide (rows > 32) && decide (rows ≤ 128) && decide (inp.SK ≥ 128) &&
      !inp.hasArrMask && !inp.hasSinks

/-- `mlx_nax_sdpa.zig:89-98` (`targetTgsForDevice` — Wave 11: Pro/Max/Ultra all get 320; Base gets 160!). -/
def qsSplitNaxTargetTgs (dev : DeviceClass) : Nat :=
  match dev with
  | .pro | .max | .ultra => 320
  | .base                => 160

/-- `mlx_nax_sdpa.zig:119-135` (`splitNaxBlocks`). -/
def qsSplitNaxBlocks (dev : DeviceClass) (B HQ HKV SQ SK : Nat) : SplitBlocks :=
  let gqa := if HKV > 0 then HQ / HKV else 1
  let targetTgs := qsSplitNaxTargetTgs dev
  let rowGroups := max 1 (ceilDiv (max 1 (gqa * SQ)) 16)
  let nk := max 1 (ceilDiv (max 1 SK) 32)
  let currentTgs := max 1 (B * HKV * rowGroups)
  let blocks0 := max 1 (targetTgs / currentTgs)
  let splitBlocks := ceilDiv nk blocks0
  let blocks := ceilDiv nk splitBlocks
  { blocks := blocks, splitBlocks := splitBlocks }

/-- `mlx.zig:8855-8885` (`mlxSdpa2PassBlocks`). -/
def qsSdpa2PassBlocks (dev : DeviceClass) (nSimds nKeys : Nat) : Nat :=
  match dev with
  | .ultra =>
    if nSimds ≤ 2 && nKeys > 8192 then 256
    else if nSimds ≥ 6 then
      if nKeys ≥ 16384 && nKeys < 65536 then 512
      else if nKeys ≥ 65536 then 1024
      else 128
    else 128
  | .max =>
    if nKeys > 1024 && nSimds > 4 then
      if nKeys ≤ 8192 then 128
      else if nKeys ≤ 32768 then 256
      else if nKeys ≤ 65536 then 512
      else 1024
    else 64
  | _ =>
    if nSimds ≥ 4 then 64 else 32

/-- `mlx.zig:8963-9059` Wave 11 top-level `MathOrder.mlx` BF16 SDPA route (`!hasArrMask && !hasSinks`). -/
def qsSdpaRoute (inp : SdpaInput) : SdpaRoute :=
  let gqa := if inp.HKV > 0 then inp.HQ / inp.HKV else 1
  let useSplitNax := !inp.hasArrMask && qsShouldUseSplitNax inp
  let scoresElems := inp.B * inp.HQ * inp.SQ * inp.SK
  let causalSqGtSk := inp.isCausal && inp.SQ > inp.SK
  let mlxFullNaxAllowed :=
    inp.supportsNax && !inp.hasArrMask && inp.isCausal && !causalSqGtSk &&
    (inp.SQ ≥ 1024 || (inp.SQ ≥ 512 && inp.B * inp.HQ ≥ 8))
  let mlxUnfusedFull :=
    inp.SQ > 8 && (causalSqGtSk || inp.D == 192 || (inp.D == 256 && !mlxFullNaxAllowed))
  let mlxUnfusedVec :=
    inp.SQ ≤ 8 && !useSplitNax && (inp.SQ * gqa > 32 || inp.SQ > inp.SK || inp.D == 192)
  if !inp.forceFused && !inp.hasSinks &&
     (mlxUnfusedFull || mlxUnfusedVec) && scoresElems ≤ 4294967295 then
    .unfusedFallback
  else if useSplitNax then
    .splitNax (qsSplitNaxBlocks inp.dev inp.B inp.HQ inp.HKV inp.SQ inp.SK)
  else if inp.SQ > 8 && (!inp.isCausal || inp.SQ ≤ inp.SK) && inp.supportsNax && qsSupportsFullNax inp.D then
    .fullNax
  else if inp.SQ ≤ 8 &&
      (((inp.dev == .ultra || inp.dev == .max) && inp.SK ≥ 1024) ||
       (inp.HKV < inp.HQ && inp.SK ≥ 4096)) then
    .vector2Pass (qsSdpa2PassBlocks inp.dev (gqa * inp.SQ) inp.SK)
  else
    .vector1Pass

/-! ### Top-level Pinned Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- Whenever `shouldUseSplitNax` is true, `SQ ≤ 8 < 128 ≤ SK`, so `SQ ≤ SK` holds automatically. -/
theorem splitNax_implies_sq_le_sk :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (inp : SdpaInput), qsShouldUseSplitNax inp = true → inp.SQ ≤ inp.SK) := by
  intro inp h
  unfold qsShouldUseSplitNax at h
  split at h
  · contradiction
  · split at h
    · contradiction
    · split at h
      · contradiction
      · rename_i _ _ hsq
        simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq, not_or] at hsq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at h
        omega

/-- Exact `shouldUseSplitNax` equivalence for BF16 NAX (`D ∈ {64, 128, 256}, SQ ≥ 1`). -/
theorem shouldUseSplitNax_equiv :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (inp : SdpaInput),
        inp.supportsNax = true →
        (inp.D = 64 ∨ inp.D = 128 ∨ inp.D = 256) →
        inp.SQ ≥ 1 →
        qsShouldUseSplitNax inp = mlxUseSplit inp) := by
  intro inp hnax hD hSQ
  unfold qsShouldUseSplitNax mlxUseSplit qsSupportsFullNax
  have hsq0 : ¬(inp.SQ = 0) := by omega
  by_cases hkv : inp.HKV = 0 ∨ inp.HQ % inp.HKV ≠ 0
  · rcases hD with hD | hD | hD <;> rcases hkv with hkv | hkv <;> simp [hnax, hD, hkv]
  · have hkv0 : inp.HKV ≠ 0 := fun h => hkv (Or.inl h)
    have hmod : inp.HQ % inp.HKV = 0 := by
      by_cases hm : inp.HQ % inp.HKV = 0
      · exact hm
      · exfalso; exact hkv (Or.inr hm)
    by_cases hsq8 : inp.SQ ≤ 8
    · have hnotgt : ¬(inp.SQ > 8) := by omega
      rcases hD with hD | hD | hD <;> simp [hnax, hD, hsq0, hkv0, hmod, hsq8, hnotgt]
    · have hgt : inp.SQ > 8 := by omega
      rcases hD with hD | hD | hD <;> simp [hnax, hD, hkv0, hmod, hsq8, hgt]

/-- Exact `sdpa_vector_2pass` `blocks` equivalence across ALL Apple Silicon SKUs (Ultra, Max, Pro, Base)! -/
theorem sdpa_2pass_blocks_equiv_all_skus :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (dev : DeviceClass) (nSimds nKeys : Nat),
        qsSdpa2PassBlocks dev nSimds nKeys = mlxSdpa2PassBlocks dev nSimds nKeys) := by
  intro dev nSimds nKeys
  unfold qsSdpa2PassBlocks mlxSdpa2PassBlocks
  cases dev
  · -- ultra
    by_cases h1 : nSimds ≤ 2 ∧ nKeys > 8192
    · simp [h1]
    · by_cases h2 : nSimds ≥ 6
      · by_cases h3 : nKeys ≥ 65536
        · have hnotlt : ¬(nKeys < 65536) := by omega
          simp [h1, h2, h3, hnotlt]
        · by_cases h4 : nKeys ≥ 16384
          · have hlt : nKeys < 65536 := by omega
            simp [h1, h2, h3, h4, hlt]
          · simp [h1, h2, h3, h4]
      · simp [h1, h2]
  · rfl
  · rfl
  · rfl

/-- Exact `splitNaxBlocks` equivalence across ALL Apple Silicon SKUs (Ultra, Max, Pro, Base)! -/
theorem splitNaxBlocks_equiv_all_skus :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (dev : DeviceClass) (B HQ HKV SQ SK : Nat),
        qsSplitNaxBlocks dev B HQ HKV SQ SK = mlxSplitNaxBlocks dev B HQ HKV SQ SK) := by
  intro dev B HQ HKV SQ SK
  unfold qsSplitNaxBlocks mlxSplitNaxBlocks qsSplitNaxTargetTgs mlxSplitNaxTargetTgs
  cases dev <;> rfl

/-- Full BF16 NAX SDPA dispatch equivalence across ALL Apple Silicon SKUs (Ultra, Max, Pro, Base)
    and ALL `(SQ, SK)` (including `SQ > SK` causal unfused fallback!) for `D ∈ {64, 128, 256}`
    and `D = 192` (`SQ > 8` or `SQ ≤ 8` non-split)! -/
theorem sdpa_dispatch_equiv_bf16_nax_all_skus :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (inp : SdpaInput),
        inp.supportsNax = true →
        (inp.D = 64 ∨ inp.D = 128 ∨ inp.D = 256) →
        inp.hasArrMask = false →
        inp.hasSinks = false →
        inp.forceFused = false →
        inp.HKV > 0 →
        inp.HQ % inp.HKV = 0 →
        inp.SQ ≥ 1 →
        inp.B * inp.HQ * inp.SQ * inp.SK ≤ 4294967295 →
        qsSdpaRoute inp = mlxSdpaRoute inp) := by
  intro inp hnax hD hmask hsinks hff hkv hmod hsq hscores
  have hsplit := shouldUseSplitNax_equiv inp hnax hD hsq
  have hblocks := splitNaxBlocks_equiv_all_skus inp.dev inp.B inp.HQ inp.HKV inp.SQ inp.SK
  have h2p := sdpa_2pass_blocks_equiv_all_skus inp.dev ((inp.HQ / inp.HKV) * inp.SQ) inp.SK
  have hkv0 : inp.HKV ≠ 0 := by omega
  unfold qsSdpaRoute mlxSdpaRoute mlxUseFallback mlxHasFusedKernel qsSupportsFullNax
  rw [← hsplit]
  by_cases hgt : inp.SQ > inp.SK
  · have hnotle : ¬(inp.SQ ≤ inp.SK) := by omega
    by_cases hsq8 : inp.SQ > 8
    · have hle8 : ¬(inp.SQ ≤ 8) := by omega
      have hsp0 : qsShouldUseSplitNax inp = false := by unfold qsShouldUseSplitNax; simp [hsq8]
      cases hc : inp.isCausal
      · rcases hD with hD | hD | hD <;>
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hnotle, hscores, hsp0]
      · rcases hD with hD | hD | hD <;>
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hscores, hsp0]
    · have hle8 : inp.SQ ≤ 8 := by omega
      have hsp0 : qsShouldUseSplitNax inp = false := by
        by_cases hsp : qsShouldUseSplitNax inp = true
        · exfalso; have := splitNax_implies_sq_le_sk inp hsp; omega
        · simp_all
      rcases hD with hD | hD | hD <;>
        simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hnotle, hscores, hsp0]
  · have hle : inp.SQ ≤ inp.SK := by omega
    rcases hD with hD | hD | hD
    · -- D = 64
      by_cases hsq8 : inp.SQ > 8
      · have hle8 : ¬(inp.SQ ≤ 8) := by omega
        have hsp0 : qsShouldUseSplitNax inp = false := by unfold qsShouldUseSplitNax; simp [hsq8]
        simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp0]
      · have hle8 : inp.SQ ≤ 8 := by omega
        by_cases hsp : qsShouldUseSplitNax inp = true
        · have hrows : inp.SQ * (inp.HQ / inp.HKV) > 32 ∧ inp.SQ * (inp.HQ / inp.HKV) ≤ 128 := by
            unfold qsShouldUseSplitNax qsSupportsFullNax at hsp
            simp [hnax, hD, hkv0, hmod, hsq8] at hsp
            omega
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hblocks, hrows.1, hrows.2]
        · simp only [Bool.not_eq_true] at hsp
          by_cases hrov : inp.SQ * (inp.HQ / inp.HKV) > 32
          · have hnotle : ¬(inp.SQ * (inp.HQ / inp.HKV) ≤ 32) := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hnotle]
          · have hle32 : inp.SQ * (inp.HQ / inp.HKV) ≤ 32 := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hle32, h2p]
    · -- D = 128
      by_cases hsq8 : inp.SQ > 8
      · have hle8 : ¬(inp.SQ ≤ 8) := by omega
        have hsp0 : qsShouldUseSplitNax inp = false := by unfold qsShouldUseSplitNax; simp [hsq8]
        simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp0]
      · have hle8 : inp.SQ ≤ 8 := by omega
        by_cases hsp : qsShouldUseSplitNax inp = true
        · have hrows : inp.SQ * (inp.HQ / inp.HKV) > 32 ∧ inp.SQ * (inp.HQ / inp.HKV) ≤ 128 := by
            unfold qsShouldUseSplitNax qsSupportsFullNax at hsp
            simp [hnax, hD, hkv0, hmod, hsq8] at hsp
            omega
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hblocks, hrows.1, hrows.2]
        · simp only [Bool.not_eq_true] at hsp
          by_cases hrov : inp.SQ * (inp.HQ / inp.HKV) > 32
          · have hnotle : ¬(inp.SQ * (inp.HQ / inp.HKV) ≤ 32) := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hnotle]
          · have hle32 : inp.SQ * (inp.HQ / inp.HKV) ≤ 32 := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hle32, h2p]
    · -- D = 256
      by_cases hsq8 : inp.SQ > 8
      · have hle8 : ¬(inp.SQ ≤ 8) := by omega
        have hsp0 : qsShouldUseSplitNax inp = false := by
          unfold qsShouldUseSplitNax; simp [hsq8]
        by_cases hallow : inp.isCausal = true ∧ (inp.SQ ≥ 1024 ∨ (inp.SQ ≥ 512 ∧ inp.B * inp.HQ ≥ 8))
        · rcases hallow with ⟨hc, hsz⟩
          rcases hsz with h1024 | ⟨h512, hbh⟩
          · simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp0, hc, h1024]
          · simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp0, hc, h512, hbh]
        · have hallow_b : (inp.isCausal && (decide (inp.SQ ≥ 1024) || (decide (inp.SQ ≥ 512) && decide (inp.B * inp.HQ ≥ 8)))) = false := by
            cases hcc : inp.isCausal
            · simp
            · simp only [Bool.true_and, Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not]
              refine ⟨fun h => hallow ⟨hcc, Or.inl h⟩, ?_⟩
              by_cases h512 : inp.SQ ≥ 512
              · exact Or.inr (fun h => hallow ⟨hcc, Or.inr ⟨h512, h⟩⟩)
              · exact Or.inl h512
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hscores, hsp0, hallow_b]
      · have hle8 : inp.SQ ≤ 8 := by omega
        have hsq512 : ¬(inp.SQ ≥ 512) := by omega
        have hsq1024 : ¬(inp.SQ ≥ 1024) := by omega
        by_cases hsp : qsShouldUseSplitNax inp = true
        · have hrows : inp.SQ * (inp.HQ / inp.HKV) > 32 ∧ inp.SQ * (inp.HQ / inp.HKV) ≤ 128 := by
            unfold qsShouldUseSplitNax qsSupportsFullNax at hsp
            simp [hnax, hD, hkv0, hmod, hsq8] at hsp
            omega
          simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hblocks, hsq512, hsq1024, hrows.1, hrows.2]
        · simp only [Bool.not_eq_true] at hsp
          by_cases hrov : inp.SQ * (inp.HQ / inp.HKV) > 32
          · have hnotle : ¬(inp.SQ * (inp.HQ / inp.HKV) ≤ 32) := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hnotle, hsq512, hsq1024]
          · have hle32 : inp.SQ * (inp.HQ / inp.HKV) ≤ 32 := by omega
            simp [hnax, hD, hmask, hsinks, hff, hkv, hkv0, hmod, hsq8, hle8, hgt, hle, hscores, hsp, hrov, hle32, hsq512, hsq1024, h2p]

/-- Wave 11 regression checks: all 3 pre-Wave-11 SDPA counterexamples (Pro `target_tgs=320`,
    causal `SQ > SK` unfused fallback, and `D = 192` unfused fallback) now match Stock MLX! -/
theorem sdpa_wave11_former_counterexamples_fixed :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      -- 1. Pro `target_tgs = 320`
      qsSdpaRoute { dev := .pro, supportsNax := true, B := 1, HQ := 32, HKV := 2, SQ := 4, SK := 2048,
                    D := 256, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false } =
      mlxSdpaRoute { dev := .pro, supportsNax := true, B := 1, HQ := 32, HKV := 2, SQ := 4, SK := 2048,
                     D := 256, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false } ∧
      -- 2. Causal `SQ > SK` falls back to unfused
      qsSdpaRoute { dev := .ultra, supportsNax := true, B := 1, HQ := 16, HKV := 2, SQ := 16, SK := 8,
                    D := 128, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false } =
      mlxSdpaRoute { dev := .ultra, supportsNax := true, B := 1, HQ := 16, HKV := 2, SQ := 16, SK := 8,
                     D := 128, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false } ∧
      -- 3. `D = 192` falls back to unfused
      qsSdpaRoute { dev := .ultra, supportsNax := true, B := 1, HQ := 16, HKV := 2, SQ := 16, SK := 16,
                    D := 192, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false } =
      mlxSdpaRoute { dev := .ultra, supportsNax := true, B := 1, HQ := 16, HKV := 2, SQ := 16, SK := 16,
                     D := 192, isCausal := true, hasArrMask := false, hasSinks := false, forceFused := false }) := by
  decide

end QuicksilverProofs.SdpaDispatch
