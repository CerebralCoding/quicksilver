/-
  Layout.lean — Unconditional formal equivalence of `isRowContiguous`,
  `isColContiguous`, and `mlx_contiguous(allow_col_major)` between Quicksilver Wave 11
  (`types.zig:210-220`, `mlx.zig:4427-4461`) and Stock MLX pinned to
  `Mlx_v0_33_0_266a9bd01` (`utils.h:197-216`, `array.cpp:174-176`,
  `backend/gpu/primitives.cpp:60-72`).
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.Layout

/-- Product of all dimensions (0D scalar has `elemCount [] = 1`). -/
def elemCount (shape : List Nat) : Nat :=
  shape.foldl (· * ·) 1

/-- Maximum dimension (0 for empty shape). -/
def maxDim (shape : List Nat) : Nat :=
  shape.foldl max 0

/-- Canonical row-contiguous strides (`types.zig:163-173`, `make_contiguous_strides`). -/
def makeRowContiguousStridesAux : List Nat → Int × List Int
  | [] => (1, [])
  | d :: ds =>
    let (nextStride, rest) := makeRowContiguousStridesAux ds
    (nextStride * Int.ofNat d, nextStride :: rest)

def makeRowContiguousStrides (shape : List Nat) : List Int :=
  (makeRowContiguousStridesAux shape).2

/-! ### Stock MLX `Mlx_v0_33_0_266a9bd01` faithful models -/

/-- Stock MLX `check_contiguity` row-contiguous pass (`mlx/backend/common/utils.h:201-208`).
    Walks `ri = ndim-1` down to `0`, requiring `strides[ri] == b_stride || shape[ri] == 1`. -/
def mlxRowContigLoop (pairsRev : List (Nat × Int)) (bStride : Int) (acc : Bool) : Bool :=
  match pairsRev with
  | [] => acc
  | (d, s) :: rest =>
    let ok := acc && (decide (s = bStride) || decide (d = 1))
    mlxRowContigLoop rest (bStride * Int.ofNat d) ok

def mlxIsRowContiguous (shape : List Nat) (strides : List Int) : Bool :=
  mlxRowContigLoop (shape.zip strides).reverse 1 true

/-- Stock MLX `check_contiguity` col-contiguous pass (`mlx/backend/common/utils.h:202-207`).
    Walks `i = 0` up to `ndim-1`, requiring `strides[i] == f_stride || shape[i] == 1`. -/
def mlxColContigLoop (pairs : List (Nat × Int)) (fStride : Int) (acc : Bool) : Bool :=
  match pairs with
  | [] => acc
  | (d, s) :: rest =>
    let ok := acc && (decide (s = fStride) || decide (d = 1))
    mlxColContigLoop rest (fStride * Int.ofNat d) ok

def mlxIsColContiguous (shape : List Nat) (strides : List Int) : Bool :=
  mlxColContigLoop (shape.zip strides) 1 true

/-- Stock MLX `array::set_data` col-contiguous formula (`mlx/array.cpp:175-176`). -/
def mlxSetDataColContiguous (shape : List Nat) : Bool :=
  let sz := elemCount shape
  decide (sz ≤ 1) || decide (sz = maxDim shape)

/-- Stock MLX `Contiguous::eval_gpu` aliasing decision (`mlx/backend/gpu/primitives.cpp:64-71`).
    Aliases (zero-copy `copy_shared_buffer`) iff `in.buffer_size() <= out.nbytes() + 16384`
    and `(row_contiguous || (allow_col_major && col_contiguous))`. -/
def mlxContiguousAliases
    (shape : List Nat) (strides : List Int)
    (inBufSize outNbytes : Nat) (allowColMajor : Bool) : Bool :=
  decide (inBufSize ≤ outNbytes + 16384) &&
    (mlxIsRowContiguous shape strides || (allowColMajor && mlxIsColContiguous shape strides))

/-! ### Quicksilver Wave 11 faithful models -/

/-- Quicksilver `Tensor.isRowContiguous` (`quicksilver/src/types.zig:210-220`):
    Walks `i = ndim-1` down to `0`: `if (shape[i] != 1 and strides[i] != expected) return false; expected *= shape[i];`. -/
def qsRowContigLoop (pairsRev : List (Nat × Int)) (expected : Int) : Bool :=
  match pairsRev with
  | [] => true
  | (d, s) :: rest =>
    if d != 1 && s != expected then false
    else qsRowContigLoop rest (expected * Int.ofNat d)

def qsIsRowContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsRowContigLoop (shape.zip strides).reverse 1

/-- Quicksilver `isColContiguous` (`quicksilver/src/mlx_compat/mlx.zig:4427-4436`):
    Walks `d = 0..ndim-1`: `if (dim != 1 and strides[d] != expected) return false; expected *= dim;`. -/
def qsColContigLoop (pairs : List (Nat × Int)) (expected : Int) : Bool :=
  match pairs with
  | [] => true
  | (d, s) :: rest =>
    if d != 1 && s != expected then false
    else qsColContigLoop rest (expected * Int.ofNat d)

def qsIsColContiguous (shape : List Nat) (strides : List Int) : Bool :=
  qsColContigLoop (shape.zip strides) 1

/-- Quicksilver `mlx_contiguous` aliasing decision (`quicksilver/src/mlx_compat/mlx.zig:4447-4461`):
    Checks `in_buf_len <= out_nbytes + 16384` and `(row_contiguous || (allow_col_major && col_contiguous))`. -/
def qsContiguousAliases
    (shape : List Nat) (strides : List Int)
    (inBufSize outNbytes : Nat) (allowColMajor : Bool) : Bool :=
  decide (inBufSize ≤ outNbytes + 16384) &&
    (qsIsRowContiguous shape strides || (allowColMajor && qsIsColContiguous shape strides))

/-! ### Helper lemmas for UNCONDITIONAL loop equivalence (ALL shapes, including 0-dim!) -/

private theorem mlxRowContigLoop_false (ps : List (Nat × Int)) (b : Int) :
    mlxRowContigLoop ps b false = false := by
  induction ps generalizing b with
  | nil => rfl
  | cons p rest ih =>
    simp [mlxRowContigLoop, ih]

private theorem mlxColContigLoop_false (ps : List (Nat × Int)) (f : Int) :
    mlxColContigLoop ps f false = false := by
  induction ps generalizing f with
  | nil => rfl
  | cons p rest ih =>
    simp [mlxColContigLoop, ih]

private theorem qsRowContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int) :
    qsRowContigLoop ps e = mlxRowContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    by_cases h1 : d = 1
    · subst h1
      simp [qsRowContigLoop, mlxRowContigLoop, ih]
    · by_cases hs : s = e
      · subst hs
        simp [qsRowContigLoop, mlxRowContigLoop, h1, ih]
      · simp [qsRowContigLoop, mlxRowContigLoop, h1, hs, mlxRowContigLoop_false]

private theorem qsColContigLoop_eq_mlx (ps : List (Nat × Int)) (e : Int) :
    qsColContigLoop ps e = mlxColContigLoop ps e true := by
  induction ps generalizing e with
  | nil => rfl
  | cons p rest ih =>
    rcases p with ⟨d, s⟩
    by_cases h1 : d = 1
    · subst h1
      simp [qsColContigLoop, mlxColContigLoop, ih]
    · by_cases hs : s = e
      · subst hs
        simp [qsColContigLoop, mlxColContigLoop, h1, ih]
      · simp [qsColContigLoop, mlxColContigLoop, h1, hs, mlxColContigLoop_false]

/-! ### Top-level Pinned Unconditional Equivalence Theorems (`Mlx_v0_33_0_266a9bd01`) -/

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes including 0D, 1D, zero-sized `[2, 0]`, singleton-dim,
    and arbitrary N-D): Quicksilver Wave 11 `Tensor.isRowContiguous` (`types.zig:210-220`)
    equals Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity` on every input! -/
theorem isRowContiguous_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        qsIsRowContiguous shape strides = mlxIsRowContiguous shape strides) := by
  intro shape strides
  unfold qsIsRowContiguous mlxIsRowContiguous
  exact qsRowContigLoop_eq_mlx (shape.zip strides).reverse 1

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes including 0D, 1D, zero-sized `[0, 2]`, singleton-dim,
    and arbitrary N-D): Quicksilver Wave 11 `isColContiguous` (`mlx.zig:4427-4436`)
    equals Stock MLX `Mlx_v0_33_0_266a9bd01` `check_contiguity` on every input! -/
theorem isColContiguous_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int),
        qsIsColContiguous shape strides = mlxIsColContiguous shape strides) := by
  intro shape strides
  unfold qsIsColContiguous mlxIsColContiguous
  exact qsColContigLoop_eq_mlx (shape.zip strides) 1

/-- UNCONDITIONAL EQUIVALENCE (ALL shapes, strides, and backing buffer sizes):
    Quicksilver Wave 11 `mlx_contiguous(allow_col_major)` (`mlx.zig:4447-4461`) makes the
    exact same alias-vs-copy decision as Stock MLX `Mlx_v0_33_0_266a9bd01` `Contiguous::eval_gpu`! -/
theorem contiguous_alias_equiv_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (shape : List Nat) (strides : List Int) (inBufSize outNbytes : Nat) (allowColMajor : Bool),
        qsContiguousAliases shape strides inBufSize outNbytes allowColMajor =
        mlxContiguousAliases shape strides inBufSize outNbytes allowColMajor) := by
  intro shape strides inBufSize outNbytes allowColMajor
  unfold qsContiguousAliases mlxContiguousAliases
  rw [isRowContiguous_equiv_all shape strides, isColContiguous_equiv_all shape strides]

/-- Concrete 0D, 1D, zero-dim (`[2, 0]`, `[0, 2]`), singleton-dim, 2D transposed, 4D, and
    `16384`-byte buffer-slack regression checks — all 3 pre-Wave-11 counterexamples now agree! -/
theorem layout_edge_cases_agree :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      qsIsRowContiguous [] [] = mlxIsRowContiguous [] [] ∧
      qsIsColContiguous [] [] = mlxIsColContiguous [] [] ∧
      qsIsRowContiguous [16] [2] = mlxIsRowContiguous [16] [2] ∧
      qsIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] =
        mlxIsRowContiguous [1, 8, 1, 4] [0, 4, 999, 1] ∧
      qsIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] =
        mlxIsColContiguous [1, 8, 1, 4] [999, 1, 0, 8] ∧
      qsIsColContiguous [2048, 256] [1, 2048] = true ∧
      mlxIsColContiguous [2048, 256] [1, 2048] = true ∧
      qsIsColContiguous [1, 16, 1, 256] (makeRowContiguousStrides [1, 16, 1, 256]) =
        mlxSetDataColContiguous [1, 16, 1, 256] ∧
      qsIsColContiguous [1, 1, 1, 256] (makeRowContiguousStrides [1, 1, 1, 256]) =
        mlxSetDataColContiguous [1, 1, 1, 256] ∧
      -- Former counterexamples 1, 2, 3 all now agree bit-for-bit:
      qsIsRowContiguous [2, 0] [0, 5] = mlxIsRowContiguous [2, 0] [0, 5] ∧
      qsIsColContiguous [0, 2] [1, 99] = mlxIsColContiguous [0, 2] [1, 99] ∧
      qsContiguousAliases [16, 32] [32, 1] 65536 1024 false =
        mlxContiguousAliases [16, 32] [32, 1] 65536 1024 false) := by
  decide

-- Token-major expert dispatch. The host checks that tokens * routes fits u32.
-- A shared input row is selected without materializing a tiled activation.
theorem expertRowBound (tokens routes row : Nat) (ht : 0 < tokens)
    (hr : 0 < routes) (h : row < tokens * routes) :
    row / (tokens * routes / tokens) < tokens := by
  rw [Nat.mul_div_cancel_left _ ht]
  exact (Nat.div_lt_iff_lt_mul hr).mpr h

-- A successful prefix append stays within the allocated sequence dimension.
theorem kvAppendBound (capacity used count : Nat) (hu : used ≤ capacity)
    (hc : count ≤ capacity - used) : used + count ≤ capacity := by
  omega

end QuicksilverProofs.Layout
