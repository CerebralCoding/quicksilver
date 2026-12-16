/-
  HwPrimitives.lean — Non-associative IEEE-754 / BF16 expression-tree AST (`ExprTree`)
  and opaque Apple Silicon / Metal hardware primitives.

  CRITICAL DESIGN INVARIANT:
  - ZERO associativity, commutativity, or distributivity axioms are introduced on
    floating-point operations (`f32Add`, `f32Mul`, `f32Fma`, `simdSum`, `naxMatmul2d`, ...).
  - Therefore, proving two kernels produce equal `ExprTree`s (and hence equal hardware
    values `eval env e1 = eval env e2`) guarantees strict 0-ULP floating-point reduction
    order preservation (bit-for-bit identical under `MTLMathModeSafe` / `.precise`).
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.Hw

/-- Opaque carrier for IEEE-754 binary32 (`float`) bit patterns (zero algebraic axioms). -/
structure HwF32 where
  private mk ::
  private bits : UInt32
  deriving Inhabited

/-- Opaque carrier for IEEE/Brain float16 (`bfloat16_t`) bit patterns. -/
structure HwBf16 where
  private mk ::
  private bits : UInt16
  deriving Inhabited

/-- Opaque carrier for 8-bit signed integer (`int8_t`) values. -/
structure HwI8 where
  private mk ::
  private bits : Int8
  deriving Inhabited

/-- Opaque carrier for a 16x16 NAX cooperative accumulator tile (`float`). -/
structure HwNaxTile where
  private mk ::
  private tag : Unit
  deriving Inhabited

-- Opaque Apple Silicon / IEEE-754 hardware instructions (ZERO algebraic axioms!).
noncomputable section
opaque hwF32Zero       : HwF32
opaque hwF32One        : HwF32
opaque hwF32NegInf     : HwF32
opaque hwF32FiniteMin  : HwF32
opaque hwF32OfNat      : Nat → HwF32
opaque hwF32OfInt      : Int → HwF32
opaque hwF32Add        : HwF32 → HwF32 → HwF32
opaque hwF32Sub        : HwF32 → HwF32 → HwF32
opaque hwF32Mul        : HwF32 → HwF32 → HwF32
opaque hwF32Div        : HwF32 → HwF32 → HwF32
opaque hwF32Neg        : HwF32 → HwF32
opaque hwF32Abs        : HwF32 → HwF32
opaque hwF32Rint       : HwF32 → HwF32
opaque hwF32Fma        : HwF32 → HwF32 → HwF32 → HwF32
opaque hwF32Max        : HwF32 → HwF32 → HwF32
opaque hwF32Min        : HwF32 → HwF32 → HwF32
opaque hwBf16ToF32     : HwBf16 → HwF32
opaque hwF32ToBf16     : HwF32 → HwBf16
opaque hwBf16Mul       : HwBf16 → HwBf16 → HwBf16
opaque hwF32ToI8       : HwF32 → HwI8
opaque hwI8ToF32       : HwI8 → HwF32
opaque hwFastExp       : HwF32 → HwF32
opaque hwExpF32        : HwF32 → HwF32
opaque hwExp2F32       : HwF32 → HwF32
opaque hwLogF32        : HwF32 → HwF32
opaque hwFastCos       : HwF32 → HwF32
opaque hwFastSin       : HwF32 → HwF32
opaque hwPreciseRsqrt  : HwF32 → HwF32
opaque hwSimdSum       : List HwF32 → HwF32
opaque hwSimdSumBf16   : List HwBf16 → HwBf16
opaque hwSimdMax       : List HwF32 → HwF32
opaque hwSimdShuffleDown : HwF32 → Nat → HwF32
opaque hwSimdShuffleXor  : HwF32 → Nat → HwF32
opaque hwDot4          : HwF32 → HwF32 → HwF32 → HwF32 →
                         HwF32 → HwF32 → HwF32 → HwF32 → HwF32
opaque hwNaxMatmul2d   : Nat → Nat → Nat → Bool → Bool →
                         List HwBf16 → List HwBf16 → HwNaxTile → HwNaxTile
opaque hwNaxInt8Matmul2d : Nat → Nat → Nat →
                           List HwI8 → List HwI8 → HwNaxTile → HwNaxTile

/-- Symbolic buffer/slot identifier for inputs in an `ExprTree`. -/
structure MemRef where
  bufId : Nat
  idx   : Nat
  deriving DecidableEq, Repr

/-- Non-associative IEEE-754 / BF16 expression-tree AST.
    Two kernels produce bit-identical results whenever their constructed `ExprTree`s
    are syntactically equal (preserving exact parenthesization, casts, and FMA vs mul+add). -/
inductive ExprTree where
  | loadBf16        (ref : MemRef)
  | loadF32         (ref : MemRef)
  | loadU8          (ref : MemRef)
  | loadU16         (ref : MemRef)
  | constF32Zero
  | constF32One
  | constF32PosInf
  | constF32NegInf
  | constF32FiniteMin
  | constF32NaN
  | constBf16Zero
  | constBf16PosInf
  | constBf16NegInf
  | constBf16FiniteMin
  | constBf16NaN
  | constF32Nat     (n : Nat)
  | constF32Int     (i : Int)
  | paramF32        (name : String)
  | f32Add          (a b : ExprTree)
  | f32Sub          (a b : ExprTree)
  | f32Mul          (a b : ExprTree)
  | f32Div          (a b : ExprTree)
  | f32Neg          (a : ExprTree)
  | f32Abs          (a : ExprTree)
  | f32Rint         (a : ExprTree)
  | f32Fma          (a b c : ExprTree)
  | f32Max          (a b : ExprTree)
  | f32Min          (a b : ExprTree)
  | bf16ToF32       (a : ExprTree)
  | f32ToBf16       (a : ExprTree)
  | bf16Mul         (a b : ExprTree)
  | bf16Add         (a b : ExprTree)
  | bf16Sub         (a b : ExprTree)
  | bf16Max         (a b : ExprTree)
  | bitAnd          (a : ExprTree) (mask : Nat)
  | u8ToF32         (a : ExprTree)
  | u16ToF32        (a : ExprTree)
  | f32ToI8         (a : ExprTree)
  | i8ToF32         (a : ExprTree)
  | fastExp         (a : ExprTree)
  | fastExp2        (a : ExprTree)
  | expF32          (a : ExprTree)
  | exp2F32         (a : ExprTree)
  | logF32          (a : ExprTree)
  | fastCos         (a : ExprTree)
  | fastSin         (a : ExprTree)
  | stdCos          (a : ExprTree)
  | stdSin          (a : ExprTree)
  | preciseRsqrt    (a : ExprTree)
  | stdRsqrt        (a : ExprTree)
  | dot4            (a0 a1 a2 a3 b0 b1 b2 b3 : ExprTree)
  | simdSumF32      (lanes : List ExprTree)
  | simdSumBf16     (lanes : List ExprTree)
  | simdMaxF32      (lanes : List ExprTree)
  | simdMaxBf16     (lanes : List ExprTree)
  | simdShuffleDown (a : ExprTree) (delta : Nat)
  | simdShuffleXor  (a : ExprTree) (mask : Nat)
  | selectCond      (cond a b : ExprTree)
  | eqZeroF32       (a : ExprTree)
  | eqOneF32        (a : ExprTree)
  | eqPosInfF32     (a : ExprTree)
  | isNaNF32        (a : ExprTree)
  | orBool          (a b : ExprTree)
  | gtZeroF32       (a : ExprTree)
  | eqMaxF32        (a : ExprTree)
  | isInfF32        (a : ExprTree)
  | eqFiniteMinF32  (a : ExprTree)
  | eqInfOrNegInf   (minV maxV : ExprTree)
  | naxAccumStep    (tm tn bk : Nat) (transA transB : Bool)
                    (tileA tileB : List ExprTree) (acc : ExprTree)
  | naxInt8Step     (tm tn bk : Nat)
                    (tileA tileB : List ExprTree) (acc : ExprTree)
  | naxDynStep      (tm tn : Nat) (transA transB : Bool)
                    (tileA tileB : List ExprTree) (acc : ExprTree)
  deriving Repr

/-- Evaluation environment for opaque hardware semantics of `ExprTree`. -/
structure HwEnv where
  readBf16 : MemRef → HwBf16
  readF32  : MemRef → HwF32
  readU8   : MemRef → Nat
  param    : String → HwF32

/-- Opaque semantic interpretation of `ExprTree` (uses only uninterpreted hardware ops). -/
opaque evalExpr : HwEnv → ExprTree → HwF32
end

/-- Fundamental soundness principle: syntactically equal non-associative `ExprTree`s
    always evaluate to bit-for-bit identical hardware values in every environment. -/
theorem evalExpr_congr {env : HwEnv} {e1 e2 : ExprTree} (h : e1 = e2) :
    evalExpr env e1 = evalExpr env e2 := by
  rw [h]

/-- Left-fold helper preserving exact sequential floating-point accumulation order. -/
def foldAccum (init : ExprTree) (step : ExprTree → Nat → ExprTree) (n : Nat) : ExprTree :=
  (List.range n).foldl step init

/-- Exact halving `simd_shuffle_down` butterfly reduction (`off = kLanes/2, ..., 1`). -/
def simdHalvingDown (laneExpr : Nat → ExprTree) (kLanes : Nat) : ExprTree :=
  match kLanes with
  | 32 =>
    let s16 (l : Nat) := ExprTree.f32Add (laneExpr l) (ExprTree.simdShuffleDown (laneExpr (l + 16)) 16)
    let s8  (l : Nat) := ExprTree.f32Add (s16 l) (ExprTree.simdShuffleDown (s16 (l + 8)) 8)
    let s4  (l : Nat) := ExprTree.f32Add (s8 l)  (ExprTree.simdShuffleDown (s8 (l + 4)) 4)
    let s2  (l : Nat) := ExprTree.f32Add (s4 l)  (ExprTree.simdShuffleDown (s4 (l + 2)) 2)
    ExprTree.f32Add (s2 0) (ExprTree.simdShuffleDown (s2 1) 1)
  | 16 =>
    let s8  (l : Nat) := ExprTree.f32Add (laneExpr l) (ExprTree.simdShuffleDown (laneExpr (l + 8)) 8)
    let s4  (l : Nat) := ExprTree.f32Add (s8 l)  (ExprTree.simdShuffleDown (s8 (l + 4)) 4)
    let s2  (l : Nat) := ExprTree.f32Add (s4 l)  (ExprTree.simdShuffleDown (s4 (l + 2)) 2)
    ExprTree.f32Add (s2 0) (ExprTree.simdShuffleDown (s2 1) 1)
  | 8 =>
    let s4  (l : Nat) := ExprTree.f32Add (laneExpr l) (ExprTree.simdShuffleDown (laneExpr (l + 4)) 4)
    let s2  (l : Nat) := ExprTree.f32Add (s4 l)  (ExprTree.simdShuffleDown (s4 (l + 2)) 2)
    ExprTree.f32Add (s2 0) (ExprTree.simdShuffleDown (s2 1) 1)
  | _ => laneExpr 0

/-- Exact `simd_shuffle_xor` reduction over `lanes` (`o = 1, 2, 4` for `lanes = 8`). -/
def simdXorReduce8 (op : ExprTree → ExprTree → ExprTree) (x : ExprTree) : ExprTree :=
  let s1 := op x  (ExprTree.simdShuffleXor x 1)
  let s2 := op s1 (ExprTree.simdShuffleXor s1 2)
  op s2 (ExprTree.simdShuffleXor s2 4)

/-- Structural AST node counter for `ExprTree` (purely syntactic, zero FP axioms). -/
def exprSize : ExprTree → Nat
  | .loadBf16 _ | .loadF32 _ | .loadU8 _ | .loadU16 _
  | .constF32Zero | .constF32One | .constF32PosInf | .constF32NegInf | .constF32FiniteMin | .constF32NaN
  | .constBf16Zero | .constBf16PosInf | .constBf16NegInf | .constBf16FiniteMin | .constBf16NaN
  | .constF32Nat _ | .constF32Int _ | .paramF32 _ => 1
  | .f32Neg a | .f32Abs a | .f32Rint a | .bf16ToF32 a | .f32ToBf16 a
  | .bitAnd a _ | .u8ToF32 a | .u16ToF32 a | .f32ToI8 a | .i8ToF32 a
  | .fastExp a | .fastExp2 a | .expF32 a | .exp2F32 a | .logF32 a
  | .fastCos a | .fastSin a | .stdCos a | .stdSin a
  | .preciseRsqrt a | .stdRsqrt a
  | .simdShuffleDown a _ | .simdShuffleXor a _
  | .eqZeroF32 a | .eqOneF32 a | .eqPosInfF32 a | .isNaNF32 a
  | .gtZeroF32 a | .eqMaxF32 a | .isInfF32 a | .eqFiniteMinF32 a =>
    1 + exprSize a
  | .f32Add a b | .f32Sub a b | .f32Mul a b | .f32Div a b
  | .f32Max a b | .f32Min a b | .bf16Mul a b | .bf16Add a b | .bf16Sub a b | .bf16Max a b
  | .orBool a b | .eqInfOrNegInf a b =>
    1 + exprSize a + exprSize b
  | .f32Fma a b c | .selectCond a b c =>
    1 + exprSize a + exprSize b + exprSize c
  | .dot4 a0 a1 a2 a3 b0 b1 b2 b3 =>
    1 + exprSize a0 + exprSize a1 + exprSize a2 + exprSize a3 +
        exprSize b0 + exprSize b1 + exprSize b2 + exprSize b3
  | .simdSumF32 xs | .simdSumBf16 xs | .simdMaxF32 xs | .simdMaxBf16 xs =>
    1 + exprSizeList xs
  | .naxAccumStep _ _ _ _ _ a b acc | .naxInt8Step _ _ _ a b acc | .naxDynStep _ _ _ _ a b acc =>
    1 + exprSizeList a + exprSizeList b + exprSize acc
where
  exprSizeList : List ExprTree → Nat
    | [] => 0
    | x :: xs => exprSize x + exprSizeList xs

end QuicksilverProofs.Hw
