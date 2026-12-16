import QuicksilverProofs.GeneratedMathOrder

namespace QuicksilverProofs.MathOrder

-- Rounding bias 2^19-1 plus the retained low bit implements ties to even.
theorem fp8_nearest_even (x : Nat) :
    roundMantissa x = x / 1048576 +
      (if x % 1048576 > 524288 ∨ (x % 1048576 = 524288 ∧ x / 1048576 % 2 = 1)
       then 1 else 0) := by
  unfold roundMantissa
  split <;> omega

theorem fp8_normal_roundtrip (mag : Nat) (lo : 8 ≤ mag) (hi : mag < 126) :
    roundMantissa ((mag + 960) * 1048576) - 960 = mag ∧
    (mag + 960) * 1048576 + 524288 < 2^32 := by
  unfold roundMantissa
  omega

theorem thread_count (w : Nat) :
    threads w = if w ≤ 6656 then ((w + 7) / 8 + 31) / 32 * 32 else 1024 := by
  unfold threads
  split <;> omega

-- MLX rounds the lane count up to a full SIMD group after dividing by eight.
theorem dispatch_order (w : Nat) (hw : 0 < w) (small : w ≤ 6656) :
    ((w + 7) / 8 + 31) / 32 * 32 = (w + 255) / 256 * 32 ∧
    0 < (w + 255) / 256 * 32 ∧ (w + 255) / 256 * 32 ≤ 1024 ∧
    w ≤ (w + 255) / 256 * 32 * 8 := by omega

theorem lane_order (pass threads tid reads i : Nat) :
    pass * (threads * reads) + tid * reads + i =
    tid * reads + (pass * (threads * reads) + i) := by omega

-- Single-pass MLX loads padding into registers before subtracting the mean.
-- Looped MLX skips those entries entirely. Preserve even the padded operations.
variable {α : Type} (op : Arithmetic α)

theorem variance_order (xs : List (Option α)) (single : Bool) (m init : α) :
    xs.foldl (fun s x => if x.isSome || single then
      squareStep op s (op.sub (x.getD m) m) else s) init =
    xs.foldl (fun s x => match x with
      | some v => op.add s (op.mul (op.sub v m) (op.sub v m))
      | none => if single then op.add s (op.mul (op.sub m m) (op.sub m m)) else s) init := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih]
    cases x <;> cases single <;> rfl

-- No associativity, distributivity, exact arithmetic or lossless casts assumed.
-- sum and ss denote the results of the two ordered threadgroup reductions.
theorem layer_order (sum ss width eps scale bias x : α) :
    affine op scale x (meanStep op sum width)
      (inverse op ss width eps) bias =
    op.add (op.mul scale (op.T (op.mul (op.sub x (op.div sum width))
      (op.rsqrt (op.add (op.div ss width) eps))))) bias := by rfl

theorem cast_position_matters :
    affine (α := Nat) ⟨Nat.add, Nat.sub, Nat.mul, Nat.div, (fun n => n / 2), id, id⟩ 3 5 0 1 0 ≠
      (3 * (5 - 0) * 1) / 2 := by decide

-- Each component is (state, gate, key, query). Use the updated state for projection.
abbrev Cell (α : Type) := α × α × α × α

theorem gated_order (xs : List (Cell α)) (v beta zero : α) :
    (let kv := xs.foldl (fun s c => dotStep op s (decay op c.1 c.2.1) c.2.2.1) zero
     let d := correction op v kv beta
     xs.foldl (fun s c => project op s
       (update op (decay op c.1 c.2.1) c.2.2.1 d) c.2.2.2) zero) =
    (let kv := xs.foldl (fun s c => op.add s (op.mul (op.mul c.1 c.2.1) c.2.2.1)) zero
     xs.foldl (fun s c => op.add s (op.mul (op.add (op.mul c.1 c.2.1)
        (op.mul c.2.2.1 (op.mul (op.sub v kv) beta))) c.2.2.2)) zero) := by rfl


-- Serial K accumulation. List.range' denotes the half-open segment in ascending order.
theorem segment_order (start count : Nat) (a b : Nat → α) (zero : α) :
    (List.range' start count).foldl (fun s j => segmentStep op s (a j) (b j)) zero =
    (List.range' start count).foldl (fun s j => op.add s (op.mul (a j) (b j))) zero := by rfl

theorem masked_order (acc a l b r : α) :
    maskedStep op acc a l b r = op.add acc (op.mul (op.mul a l) (op.mul b r)) := by rfl

theorem quant_order (xs : List (α × α)) (zero : α) :
    xs.foldl (fun s x => quantStep op s x.1 x.2) zero =
    xs.foldl (fun s x => op.add s (op.mul x.1 x.2)) zero := by rfl

theorem dense_decode_order (scale enc val : α) :
    op.T (decodeValue op (decodeScale op scale enc) val) =
    op.T (op.mul (op.div scale enc) val) := by rfl

theorem packed_nibble (j : Nat) : j / 8 * 32 + j % 8 * 4 = j * 4 ∧
    j % 8 * 4 + 4 ≤ 32 := by omega

theorem packed_byte (j : Nat) : j / 4 * 32 + j % 4 * 8 = j * 8 ∧
    j % 4 * 8 + 8 ≤ 32 := by omega

-- Compare both compiler-derived Metal epilogues to the executable Zig reference.
-- Keep the independent specification so synchronized drift also fails.
theorem rms_order (w x inv total width eps : α) :
    rmsScale op w x inv = zigRmsScale op w x inv ∧
    rmsVectorScale op w x inv = zigRmsScale op w x inv ∧
    rmsScale op w x (rmsInv op total width eps) =
    op.mul w (op.T (op.mul x (op.rsqrt (op.add (op.div total width) eps)))) := by exact ⟨rfl, rfl, rfl⟩

theorem rope_order (x y c s : α) :
    (rotateLeft op x y c s, rotateRight op x y c s) =
    (op.T (op.sub (op.mul x c) (op.mul y s)), op.T (op.add (op.mul x s) (op.mul y c))) := by rfl

theorem softmax_order (x maxval inv : α) :
    softScale op (softExp op x maxval) inv =
    op.T (op.mul (op.ex (op.sub x maxval)) inv) := by rfl

theorem attention_order (rows : List (α × α × α)) (initial : α × α) :
    rows.foldl (fun a r => (attentionSum op a.1 r.1 r.2.1,
      attentionValue op a.2 r.1 r.2.1 r.2.2)) initial =
    rows.foldl (fun a r => (op.add (op.mul a.1 r.1) r.2.1,
      op.add (op.mul a.2 r.1) (op.mul r.2.1 r.2.2))) initial := by rfl

theorem gemv_order (pairs : List (α × α)) (zero : α) :
    gemvDistances = [16,8,4,2,1] ∧
    pairs.foldl (fun a p => gemvStep op a p.1 p.2) zero =
    pairs.foldl (fun a p => op.add a (op.mul p.1 p.2)) zero := by exact ⟨rfl,rfl⟩

theorem qmm_order (acc x q scale bias : α) :
    qmmDistances = [4,2,1] ∧
    qmmStep op acc x (affineWeight op q scale bias) =
    op.add (op.mul x (op.add (op.mul q scale) bias)) acc := by exact ⟨rfl,rfl⟩

theorem threefry_schedule :
    hostRotations = [13,15,26,6,17,29,16,24] ∧ metalRotations = hostRotations := by
  exact ⟨rfl,rfl⟩

-- Word i in either half recovers its counter pair. Odd tails have no second word.
theorem counter_pair (n i : Nat) (hi : i < n) :
    let split := n / 2 + n % 2
    let lane := i % split
    lane < split ∧ (if i < split then lane = i else lane + split = i ∧ lane < n / 2) := by
  dsimp
  split
  · rw [Nat.mod_eq_of_lt (by omega : i < n / 2 + n % 2)]
    omega
  · rw [Nat.mod_eq_sub_mod (by omega : n / 2 + n % 2 ≤ i)]
    rw [Nat.mod_eq_of_lt (by omega : i - (n / 2 + n % 2) < n / 2 + n % 2)]
    omega

end QuicksilverProofs.MathOrder
