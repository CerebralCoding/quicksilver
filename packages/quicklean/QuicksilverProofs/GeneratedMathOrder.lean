namespace QuicksilverProofs.MathOrder
structure Arithmetic (α : Type) where
  add : α → α → α
  sub : α → α → α
  mul : α → α → α
  div : α → α → α
  T : α → α
  rsqrt : α → α
  ex : α → α

variable {α : Type}
def threads (w : Nat) := if w ≤ 6656 then (w + 255) / 256 * 32 else 1024
def hostRotations : List Nat := [13, 15, 26, 6, 17, 29, 16, 24]
def zigRmsScale (op : Arithmetic α) (w x inv : α) := (op.mul w (op.T (op.mul x inv)))
def metalRotations : List Nat := [13, 15, 26, 6, 17, 29, 16, 24]
def affineWeight (op : Arithmetic α) (q s_row b_row : α) := (op.add (op.mul q s_row) b_row)
def qmmStep (op : Arithmetic α) (acc x_row wv : α) := (op.add (op.mul x_row wv) acc)
def qmmDistances : List Nat := [4, 2, 1]
def attentionSum (op : Arithmetic α) (sum_exp_score factor exp_score : α) := (op.add (op.mul sum_exp_score factor) exp_score)
def attentionValue (op : Arithmetic α) (o factor exp_score v_row : α) := (op.add (op.mul o factor) (op.mul exp_score v_row))
def roundMantissa (x : Nat) := (x + 524287 + x / 1048576 % 2) / 1048576
def decay (op : Arithmetic α) (h g : α) := (op.mul h g)
def dotStep (op : Arithmetic α) (kv h k : α) := (op.add kv (op.mul h k))
def correction (op : Arithmetic α) (v kv beta : α) := (op.mul (op.sub v kv) beta)
def update (op : Arithmetic α) (h k delta : α) := (op.add h (op.mul k delta))
def project (op : Arithmetic α) (result h q : α) := (op.add result (op.mul h q))
def meanStep (op : Arithmetic α) (sum width : α) := (op.div sum width)
def squareStep (op : Arithmetic α) (ss d : α) := (op.add ss (op.mul d d))
def inverse (op : Arithmetic α) (ss width eps : α) := (op.rsqrt (op.add (op.div ss width) eps))
def affine (op : Arithmetic α) (scale x mean inv bias : α) := (op.add (op.mul scale (op.T (op.mul (op.sub x mean) inv))) bias)
def segmentStep (op : Arithmetic α) (acc a b : α) := (op.add acc (op.mul a b))
def maskedStep (op : Arithmetic α) (acc a l b r : α) := (op.add acc (op.mul (op.mul a l) (op.mul b r)))
def decodeScale (op : Arithmetic α) (scale enc : α) := (op.div scale enc)
def decodeValue (op : Arithmetic α) (decoded val : α) := (op.mul decoded val)
def quantStep (op : Arithmetic α) (acc x w : α) := (op.add acc (op.mul x w))
def rmsInv (op : Arithmetic α) (total width eps : α) := (op.rsqrt (op.add (op.div total width) eps))
def rmsScale (op : Arithmetic α) (w x_row inv_rms : α) := (op.mul w (op.T (op.mul x_row inv_rms)))
def rmsVectorScale (op : Arithmetic α) (wv cached_x inv_rms : α) := (op.mul wv (op.T (op.mul cached_x inv_rms)))
def gemvStep (op : Arithmetic α) (acc w_row x_row : α) := (op.add acc (op.mul w_row x_row))
def gemvDistances : List Nat := [16, 8, 4, 2, 1]
def rotateLeft (op : Arithmetic α) (x0a x0b c0 s0 : α) := (op.T (op.sub (op.mul x0a c0) (op.mul x0b s0)))
def rotateRight (op : Arithmetic α) (x0a x0b c0 s0 : α) := (op.T (op.add (op.mul x0a s0) (op.mul x0b c0)))
def softExp (op : Arithmetic α) (ld maxval : α) := (op.ex (op.sub ld maxval))
def softScale (op : Arithmetic α) (ld normalizer : α) := (op.T (op.mul ld normalizer))
-- Audited source spans SHA-256 4df28dec33c13720c795363d0ba3e8fb75956d93c2f7f428fb4d911b58c01236
end QuicksilverProofs.MathOrder
