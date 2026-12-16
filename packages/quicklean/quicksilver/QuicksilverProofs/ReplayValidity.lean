import QuicksilverProofs.BarrierSoundness
namespace QuicksilverProofs.BarrierSoundness

theorem retained_write_rejected (bs : List Nat) (ws : List Bool) (ids : List Nat)
    (caps : List (Option Nat)) (ext kept : List Nat) (i : Nat)
    (hi : i < bs.length) (hw : ws[i]! = true) (hm : bs[i]! ∈ kept)
    (hc : (if i < caps.length then caps[i]! else none) ≠ some (bs[i]!)) :
    qsHasUnmodeledReplayAlias bs ws ids caps ext kept = true := by
  unfold qsHasUnmodeledReplayAlias
  rw [if_neg (show ¬(bs.length == 0) = true by simp only [beq_iff_eq]; omega)]
  apply List.any_eq_true.mpr
  refine ⟨i, List.mem_range.mpr hi, ?_⟩
  have h : kept.any (fun b => bs[i]! == b &&
      (if i < caps.length then caps[i]! else none) != some (bs[i]!)) = true := by
    exact List.any_eq_true.mpr ⟨bs[i]!, hm, by simp only [beq_self_eq_true, Bool.true_and, bne_iff_ne]; exact hc⟩
  simp only [Bool.or_eq_true]
  exact Or.inr (Bool.and_eq_true_iff.mpr ⟨hw, h⟩)

theorem pair_write_rejected (bs : List Nat) (ws : List Bool) (ids : List Nat)
    (caps : List (Option Nat)) (ext kept : List Nat) (i j : Nat)
    (hij : i < j) (hj : j < bs.length) (hb : bs[i]! = bs[j]!)
    (hw : (ws[i]! || ws[j]!) = true) (hd : ids[i]! ≠ ids[j]!) :
    qsHasUnmodeledReplayAlias bs ws ids caps ext kept = true := by
  unfold qsHasUnmodeledReplayAlias
  rw [if_neg (show ¬(bs.length == 0) = true by simp only [beq_iff_eq]; omega)]
  apply List.any_eq_true.mpr
  refine ⟨i, List.mem_range.mpr (by omega), ?_⟩
  simp only [Bool.or_eq_true]
  left
  left
  exact List.any_eq_true.mpr ⟨j, List.mem_range.mpr hj, by simp only [decide_eq_true hij, hb, beq_self_eq_true, hw, Bool.true_and, bne_iff_ne]; exact hd⟩

end QuicksilverProofs.BarrierSoundness
