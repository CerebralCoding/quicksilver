import QuicksilverProofs.GeneratedAlias

namespace QuicksilverProofs.Guards

-- Truth tables are independent of the Zig expression generator.
theorem pair_correct : ∀ a b c d : Bool,
    pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
theorem ext_correct : ∀ a b : Bool,
    ext a b = true ↔ a ∧ b := by decide
theorem kept_correct : ∀ a b c : Bool,
    kept a b c = true ↔ b ∧ c ∧ a := by decide

end QuicksilverProofs.Guards
