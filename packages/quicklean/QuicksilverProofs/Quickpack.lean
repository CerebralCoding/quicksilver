import Std

namespace QuicksilverProofs.Quickpack

-- Digests are opaque identifiers. Order matters for patch application.
structure Pin where
  source : Nat
  adapter : Nat
  patches : List Nat
  buildInputs : Nat
  deriving DecidableEq

structure Lock where
  schema : Nat
  target : Nat
  graph : List (Pin × List Nat)
  deriving DecidableEq

-- The resolver supplies a canonical, closed graph. Invalid locks decode to none.
def offline (wanted : Lock) (disk : Option Lock) (cache : List Pin) : Bool :=
  decide (disk = some wanted) &&
    wanted.graph.all (fun entry => decide (entry.1 ∈ cache))

theorem offline_exact (wanted : Lock) (disk : Option Lock) (cache : List Pin) :
    offline wanted disk cache = true ↔
      disk = some wanted ∧ ∀ entry ∈ wanted.graph, entry.1 ∈ cache := by
  simp [offline]

structure Check where
  pin : Pin
  digestOK : Bool
  confined : Bool
  licensed : Bool
  script : Bool
  approval : Option Pin

def allowed (c : Check) : Bool :=
  c.digestOK && c.confined && c.licensed &&
    (!c.script || decide (c.approval = some c.pin))

theorem patch_revokes (c : Check) (old : Pin) (runs : c.script = true)
    (grant : c.approval = some old) (changed : old.patches ≠ c.pin.patches) :
    allowed c = false := by
  have diff : old ≠ c.pin := fun eq => changed (congrArg Pin.patches eq)
  simp [allowed, runs, grant, diff]

-- Staged generations are private. A durable switch captures the prior root.
-- A separate epoch prevents stale writes even after rollback to the same ID.
structure Roots where
  epoch : Nat
  active : Nat
  backup : Nat

structure Attempt where
  base : Nat
  candidate : Nat
  complete : Bool
  durable : Bool
  checks : List Check

def publish (r : Roots) (a : Attempt) : Roots :=
  if a.base = r.epoch ∧ a.complete = true ∧ a.durable = true ∧
      a.checks.all allowed = true then
    ⟨r.epoch + 1, a.candidate, r.active⟩
  else r

def rollback (r : Roots) : Roots := ⟨r.epoch + 1, r.backup, r.active⟩

theorem interrupted (r : Roots) (a : Attempt)
    (h : a.complete = false ∨ a.durable = false) : publish r a = r := by
  rcases h with h | h <;> simp [publish, h]

theorem switched (r : Roots) (a : Attempt) (h : publish r a ≠ r) :
    (publish r a).active = a.candidate ∧
    (rollback (publish r a)).active = r.active ∧
    (publish r a).epoch = r.epoch + 1 ∧
    ∀ c ∈ a.checks, c.digestOK = true ∧ c.confined = true ∧
      c.licensed = true ∧ (c.script = true → c.approval = some c.pin) := by
  by_cases ok : a.base = r.epoch ∧ a.complete = true ∧ a.durable = true ∧
      a.checks.all allowed = true
  · rw [publish, if_pos ok]
    have allOK : ∀ c ∈ a.checks, allowed c = true := by
      simpa only [List.all_eq_true] using ok.2.2.2
    refine ⟨rfl, rfl, rfl, ?_⟩
    intro c hc
    have good := allOK c hc
    simp only [allowed, Bool.and_eq_true] at good
    refine ⟨good.1.1.1, good.1.1.2, good.1.2, ?_⟩
    intro runs
    simpa [runs] using good.2
  · exact False.elim (h (by rw [publish, if_neg ok]))

theorem stale_after_rollback (r : Roots) (a b : Attempt)
    (success : publish r a ≠ r) (same : b.base = r.epoch) :
    let next := publish r a
    publish next b = next ∧ publish (rollback next) b = rollback next := by
  have ep := (switched r a success).2.2.1
  have stale : b.base ≠ (publish r a).epoch := by omega
  have older : b.base ≠ (rollback (publish r a)).epoch := by
    simp only [rollback]
    omega
  have rejected (s : Roots) (diff : b.base ≠ s.epoch) : publish s b = s := by
    unfold publish
    apply if_neg
    exact fun h => diff h.1
  exact ⟨rejected _ stale, rejected _ older⟩

-- Sweep only against a stable root snapshot including the offline rollback root.
def sweep (r : Roots) (pins leases objects : List Nat) : List Nat :=
  objects.filter fun id => decide (id ∈ r.active :: r.backup :: (pins ++ leases))

theorem protected_survive (r : Roots) (pins leases objects : List Nat) (id : Nat) :
    id ∈ sweep r pins leases objects ↔ id ∈ objects ∧
      (id = r.active ∨ id = r.backup ∨ id ∈ pins ∨ id ∈ leases) := by
  simp [sweep]

end QuicksilverProofs.Quickpack
