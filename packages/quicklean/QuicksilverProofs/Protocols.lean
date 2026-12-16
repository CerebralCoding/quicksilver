import Std

namespace QuicksilverProofs.Protocols

-- Proposed single-recorder protocol. Each state is local to one ordered stream.
inductive Phase where
  | idle | recording | submitted | terminal
  deriving DecidableEq

inductive Event where
  | acquire | abort | commit | complete | retire
  deriving DecidableEq

def step : Phase → Event → Option Phase
  | .idle, .acquire => some .recording
  | .recording, .abort => some .idle
  | .recording, .commit => some .submitted
  | .submitted, .complete => some .terminal
  | .terminal, .retire => some .idle
  | _, _ => none

theorem no_double_commit : step .submitted .commit = none := rfl

theorem retire_after_completion (p : Phase) (q : Phase) (h : step p .retire = some q) :
    p = .terminal ∧ q = .idle := by
  cases p <;> simp [step] at h ⊢
  exact h.symm

-- A commit consumes a recording and appends the next signal. Natural numbers
-- assume no counter wrap. Signal encoding and completion are runtime obligations.
def advance (n : Nat) (p : Phase) (e : Event) : Nat :=
  match p, e with
  | .recording, .commit => n + 1
  | _, _ => n

theorem abort_preserves (n : Nat) : advance n .recording .abort = n := rfl
theorem signals_increase (n m : Nat) (h : n ≤ m) :
    n < advance m .recording .commit := by simp [advance]; omega

-- A generation switch is atomic in this model. Persistence and recovery
-- across a torn filesystem write require fault injection on the real store.
structure Generation where
  id : Nat
  complete : Bool

def activate (old candidate : Generation) (approved : Bool) : Generation :=
  if candidate.complete && approved then candidate else old

theorem activation_safe (old candidate : Generation) (approved : Bool)
    (h : old.complete = true) :
    (activate old candidate approved).complete = true := by
  unfold activate
  split
  · simp_all
  · exact h

theorem incomplete_preserves (old candidate : Generation) (approved : Bool)
    (h : candidate.complete = false) : activate old candidate approved = old := by
  simp [activate, h]

def mayBuild (approved : Option Nat) (identity : Nat) : Bool :=
  approved == some identity

theorem build_requires_exact_approval (approved : Option Nat) (identity : Nat) :
    mayBuild approved identity = true ↔ approved = some identity := by simp [mayBuild]

def pack (a b : BitVec 4) := a.zeroExtend 8 ||| (b.zeroExtend 8 <<< 4)
theorem nibble_roundtrip : ∀ a b : BitVec 4,
    (pack a b).truncate 4 = a ∧ ((pack a b >>> 4).truncate 4 = b) := by
  decide +kernel

-- Frozen mode returns an existing lock only if every required identity is pinned.
def frozen (required : List Nat) (lock : Option (List Nat)) : Option (List Nat) :=
  lock.bind fun pins => if required.all pins.contains then some pins else none

theorem frozen_preserves (required pins : List Nat) (lock : Option (List Nat))
    (h : frozen required lock = some pins) :
    lock = some pins ∧ ∀ i ∈ required, i ∈ pins := by
  cases lock with
  | none => simp [frozen] at h
  | some xs =>
    simp [frozen] at h
    obtain ⟨covers, rfl⟩ := h
    exact ⟨rfl, covers⟩

-- Lease roots and active roots both protect generations in this snapshot.
def collect (objects active leased : List Nat) :=
  objects.filter fun id => active.contains id || leased.contains id

theorem leases_survive (objects active leased : List Nat) (id : Nat)
    (ho : id ∈ objects) (hl : id ∈ leased) : id ∈ collect objects active leased := by
  simp [collect, ho, hl]

end QuicksilverProofs.Protocols
