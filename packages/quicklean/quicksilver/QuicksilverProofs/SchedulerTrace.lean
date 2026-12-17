import QuicksilverProofs.SchedulerProtocol

namespace QuicksilverProofs.SchedulerTrace

open QuicksilverProofs.SchedulerProtocol

inductive TraceOp where
  | acquire
  | abort
  | commit
  | complete
  | retire
  | reset
  deriving DecidableEq, Repr

/-- One recorded scheduler event carrying ticket, slot, generation, event values
    and terminal status for trace replay verification. -/
structure TraceRecord where
  op : TraceOp
  slot : Slot
  gen : Nat
  waitValue : Nat
  signalValue : Nat
  terminal : TerminalStatus
  deriving DecidableEq, Repr

structure TraceError where
  eventIndex : Nat
  reason : StepError
  deriving DecidableEq, Repr

inductive TraceResult (α : Type) where
  | ok (value : α)
  | error (err : TraceError)
  deriving DecidableEq, Repr

def parseOp : String → Option TraceOp
  | "acquire" => some .acquire
  | "abort" => some .abort
  | "commit" => some .commit
  | "complete" => some .complete
  | "retire" => some .retire
  | "reset" => some .reset
  | _ => none

def parseSlot : String → Option Slot
  | "0" => some .s0
  | "1" => some .s1
  | _ => none

def parseTerminal : String → Option TerminalStatus
  | "none" => some .none
  | "completed" => some .completed
  | "failed" => some .failed
  | _ => none

/-- Parse one 6-column TSV record: `op\tslot\tgen\twait\tsignal\tterminal`. -/
def parseRecordFields (fields : List String) : Option TraceRecord :=
  match fields with
  | [opS, slotS, genS, waitS, sigS, termS] =>
    match parseOp opS, parseSlot slotS, genS.toNat?, waitS.toNat?, sigS.toNat?, parseTerminal termS with
    | some op, some slot, some gen, some waitV, some sigV, some term =>
      some
        { op := op
        , slot := slot
        , gen := gen
        , waitValue := waitV
        , signalValue := sigV
        , terminal := term }
    | _, _, _, _, _, _ => none
  | _ => none

def recordToEvent (st : State) (r : TraceRecord) : StepResult Event :=
  match r.op with
  | .acquire =>
    if r.terminal = .none then
      .ok (.acquire { slot := r.slot, gen := r.gen, waitValue := r.waitValue, signalValue := r.signalValue })
    else .error .invalidTerminalStatus
  | .abort =>
    if r.terminal = .none then
      .ok (.abort { slot := r.slot, gen := r.gen, waitValue := r.waitValue, signalValue := r.signalValue })
    else .error .invalidTerminalStatus
  | .commit =>
    if r.terminal = .none then
      .ok (.commit { slot := r.slot, gen := r.gen, waitValue := r.waitValue, signalValue := r.signalValue })
    else .error .invalidTerminalStatus
  | .complete =>
    let ss := st.getSlot r.slot
    if r.gen = ss.gen then
      if r.signalValue = ss.signalValue then
        match r.terminal with
        | .completed => .ok (.complete r.slot true)
        | .failed => .ok (.complete r.slot false)
        | .none => .error .invalidTerminalStatus
      else .error .signalMismatch
    else .error .generationMismatch
  | .retire =>
    let ss := st.getSlot r.slot
    if r.gen = ss.gen then
      if r.signalValue = ss.signalValue then
        if r.terminal = ss.terminal then .ok (.retire r.slot)
        else .error .invalidTerminalStatus
      else .error .signalMismatch
    else .error .generationMismatch
  | .reset =>
    if r.terminal = .none then .ok .reset
    else .error .invalidTerminalStatus

def stepRecord (st : State) (r : TraceRecord) : StepResult State :=
  match recordToEvent st r with
  | .error err => .error err
  | .ok ev => step st ev

def replayTraceAux (idx : Nat) (st : State) : List TraceRecord → TraceResult State
  | [] => .ok st
  | r :: rest =>
    match stepRecord st r with
    | .ok st' => replayTraceAux (idx + 1) st' rest
    | .error err => .error { eventIndex := idx, reason := err }

def replayTrace (st : State) (trace : List TraceRecord) : TraceResult State :=
  replayTraceAux 0 st trace

theorem stepRecord_preserves_wellFormed (st st' : State) (r : TraceRecord)
    (hwf : WellFormed st) (h : stepRecord st r = .ok st') : WellFormed st' := by
  unfold stepRecord at h
  cases hev : recordToEvent st r with
  | error err => simp [hev] at h
  | ok ev =>
    simp [hev] at h
    exact step_preserves_wellFormed st ev st' hwf h

theorem replayTraceAux_preserves_wellFormed (trace : List TraceRecord) (idx : Nat) (st st' : State)
    (hwf : WellFormed st) (h : replayTraceAux idx st trace = .ok st') : WellFormed st' := by
  induction trace generalizing idx st with
  | nil =>
    simp only [replayTraceAux] at h
    injection h with hst
    subst hst
    exact hwf
  | cons r rest ih =>
    simp only [replayTraceAux] at h
    cases hs : stepRecord st r with
    | error err => simp [hs] at h
    | ok st1 =>
      simp [hs] at h
      exact ih (idx + 1) st1 (stepRecord_preserves_wellFormed st st1 r hwf hs) h

theorem replayTrace_sound (trace : List TraceRecord) (st' : State)
    (h : replayTrace State.init trace = .ok st') :
    WellFormed st' ∧ SignalsUnique st'.emittedSignals ∧ st'.committedTimeline ≤ maxTimeline := by
  have hwf := replayTraceAux_preserves_wellFormed trace 0 State.init st' init_wellFormed h
  exact ⟨hwf, strictlyDecreasing_unique st'.emittedSignals hwf.signalsDecreasing, hwf.timelineBounded⟩

/-! ### L3 Vertical Slice Traces (`docs/LEAN-EPIC.md`) -/

/-- Corrected trace with two acquisitions before the first commit: slot 0 is
    explicitly aborted before slot 1 acquires and commits, followed by an
    overlapped slot 0 commit while slot 1 is still in flight. -/
def correctedTwoAcquireTrace : List TraceRecord :=
  [ { op := .acquire,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .abort,    slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire,  slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,   slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire,  slot := .s0, gen := 2, waitValue := 1, signalValue := 2, terminal := .none }
  , { op := .commit,   slot := .s0, gen := 2, waitValue := 1, signalValue := 2, terminal := .none }
  , { op := .complete, slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .completed }
  , { op := .retire,   slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .completed }
  , { op := .complete, slot := .s0, gen := 2, waitValue := 1, signalValue := 2, terminal := .completed }
  , { op := .retire,   slot := .s0, gen := 2, waitValue := 1, signalValue := 2, terminal := .completed } ]

/-- Unfixed double acquisition before the first commit (no abort between acquires). -/
def doubleAcquireUnabortedTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire, slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none } ]

/-- Second commit repeats signal value 1 instead of advancing to 2. -/
def repeatedSignalTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire, slot := .s1, gen := 1, waitValue := 1, signalValue := 2, terminal := .none }
  , { op := .commit,  slot := .s1, gen := 1, waitValue := 1, signalValue := 1, terminal := .none } ]

/-- Attempting to retire an in-flight slot before terminal GPU completion. -/
def prematureRetireTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .retire,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none } ]

/-- Acquiring again after a failed GPU completion without resetting the timeline. -/
def poisonedReuseTrace : List TraceRecord :=
  [ { op := .acquire,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,   slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .complete, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .failed }
  , { op := .retire,   slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .failed }
  , { op := .acquire,  slot := .s1, gen := 1, waitValue := 1, signalValue := 2, terminal := .none } ]

/-- Recovering from GPU failure by retiring all work and resetting to a fresh timeline. -/
def poisonedResetRecoveryTrace : List TraceRecord :=
  [ { op := .acquire,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,   slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .complete, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .failed }
  , { op := .retire,   slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .failed }
  , { op := .reset,    slot := .s0, gen := 0, waitValue := 0, signalValue := 0, terminal := .none }
  , { op := .acquire,  slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,   slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none } ]

/-- Acquiring when the `u64` timeline has reached `maxTimeline` (`2^64 - 1`). -/
def maxTimelineState : State :=
  { State.init with committedTimeline := maxTimeline }

def overflowAcquireTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := maxTimeline, signalValue := maxTimeline + 1, terminal := .none } ]

/-- Double-committing the same ticket after it has already been submitted. -/
def doubleCommitTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,  slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none } ]

/-- Attempting to commit a stale ticket from an earlier generation on slot 0. -/
def staleTicketTrace : List TraceRecord :=
  [ { op := .acquire, slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .abort,   slot := .s0, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire, slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .commit,  slot := .s1, gen := 1, waitValue := 0, signalValue := 1, terminal := .none }
  , { op := .acquire, slot := .s0, gen := 2, waitValue := 1, signalValue := 2, terminal := .none }
  , { op := .commit,  slot := .s0, gen := 1, waitValue := 1, signalValue := 2, terminal := .none } ]

theorem vertical_slice_corrected_accepted :
    replayTrace State.init correctedTwoAcquireTrace = .ok
      { slot0 := { phase := .idle, gen := 2, signalValue := 0, terminal := .none }
      , slot1 := { phase := .idle, gen := 1, signalValue := 0, terminal := .none }
      , nextSlot := .s1
      , committedTimeline := 2
      , poisoned := false
      , emittedSignals := [2, 1] } := by
  decide

theorem vertical_slice_double_acquire_rejected :
    replayTrace State.init doubleAcquireUnabortedTrace =
      .error { eventIndex := 1, reason := .recordingAlreadyActive } := by
  decide

theorem vertical_slice_repeated_signal_rejected :
    replayTrace State.init repeatedSignalTrace =
      .error { eventIndex := 3, reason := .signalMismatch } := by
  decide

theorem vertical_slice_premature_retire_rejected :
    replayTrace State.init prematureRetireTrace =
      .error { eventIndex := 2, reason := .notTerminal } := by
  decide

theorem vertical_slice_poisoned_reuse_rejected :
    replayTrace State.init poisonedReuseTrace =
      .error { eventIndex := 4, reason := .timelinePoisoned } := by
  decide

theorem vertical_slice_reset_recovery_accepted :
    replayTrace State.init poisonedResetRecoveryTrace = .ok
      { slot0 := { phase := .idle, gen := 1, signalValue := 0, terminal := .none }
      , slot1 := { phase := .inflight, gen := 1, signalValue := 1, terminal := .none }
      , nextSlot := .s0
      , committedTimeline := 1
      , poisoned := false
      , emittedSignals := [1] } := by
  decide

theorem vertical_slice_overflow_rejected :
    replayTrace maxTimelineState overflowAcquireTrace =
      .error { eventIndex := 0, reason := .timelineOverflow } := by
  decide

theorem vertical_slice_double_commit_rejected :
    replayTrace State.init doubleCommitTrace =
      .error { eventIndex := 2, reason := .slotNotRecording } := by
  decide

theorem vertical_slice_stale_ticket_rejected :
    replayTrace State.init staleTicketTrace =
      .error { eventIndex := 5, reason := .generationMismatch } := by
  decide

end QuicksilverProofs.SchedulerTrace
