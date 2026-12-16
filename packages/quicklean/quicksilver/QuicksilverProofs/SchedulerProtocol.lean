import Std

namespace QuicksilverProofs.SchedulerProtocol

/-- Maximum `u64` GPU shared-event timeline value (`2^64 - 1`). -/
def maxTimeline : Nat := 18446744073709551615

inductive Slot where
  | s0
  | s1
  deriving DecidableEq, Repr

def Slot.flip : Slot → Slot
  | .s0 => .s1
  | .s1 => .s0

inductive TerminalStatus where
  | none
  | completed
  | failed
  deriving DecidableEq, Repr

def TerminalStatus.isTerminal : TerminalStatus → Bool
  | .none => false
  | .completed => true
  | .failed => true

inductive SlotPhase where
  | idle
  | recording
  | inflight
  | completed
  | failed
  deriving DecidableEq, Repr

structure Ticket where
  slot : Slot
  gen : Nat
  waitValue : Nat
  signalValue : Nat
  deriving DecidableEq, Repr

structure SlotState where
  phase : SlotPhase
  gen : Nat
  signalValue : Nat
  terminal : TerminalStatus
  deriving DecidableEq, Repr

def SlotState.init : SlotState :=
  { phase := .idle, gen := 0, signalValue := 0, terminal := .none }

structure State where
  slot0 : SlotState
  slot1 : SlotState
  nextSlot : Slot
  committedTimeline : Nat
  poisoned : Bool
  emittedSignals : List Nat
  deriving DecidableEq, Repr

def State.init : State :=
  { slot0 := SlotState.init
  , slot1 := SlotState.init
  , nextSlot := .s0
  , committedTimeline := 0
  , poisoned := false
  , emittedSignals := [] }

def State.getSlot (st : State) : Slot → SlotState
  | .s0 => st.slot0
  | .s1 => st.slot1

def State.setSlot (st : State) (s : Slot) (ss : SlotState) : State :=
  match s with
  | .s0 => { st with slot0 := ss }
  | .s1 => { st with slot1 := ss }

def State.hasActiveRecording (st : State) : Bool :=
  (st.slot0.phase == .recording) || (st.slot1.phase == .recording)

inductive StepError where
  | timelinePoisoned
  | recordingAlreadyActive
  | slotNotIdle
  | slotNotRecording
  | slotNotInflight
  | notTerminal
  | timelineOverflow
  | slotMismatch
  | generationMismatch
  | waitMismatch
  | signalMismatch
  | invalidTerminalStatus
  | activeWorkRemaining
  deriving DecidableEq, Repr

inductive StepResult (α : Type) where
  | ok (value : α)
  | error (err : StepError)
  deriving DecidableEq, Repr

inductive Event where
  | acquire (ticket : Ticket)
  | abort (ticket : Ticket)
  | commit (ticket : Ticket)
  | complete (slot : Slot) (succeeded : Bool)
  | retire (slot : Slot)
  | reset
  deriving DecidableEq, Repr

/-- Single-step transition for the 2-slot ping-pong scheduler with one active
    recording per ordered timeline, `u64` overflow protection, and failure poisoning. -/
def step (st : State) (ev : Event) : StepResult State :=
  match ev with
  | .acquire t =>
    if st.poisoned = true then .error .timelinePoisoned
    else if st.hasActiveRecording = true then .error .recordingAlreadyActive
    else if t.slot = st.nextSlot then
      let ss := st.getSlot t.slot
      if ss.phase = .idle then
        if st.committedTimeline < maxTimeline then
          if t.gen = ss.gen + 1 then
            if t.waitValue = st.committedTimeline then
              if t.signalValue = st.committedTimeline + 1 then
                let ss' : SlotState :=
                  { phase := .recording
                  , gen := t.gen
                  , signalValue := t.signalValue
                  , terminal := .none }
                let st1 := st.setSlot t.slot ss'
                .ok { st1 with nextSlot := t.slot.flip }
              else .error .signalMismatch
            else .error .waitMismatch
          else .error .generationMismatch
        else .error .timelineOverflow
      else .error .slotNotIdle
    else .error .slotMismatch
  | .abort t =>
    let ss := st.getSlot t.slot
    if ss.phase = .recording then
      if t.gen = ss.gen then
        if t.signalValue = ss.signalValue then
          let ss' : SlotState :=
            { phase := .idle
            , gen := ss.gen
            , signalValue := 0
            , terminal := .none }
          .ok (st.setSlot t.slot ss')
        else .error .signalMismatch
      else .error .generationMismatch
    else .error .slotNotRecording
  | .commit t =>
    if st.poisoned = true then .error .timelinePoisoned
    else
      let ss := st.getSlot t.slot
      if ss.phase = .recording then
        if t.gen = ss.gen then
          if st.committedTimeline < maxTimeline then
            if t.waitValue = st.committedTimeline then
              if t.signalValue = st.committedTimeline + 1 then
                if t.signalValue = ss.signalValue then
                  let ss' : SlotState :=
                    { phase := .inflight
                    , gen := ss.gen
                    , signalValue := t.signalValue
                    , terminal := .none }
                  let st1 := st.setSlot t.slot ss'
                  .ok { st1 with
                        committedTimeline := t.signalValue
                      , emittedSignals := t.signalValue :: st.emittedSignals }
                else .error .signalMismatch
              else .error .signalMismatch
            else .error .waitMismatch
          else .error .timelineOverflow
        else .error .generationMismatch
      else .error .slotNotRecording
  | .complete s succeeded =>
    let ss := st.getSlot s
    if ss.phase = .inflight then
      if succeeded = true then
        let ss' : SlotState := { ss with phase := .completed, terminal := .completed }
        .ok (st.setSlot s ss')
      else
        let ss' : SlotState := { ss with phase := .failed, terminal := .failed }
        let st1 := st.setSlot s ss'
        .ok { st1 with poisoned := true }
    else .error .slotNotInflight
  | .retire s =>
    let ss := st.getSlot s
    if ss.terminal.isTerminal = true then
      if ss.phase = .completed then
        .ok (st.setSlot s { phase := .idle, gen := ss.gen, signalValue := 0, terminal := .none })
      else if ss.phase = .failed then
        .ok (st.setSlot s { phase := .idle, gen := ss.gen, signalValue := 0, terminal := .none })
      else .error .notTerminal
    else .error .notTerminal
  | .reset =>
    if st.slot0.phase = .idle then
      if st.slot1.phase = .idle then
        .ok { st with
              committedTimeline := 0
            , poisoned := false
            , emittedSignals := [] }
      else .error .activeWorkRemaining
    else .error .activeWorkRemaining

def replay (st : State) : List Event → StepResult State
  | [] => .ok st
  | ev :: rest =>
    match step st ev with
    | .ok st' => replay st' rest
    | .error err => .error err

def SignalsUnique (sigs : List Nat) : Prop :=
  sigs.Pairwise (· ≠ ·)

structure WellFormed (st : State) : Prop where
  timelineBounded : st.committedTimeline ≤ maxTimeline
  signalsBounded : ∀ sig ∈ st.emittedSignals, sig ≤ st.committedTimeline
  signalsDecreasing : st.emittedSignals.Pairwise (· > ·)
  exclusiveRecording : st.slot0.phase = .recording → st.slot1.phase ≠ .recording
  slot0RecordingSignal : st.slot0.phase = .recording → st.slot0.signalValue = st.committedTimeline + 1
  slot1RecordingSignal : st.slot1.phase = .recording → st.slot1.signalValue = st.committedTimeline + 1
  slot0Terminal : st.slot0.terminal.isTerminal = true ↔ st.slot0.phase = .completed ∨ st.slot0.phase = .failed
  slot1Terminal : st.slot1.terminal.isTerminal = true ↔ st.slot1.phase = .completed ∨ st.slot1.phase = .failed

private theorem not_hasActiveRecording_slots {st : State} (h : st.hasActiveRecording ≠ true) :
    st.slot0.phase ≠ .recording ∧ st.slot1.phase ≠ .recording := by
  unfold State.hasActiveRecording at h
  cases h0 : st.slot0.phase <;> cases h1 : st.slot1.phase <;> simp [h0, h1] at h ⊢

theorem init_wellFormed : WellFormed State.init :=
  { timelineBounded := Nat.zero_le _
  , signalsBounded := fun _ h => by cases h
  , signalsDecreasing := List.Pairwise.nil
  , exclusiveRecording := fun h => by cases h
  , slot0RecordingSignal := fun h => by cases h
  , slot1RecordingSignal := fun h => by cases h
  , slot0Terminal := by simp [State.init, SlotState.init, TerminalStatus.isTerminal]
  , slot1Terminal := by simp [State.init, SlotState.init, TerminalStatus.isTerminal] }

theorem step_preserves_wellFormed (st : State) (ev : Event) (st' : State)
    (hwf : WellFormed st) (h : step st ev = .ok st') : WellFormed st' := by
  cases ev with
  | acquire t =>
    simp only [step] at h
    by_cases hpois : st.poisoned = true
    · rw [if_pos hpois] at h; cases h
    rw [if_neg hpois] at h
    by_cases hrec : st.hasActiveRecording = true
    · rw [if_pos hrec] at h; cases h
    rw [if_neg hrec] at h
    by_cases hslot : t.slot = st.nextSlot
    · rw [if_pos hslot] at h
      dsimp only at h
      by_cases hidle : (st.getSlot t.slot).phase = .idle
      · rw [if_pos hidle] at h
        by_cases hlt : st.committedTimeline < maxTimeline
        · rw [if_pos hlt] at h
          by_cases hgen : t.gen = (st.getSlot t.slot).gen + 1
          · rw [if_pos hgen] at h
            by_cases hwait : t.waitValue = st.committedTimeline
            · rw [if_pos hwait] at h
              by_cases hsig : t.signalValue = st.committedTimeline + 1
              · rw [if_pos hsig] at h
                injection h with hst
                subst hst
                have ⟨h0nr, h1nr⟩ := not_hasActiveRecording_slots hrec
                cases ht : t.slot with
                | s0 =>
                  dsimp only [State.setSlot]
                  exact
                    { timelineBounded := hwf.timelineBounded
                    , signalsBounded := hwf.signalsBounded
                    , signalsDecreasing := hwf.signalsDecreasing
                    , exclusiveRecording := fun _ => h1nr
                    , slot0RecordingSignal := fun _ => hsig
                    , slot1RecordingSignal := fun h1 => False.elim (h1nr h1)
                    , slot0Terminal := by simp [TerminalStatus.isTerminal]
                    , slot1Terminal := hwf.slot1Terminal }
                | s1 =>
                  dsimp only [State.setSlot]
                  exact
                    { timelineBounded := hwf.timelineBounded
                    , signalsBounded := hwf.signalsBounded
                    , signalsDecreasing := hwf.signalsDecreasing
                    , exclusiveRecording := fun h0 => False.elim (h0nr h0)
                    , slot0RecordingSignal := fun h0 => False.elim (h0nr h0)
                    , slot1RecordingSignal := fun _ => hsig
                    , slot0Terminal := hwf.slot0Terminal
                    , slot1Terminal := by simp [TerminalStatus.isTerminal] }
              · rw [if_neg hsig] at h; cases h
            · rw [if_neg hwait] at h; cases h
          · rw [if_neg hgen] at h; cases h
        · rw [if_neg hlt] at h; cases h
      · rw [if_neg hidle] at h; cases h
    · rw [if_neg hslot] at h; cases h
  | abort t =>
    simp only [step] at h
    dsimp only at h
    by_cases hrec : (st.getSlot t.slot).phase = .recording
    · rw [if_pos hrec] at h
      by_cases hgen : t.gen = (st.getSlot t.slot).gen
      · rw [if_pos hgen] at h
        by_cases hsig : t.signalValue = (st.getSlot t.slot).signalValue
        · rw [if_pos hsig] at h
          injection h with hst
          subst hst
          cases ht : t.slot with
          | s0 =>
            dsimp only [State.setSlot]
            exact
              { timelineBounded := hwf.timelineBounded
              , signalsBounded := hwf.signalsBounded
              , signalsDecreasing := hwf.signalsDecreasing
              , exclusiveRecording := fun h0 => by cases h0
              , slot0RecordingSignal := fun h0 => by cases h0
              , slot1RecordingSignal := hwf.slot1RecordingSignal
              , slot0Terminal := by simp [TerminalStatus.isTerminal]
              , slot1Terminal := hwf.slot1Terminal }
          | s1 =>
            dsimp only [State.setSlot]
            exact
              { timelineBounded := hwf.timelineBounded
              , signalsBounded := hwf.signalsBounded
              , signalsDecreasing := hwf.signalsDecreasing
              , exclusiveRecording := fun _ h1 => by cases h1
              , slot0RecordingSignal := hwf.slot0RecordingSignal
              , slot1RecordingSignal := fun h1 => by cases h1
              , slot0Terminal := hwf.slot0Terminal
              , slot1Terminal := by simp [TerminalStatus.isTerminal] }
        · rw [if_neg hsig] at h; cases h
      · rw [if_neg hgen] at h; cases h
    · rw [if_neg hrec] at h; cases h
  | commit t =>
    simp only [step] at h
    by_cases hpois : st.poisoned = true
    · rw [if_pos hpois] at h; cases h
    rw [if_neg hpois] at h
    dsimp only at h
    by_cases hrec : (st.getSlot t.slot).phase = .recording
    · rw [if_pos hrec] at h
      by_cases hgen : t.gen = (st.getSlot t.slot).gen
      · rw [if_pos hgen] at h
        by_cases hlt : st.committedTimeline < maxTimeline
        · rw [if_pos hlt] at h
          by_cases hwait : t.waitValue = st.committedTimeline
          · rw [if_pos hwait] at h
            by_cases hsig : t.signalValue = st.committedTimeline + 1
            · rw [if_pos hsig] at h
              by_cases hss : t.signalValue = (st.getSlot t.slot).signalValue
              · rw [if_pos hss] at h
                injection h with hst
                subst hst
                have htb : t.signalValue ≤ maxTimeline := by omega
                have hsb : ∀ sig ∈ t.signalValue :: st.emittedSignals, sig ≤ t.signalValue := by
                  intro sig hmem
                  rcases List.mem_cons.mp hmem with rfl | htail
                  · exact Nat.le_refl _
                  · have := hwf.signalsBounded sig htail
                    omega
                have hsd : (t.signalValue :: st.emittedSignals).Pairwise (· > ·) :=
                  List.Pairwise.cons
                    (fun sig hmem => by have := hwf.signalsBounded sig hmem; omega)
                    hwf.signalsDecreasing
                cases ht : t.slot with
                | s0 =>
                  rw [ht] at hrec
                  have h1nr : st.slot1.phase ≠ .recording := hwf.exclusiveRecording hrec
                  dsimp only [State.setSlot]
                  exact
                    { timelineBounded := htb
                    , signalsBounded := hsb
                    , signalsDecreasing := hsd
                    , exclusiveRecording := fun h0 => by cases h0
                    , slot0RecordingSignal := fun h0 => by cases h0
                    , slot1RecordingSignal := fun h1 => False.elim (h1nr h1)
                    , slot0Terminal := by simp [TerminalStatus.isTerminal]
                    , slot1Terminal := hwf.slot1Terminal }
                | s1 =>
                  rw [ht] at hrec
                  have h0nr : st.slot0.phase ≠ .recording := fun h0 => hwf.exclusiveRecording h0 hrec
                  dsimp only [State.setSlot]
                  exact
                    { timelineBounded := htb
                    , signalsBounded := hsb
                    , signalsDecreasing := hsd
                    , exclusiveRecording := fun h0 => False.elim (h0nr h0)
                    , slot0RecordingSignal := fun h0 => False.elim (h0nr h0)
                    , slot1RecordingSignal := fun h1 => by cases h1
                    , slot0Terminal := hwf.slot0Terminal
                    , slot1Terminal := by simp [TerminalStatus.isTerminal] }
              · rw [if_neg hss] at h; cases h
            · rw [if_neg hsig] at h; cases h
          · rw [if_neg hwait] at h; cases h
        · rw [if_neg hlt] at h; cases h
      · rw [if_neg hgen] at h; cases h
    · rw [if_neg hrec] at h; cases h
  | complete s succeeded =>
    simp only [step] at h
    dsimp only at h
    by_cases hinf : (st.getSlot s).phase = .inflight
    · rw [if_pos hinf] at h
      by_cases hok : succeeded = true
      · rw [if_pos hok] at h
        injection h with hst
        subst hst
        cases s with
        | s0 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun h0 => by cases h0
            , slot0RecordingSignal := fun h0 => by cases h0
            , slot1RecordingSignal := hwf.slot1RecordingSignal
            , slot0Terminal := by simp [TerminalStatus.isTerminal]
            , slot1Terminal := hwf.slot1Terminal }
        | s1 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun _ h1 => by cases h1
            , slot0RecordingSignal := hwf.slot0RecordingSignal
            , slot1RecordingSignal := fun h1 => by cases h1
            , slot0Terminal := hwf.slot0Terminal
            , slot1Terminal := by simp [TerminalStatus.isTerminal] }
      · rw [if_neg hok] at h
        injection h with hst
        subst hst
        cases s with
        | s0 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun h0 => by cases h0
            , slot0RecordingSignal := fun h0 => by cases h0
            , slot1RecordingSignal := hwf.slot1RecordingSignal
            , slot0Terminal := by simp [TerminalStatus.isTerminal]
            , slot1Terminal := hwf.slot1Terminal }
        | s1 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun _ h1 => by cases h1
            , slot0RecordingSignal := hwf.slot0RecordingSignal
            , slot1RecordingSignal := fun h1 => by cases h1
            , slot0Terminal := hwf.slot0Terminal
            , slot1Terminal := by simp [TerminalStatus.isTerminal] }
    · rw [if_neg hinf] at h; cases h
  | retire s =>
    simp only [step] at h
    dsimp only at h
    by_cases hterm : (st.getSlot s).terminal.isTerminal = true
    · rw [if_pos hterm] at h
      by_cases hcomp : (st.getSlot s).phase = .completed
      · rw [if_pos hcomp] at h
        injection h with hst
        subst hst
        cases s with
        | s0 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun h0 => by cases h0
            , slot0RecordingSignal := fun h0 => by cases h0
            , slot1RecordingSignal := hwf.slot1RecordingSignal
            , slot0Terminal := by simp [TerminalStatus.isTerminal]
            , slot1Terminal := hwf.slot1Terminal }
        | s1 =>
          dsimp only [State.setSlot]
          exact
            { timelineBounded := hwf.timelineBounded
            , signalsBounded := hwf.signalsBounded
            , signalsDecreasing := hwf.signalsDecreasing
            , exclusiveRecording := fun _ h1 => by cases h1
            , slot0RecordingSignal := hwf.slot0RecordingSignal
            , slot1RecordingSignal := fun h1 => by cases h1
            , slot0Terminal := hwf.slot0Terminal
            , slot1Terminal := by simp [TerminalStatus.isTerminal] }
      · rw [if_neg hcomp] at h
        by_cases hfail : (st.getSlot s).phase = .failed
        · rw [if_pos hfail] at h
          injection h with hst
          subst hst
          cases s with
          | s0 =>
            dsimp only [State.setSlot]
            exact
              { timelineBounded := hwf.timelineBounded
              , signalsBounded := hwf.signalsBounded
              , signalsDecreasing := hwf.signalsDecreasing
              , exclusiveRecording := fun h0 => by cases h0
              , slot0RecordingSignal := fun h0 => by cases h0
              , slot1RecordingSignal := hwf.slot1RecordingSignal
              , slot0Terminal := by simp [TerminalStatus.isTerminal]
              , slot1Terminal := hwf.slot1Terminal }
          | s1 =>
            dsimp only [State.setSlot]
            exact
              { timelineBounded := hwf.timelineBounded
              , signalsBounded := hwf.signalsBounded
              , signalsDecreasing := hwf.signalsDecreasing
              , exclusiveRecording := fun _ h1 => by cases h1
              , slot0RecordingSignal := hwf.slot0RecordingSignal
              , slot1RecordingSignal := fun h1 => by cases h1
              , slot0Terminal := hwf.slot0Terminal
              , slot1Terminal := by simp [TerminalStatus.isTerminal] }
        · rw [if_neg hfail] at h; cases h
    · rw [if_neg hterm] at h; cases h
  | reset =>
    simp only [step] at h
    by_cases h0 : st.slot0.phase = .idle
    · rw [if_pos h0] at h
      by_cases h1 : st.slot1.phase = .idle
      · rw [if_pos h1] at h
        injection h with hst
        subst hst
        exact
          { timelineBounded := Nat.zero_le _
          , signalsBounded := fun _ hm => by cases hm
          , signalsDecreasing := List.Pairwise.nil
          , exclusiveRecording := fun hr => by rw [h0] at hr; cases hr
          , slot0RecordingSignal := fun hr => by rw [h0] at hr; cases hr
          , slot1RecordingSignal := fun hr => by rw [h1] at hr; cases hr
          , slot0Terminal := hwf.slot0Terminal
          , slot1Terminal := hwf.slot1Terminal }
      · rw [if_neg h1] at h; cases h
    · rw [if_neg h0] at h; cases h

theorem replay_preserves_wellFormed (trace : List Event) (st st' : State)
    (hwf : WellFormed st) (h : replay st trace = .ok st') : WellFormed st' := by
  induction trace generalizing st with
  | nil =>
    simp only [replay] at h
    injection h with hst
    subst hst
    exact hwf
  | cons ev rest ih =>
    simp only [replay] at h
    cases hs : step st ev with
    | error err => simp [hs] at h
    | ok st1 =>
      simp [hs] at h
      exact ih st1 (step_preserves_wellFormed st ev st1 hwf hs) h

theorem strictlyDecreasing_unique (sigs : List Nat) (h : sigs.Pairwise (· > ·)) :
    SignalsUnique sigs := by
  induction h with
  | nil => exact List.Pairwise.nil
  | cons hgt _ ih =>
    exact List.Pairwise.cons (fun b hb => by have := hgt b hb; omega) ih

theorem trace_signals_unique (trace : List Event) (st' : State)
    (h : replay State.init trace = .ok st') : SignalsUnique st'.emittedSignals :=
  strictlyDecreasing_unique st'.emittedSignals
    (replay_preserves_wellFormed trace State.init st' init_wellFormed h).signalsDecreasing

theorem trace_timeline_bounded (trace : List Event) (st' : State)
    (h : replay State.init trace = .ok st') : st'.committedTimeline ≤ maxTimeline :=
  (replay_preserves_wellFormed trace State.init st' init_wellFormed h).timelineBounded

theorem poisoned_blocks_acquire (st : State) (t : Ticket) (h : st.poisoned = true) :
    step st (.acquire t) = .error .timelinePoisoned := by
  simp [step, h]

theorem no_two_simultaneous_recordings (st : State) (t : Ticket)
    (hnp : st.poisoned = false) (hrec : st.hasActiveRecording = true) :
    step st (.acquire t) = .error .recordingAlreadyActive := by
  simp [step, hnp, hrec]

theorem overflow_blocks_acquire (st : State) (t : Ticket)
    (hnp : st.poisoned = false) (hnr : st.hasActiveRecording = false)
    (hslot : t.slot = st.nextSlot) (hidle : (st.getSlot t.slot).phase = .idle)
    (hmax : st.committedTimeline ≥ maxTimeline) :
    step st (.acquire t) = .error .timelineOverflow := by
  have hnotlt : ¬st.committedTimeline < maxTimeline := by omega
  rw [hslot] at hidle
  simp [step, hnp, hnr, hslot, hidle, hnotlt]

theorem no_double_commit_inflight (st : State) (t : Ticket)
    (hnp : st.poisoned = false) (hinf : (st.getSlot t.slot).phase = .inflight) :
    step st (.commit t) = .error .slotNotRecording := by
  simp [step, hnp, hinf]

theorem commit_advances_timeline (st st' : State) (t : Ticket)
    (h : step st (.commit t) = .ok st') :
    st'.committedTimeline = st.committedTimeline + 1 ∧
    t.signalValue = st.committedTimeline + 1 ∧
    st'.emittedSignals = t.signalValue :: st.emittedSignals := by
  simp only [step] at h
  by_cases hpois : st.poisoned = true
  · rw [if_pos hpois] at h; cases h
  rw [if_neg hpois] at h
  dsimp only at h
  by_cases hrec : (st.getSlot t.slot).phase = .recording
  · rw [if_pos hrec] at h
    by_cases hgen : t.gen = (st.getSlot t.slot).gen
    · rw [if_pos hgen] at h
      by_cases hlt : st.committedTimeline < maxTimeline
      · rw [if_pos hlt] at h
        by_cases hwait : t.waitValue = st.committedTimeline
        · rw [if_pos hwait] at h
          by_cases hsig : t.signalValue = st.committedTimeline + 1
          · rw [if_pos hsig] at h
            by_cases hss : t.signalValue = (st.getSlot t.slot).signalValue
            · rw [if_pos hss] at h
              injection h with hst
              subst hst
              exact ⟨hsig, hsig, rfl⟩
            · rw [if_neg hss] at h; cases h
          · rw [if_neg hsig] at h; cases h
        · rw [if_neg hwait] at h; cases h
      · rw [if_neg hlt] at h; cases h
    · rw [if_neg hgen] at h; cases h
  · rw [if_neg hrec] at h; cases h

theorem abort_preserves_timeline (st st' : State) (t : Ticket)
    (h : step st (.abort t) = .ok st') :
    st'.committedTimeline = st.committedTimeline ∧
    st'.emittedSignals = st.emittedSignals ∧
    (st'.getSlot t.slot).phase = .idle := by
  simp only [step] at h
  dsimp only at h
  by_cases hrec : (st.getSlot t.slot).phase = .recording
  · rw [if_pos hrec] at h
    by_cases hgen : t.gen = (st.getSlot t.slot).gen
    · rw [if_pos hgen] at h
      by_cases hsig : t.signalValue = (st.getSlot t.slot).signalValue
      · rw [if_pos hsig] at h
        injection h with hst
        subst hst
        cases t.slot <;> exact ⟨rfl, rfl, rfl⟩
      · rw [if_neg hsig] at h; cases h
    · rw [if_neg hgen] at h; cases h
  · rw [if_neg hrec] at h; cases h

theorem retire_requires_terminal (st st' : State) (s : Slot)
    (h : step st (.retire s) = .ok st') :
    (st.getSlot s).terminal.isTerminal = true ∧
    ((st.getSlot s).phase = .completed ∨ (st.getSlot s).phase = .failed) ∧
    (st'.getSlot s).phase = .idle := by
  simp only [step] at h
  dsimp only at h
  by_cases hterm : (st.getSlot s).terminal.isTerminal = true
  · rw [if_pos hterm] at h
    by_cases hcomp : (st.getSlot s).phase = .completed
    · rw [if_pos hcomp] at h
      injection h with hst
      subst hst
      cases s <;> exact ⟨hterm, Or.inl hcomp, rfl⟩
    · rw [if_neg hcomp] at h
      by_cases hfail : (st.getSlot s).phase = .failed
      · rw [if_pos hfail] at h
        injection h with hst
        subst hst
        cases s <;> exact ⟨hterm, Or.inr hfail, rfl⟩
      · rw [if_neg hfail] at h; cases h
  · rw [if_neg hterm] at h; cases h

theorem failure_poisons_timeline (st st' : State) (s : Slot)
    (h : step st (.complete s false) = .ok st') :
    st'.poisoned = true ∧ (st'.getSlot s).phase = .failed ∧ (st'.getSlot s).terminal = .failed := by
  simp only [step] at h
  dsimp only at h
  by_cases hinf : (st.getSlot s).phase = .inflight
  · rw [if_pos hinf] at h
    have hf : ¬(false = true) := by decide
    rw [if_neg hf] at h
    injection h with hst
    subst hst
    cases s <;> exact ⟨rfl, rfl, rfl⟩
  · rw [if_neg hinf] at h; cases h

theorem reset_requires_all_idle (st st' : State)
    (h : step st .reset = .ok st') :
    st.slot0.phase = .idle ∧ st.slot1.phase = .idle ∧
    st'.poisoned = false ∧ st'.committedTimeline = 0 := by
  simp only [step] at h
  by_cases h0 : st.slot0.phase = .idle
  · rw [if_pos h0] at h
    by_cases h1 : st.slot1.phase = .idle
    · rw [if_pos h1] at h
      injection h with hst
      subst hst
      exact ⟨h0, h1, rfl, rfl⟩
    · rw [if_neg h1] at h; cases h
  · rw [if_neg h0] at h; cases h

end QuicksilverProofs.SchedulerProtocol
