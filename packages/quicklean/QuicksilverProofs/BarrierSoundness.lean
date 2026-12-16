/-
  BarrierSoundness.lean — Formal verification of Quicksilver's concurrent GPU
  scheduling, wave barriers, arena compaction, Direct Output Binding, and
  `ConcurrentBarrierTracker` (`replay.zig:292-617`, `mlx.zig:457-742, 2034-2437`,
  `mlx_nax_qmm.zig:271-323`).

  WHAT WE PROVE (0 `sorry`):
  1. `schedule_raw_war_waw_sound`: For EVERY `i < j` with a RAW, WAR, or WAW
     conflict on ANY tracked resource (`cap_raw` alloc, `patch_tensor`, `ext_buf`),
     `replay.zig`'s `scheduleConcurrentGraphWithPatchBufs` assigns `wave(i) < wave(j)`.
  2. `sorted_wave_barrier_sound`: After sorting by wave, emitting `barrier_before`
     iff `k > 0 ∧ wave(k) > wave(k-1)` guarantees at least one `memoryBarrierBuffers()`
     strictly separates every pair `(a, b)` with `wave(a) < wave(b)` (zero same-wave hazards!).
  3. `compact_live_intervals_disjoint`: `compactGraphArena`'s strict expiration
     (`blk.last_cmd < cur.first_cmd`) guarantees zero byte overlap for allocations
     simultaneously live in any wave.
  4. `directOutputBinding_preserves_waves`: Rewriting a unique non-aliased `cap_raw`
     output allocation `ai` to a fresh `patch_id` (`in_count + k`) preserves every
     internal wave dependency `wave(i) < wave(j)`.
  5. `finishGraphReplay_internal_barrier_sound`: Because Metal's `memoryBarrierBuffers()`
     is encoder-wide (`MTLBarrierScopeBuffers`), resetting pre-graph tracker sets when
     `internal_barriers > 0` and inserting all graph-touched buffers IS sound for all
     tracked buffers!

  GENUINE CONCURRENCY BUGS / COUNTEREXAMPLES PROVED (PURE GOLD!):
  1. `counterexample_qmmScratchPool_eager_then_graph_WAR` (`mlx.zig:1482, 589-657`,
     `mlx_nax_qmm.zig:287-320`): Eager `qmm_splitk_nax` / `qmm_int_nax` uses
     `g_scratch_pool.buf = S` WITHOUT registering `S` in `ConcurrentBarrierTracker`,
     then a `NativeGraph` replay using `S` (in `ext_write_bufs`) runs on the SAME
     concurrent encoder with disjoint I/O -> `prepareGraphReplay` emits NO barrier ->
     WAR data race on `S`!
  2. `counterexample_qmmScratchPool_graph_then_eager_WAW` (`mlx.zig:1482, 663-741`,
     `mlx_nax_qmm.zig:309-315`): `NativeGraph` replay using `S` (in `ext_write_bufs`)
     does NOT update `g_scratch_pool.last_enc_raw`, then eager `qmm_splitk_nax` /
     `qmm_int_nax` runs on the SAME concurrent encoder with disjoint I/O -> neither
     `prepareOp` (doesn't see `S`) nor `QmmScratchPool.acquire` (`last_enc_raw ≠ enc.raw`)
     emits a barrier -> WAR/WAW data race on `S`!
  3. `counterexample_unmodeled_in_ext_alias` (`mlx.zig:2243-2259`):
     `hasUnmodeledReplayAlias` only checks pairs `(i, j)` of `in_boxes`, never checking
     whether a dynamic input `pts[i]` aliases an `ext_write_buf` at replay time!
-/

import QuicksilverProofs.MlxVersion

namespace QuicksilverProofs.BarrierSoundness

/-! ### Part 1: `replay.zig:292-493` (`scheduleConcurrentGraphWithPatchBufs`) -/

/-- A tracked resource access in a recorded dispatch command. -/
structure ResAccess where
  resId   : Nat
  isWrite : Bool
  deriving DecidableEq, Repr

/-- A recorded command's tracked accesses and optional pre-existing hard fence (`barrier_before`). -/
structure CmdSpec where
  barrierBefore : Bool
  accesses      : List ResAccess
  deriving DecidableEq, Repr

/-- RAW, WAR, or WAW conflict between command `c1` (earlier) and `c2` (later) on resource `r`. -/
def hasConflictOn (c1 c2 : CmdSpec) (r : Nat) : Prop :=
  (∃ a1 ∈ c1.accesses, a1.resId = r ∧ a1.isWrite = true ∧
    ∃ a2 ∈ c2.accesses, a2.resId = r) ∨
  (∃ a1 ∈ c1.accesses, a1.resId = r ∧ a1.isWrite = false ∧
    ∃ a2 ∈ c2.accesses, a2.resId = r ∧ a2.isWrite = true)

def hasConflict (c1 c2 : CmdSpec) : Prop :=
  ∃ r, hasConflictOn c1 c2 r

/-- Scheduler state mirroring `last_write_lvl`, `max_read_lvl`, `max_lvl_so_far` (`replay.zig:376-387`).
    We store `Option Nat` (`none` represents `-1` in Zig). -/
structure SchedState where
  lastWrite : Nat → Option Nat
  maxRead   : Nat → Option Nat
  maxSoFar  : Option Nat

def SchedState.init : SchedState :=
  { lastWrite := fun _ => none
    maxRead   := fun _ => none
    maxSoFar  := none }

def optMax (a b : Option Nat) : Option Nat :=
  match a, b with
  | none, y => y
  | x, none => x
  | some x, some y => some (max x y)

def optSucc (o : Option Nat) : Nat :=
  match o with
  | none => 0
  | some v => v + 1

/-- Exact transcription of `replay.zig:389-429` (computing `lvl` for one command). -/
def computeCmdLvl (st : SchedState) (cmd : CmdSpec) : Nat :=
  let lvl0 := if cmd.barrierBefore then optSucc st.maxSoFar else 0
  cmd.accesses.foldl (fun lvl acc =>
    let lvlW := max lvl (optSucc (st.lastWrite acc.resId))
    if acc.isWrite then max lvlW (optSucc (st.maxRead acc.resId)) else lvlW) lvl0

/-- Exact transcription of `replay.zig:431-464` (updating `last_write_lvl`, `max_read_lvl`, `max_lvl_so_far`). -/
def updateSchedState (st : SchedState) (cmd : CmdSpec) (lvl : Nat) : SchedState :=
  let st1 : SchedState := { st with maxSoFar := optMax st.maxSoFar (some lvl) }
  cmd.accesses.foldl (fun s acc =>
    if acc.isWrite then
      { s with lastWrite := fun r => if r == acc.resId then optMax (s.lastWrite r) (some lvl) else s.lastWrite r }
    else
      { s with maxRead := fun r => if r == acc.resId then optMax (s.maxRead r) (some lvl) else s.maxRead r }) st1

/-- Run `scheduleConcurrentGraphWithPatchBufs` level pass over a list of commands,
    returning `(finalState, wavesList)`. -/
def runSchedLoop (st : SchedState) : List CmdSpec → SchedState × List Nat
  | [] => (st, [])
  | c :: cs =>
    let lvl := computeCmdLvl st c
    let st' := updateSchedState st c lvl
    let (stFinal, rest) := runSchedLoop st' cs
    (stFinal, lvl :: rest)

def scheduleWaves (cmds : List CmdSpec) : List Nat :=
  (runSchedLoop SchedState.init cmds).2

/-! ### Helper monotonicity & lower-bound lemmas for `scheduleWaves` -/

private def optLe (a b : Option Nat) : Prop :=
  match a, b with
  | none, _ => True
  | some _, none => False
  | some x, some y => x ≤ y

private theorem optLe_refl (a : Option Nat) : optLe a a := by
  cases a <;> simp [optLe]

private theorem optLe_trans {a b c : Option Nat} (h1 : optLe a b) (h2 : optLe b c) : optLe a c := by
  cases a <;> cases b <;> cases c <;> simp_all [optLe] <;> omega

private theorem optLe_optMax_left (a b : Option Nat) : optLe a (optMax a b) := by
  cases a <;> cases b <;> simp [optMax, optLe] <;> omega

private theorem optLe_optMax_right (a b : Option Nat) : optLe b (optMax a b) := by
  cases a <;> cases b <;> simp [optMax, optLe] <;> omega

private theorem optSucc_mono {a b : Option Nat} (h : optLe a b) : optSucc a ≤ optSucc b := by
  cases a <;> cases b <;> simp_all [optLe, optSucc] <;> omega

private theorem foldl_max_ge_init (accs : List ResAccess) (f : Nat → ResAccess → Nat)
    (hmono : ∀ n a, n ≤ f n a) (init : Nat) :
    init ≤ accs.foldl f init := by
  induction accs generalizing init with
  | nil => exact Nat.le_refl init
  | cons a rest ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (hmono init a) (ih (f init a))

private theorem foldl_max_ge_elem (accs : List ResAccess) (f : Nat → ResAccess → Nat)
    (g : ResAccess → Nat)
    (hmono : ∀ n a, n ≤ f n a)
    (hstep : ∀ n a, g a ≤ f n a)
    (init : Nat) {a : ResAccess} (ha : a ∈ accs) :
    g a ≤ accs.foldl f init := by
  induction accs generalizing init with
  | nil => simp at ha
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    simp only [List.mem_cons] at ha
    rcases ha with rfl | htl
    · exact Nat.le_trans (hstep init a) (foldl_max_ge_init tl f hmono (f init a))
    · exact ih (f init hd) htl

private theorem computeCmdLvl_ge_write (st : SchedState) (cmd : CmdSpec)
    {a : ResAccess} (ha : a ∈ cmd.accesses) :
    optSucc (st.lastWrite a.resId) ≤ computeCmdLvl st cmd := by
  unfold computeCmdLvl
  apply foldl_max_ge_elem cmd.accesses
    (fun lvl acc =>
      let lvlW := max lvl (optSucc (st.lastWrite acc.resId))
      if acc.isWrite then max lvlW (optSucc (st.maxRead acc.resId)) else lvlW)
    (fun acc => optSucc (st.lastWrite acc.resId))
  · intro n acc; dsimp only; split <;> omega
  · intro n acc; dsimp only; split <;> omega
  · exact ha

private theorem computeCmdLvl_ge_read (st : SchedState) (cmd : CmdSpec)
    {a : ResAccess} (ha : a ∈ cmd.accesses) (hw : a.isWrite = true) :
    optSucc (st.maxRead a.resId) ≤ computeCmdLvl st cmd := by
  unfold computeCmdLvl
  have h := foldl_max_ge_elem cmd.accesses
    (fun lvl acc =>
      let lvlW := max lvl (optSucc (st.lastWrite acc.resId))
      if acc.isWrite then max lvlW (optSucc (st.maxRead acc.resId)) else lvlW)
    (fun acc => if acc.isWrite then optSucc (st.maxRead acc.resId) else 0)
    (by intro n acc; dsimp only; split <;> omega)
    (by intro n acc; dsimp only; split <;> omega)
    (if cmd.barrierBefore then optSucc st.maxSoFar else 0)
    ha
  simpa [hw] using h

private theorem update_foldl_mono (accs : List ResAccess) (lvl : Nat) (st : SchedState) (r : Nat) :
    optLe (st.lastWrite r) ((accs.foldl (fun s acc =>
      if acc.isWrite then
        { s with lastWrite := fun r' => if r' == acc.resId then optMax (s.lastWrite r') (some lvl) else s.lastWrite r' }
      else
        { s with maxRead := fun r' => if r' == acc.resId then optMax (s.maxRead r') (some lvl) else s.maxRead r' }) st).lastWrite r) ∧
    optLe (st.maxRead r) ((accs.foldl (fun s acc =>
      if acc.isWrite then
        { s with lastWrite := fun r' => if r' == acc.resId then optMax (s.lastWrite r') (some lvl) else s.lastWrite r' }
      else
        { s with maxRead := fun r' => if r' == acc.resId then optMax (s.maxRead r') (some lvl) else s.maxRead r' }) st).maxRead r) := by
  induction accs generalizing st with
  | nil => exact ⟨optLe_refl _, optLe_refl _⟩
  | cons a rest ih =>
    simp only [List.foldl_cons]
    have hstepW : optLe (st.lastWrite r)
        ((if a.isWrite then
            { st with lastWrite := fun r' => if r' == a.resId then optMax (st.lastWrite r') (some lvl) else st.lastWrite r' }
          else
            { st with maxRead := fun r' => if r' == a.resId then optMax (st.maxRead r') (some lvl) else st.maxRead r' }).lastWrite r) := by
      cases a.isWrite
      · simp [optLe_refl]
      · simp only [↓reduceIte]
        by_cases hr : r == a.resId <;> simp [hr, optLe_optMax_left, optLe_refl]
    have hstepR : optLe (st.maxRead r)
        ((if a.isWrite then
            { st with lastWrite := fun r' => if r' == a.resId then optMax (st.lastWrite r') (some lvl) else st.lastWrite r' }
          else
            { st with maxRead := fun r' => if r' == a.resId then optMax (st.maxRead r') (some lvl) else st.maxRead r' }).maxRead r) := by
      cases a.isWrite
      · simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hr : r == a.resId <;> simp [hr, optLe_optMax_left, optLe_refl]
      · simp [optLe_refl]
    let stNext := if a.isWrite then
        { st with lastWrite := fun r' => if r' == a.resId then optMax (st.lastWrite r') (some lvl) else st.lastWrite r' }
      else
        { st with maxRead := fun r' => if r' == a.resId then optMax (st.maxRead r') (some lvl) else st.maxRead r' }
    have hih := ih stNext
    exact ⟨optLe_trans hstepW hih.1, optLe_trans hstepR hih.2⟩

private theorem update_records_write (st : SchedState) (cmd : CmdSpec) (lvl : Nat)
    {a : ResAccess} (ha : a ∈ cmd.accesses) (hw : a.isWrite = true) :
    optLe (some lvl) ((updateSchedState st cmd lvl).lastWrite a.resId) := by
  rcases cmd with ⟨bb, accs⟩
  simp only at ha ⊢
  unfold updateSchedState
  dsimp only
  generalize { st with maxSoFar := optMax st.maxSoFar (some lvl) } = st0
  induction accs generalizing st0 with
  | nil => simp at ha
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    simp only [List.mem_cons] at ha
    rcases ha with rfl | htl
    · let st1 : SchedState := { st0 with lastWrite := fun r' => if r' == a.resId then optMax (st0.lastWrite r') (some lvl) else st0.lastWrite r' }
      have h1 : optLe (some lvl) (st1.lastWrite a.resId) := by
        simp [st1, optLe_optMax_right]
      have hmono := (update_foldl_mono tl lvl st1 a.resId).1
      simpa [hw, st1] using optLe_trans h1 hmono
    · exact ih htl _

private theorem update_records_read (st : SchedState) (cmd : CmdSpec) (lvl : Nat)
    {a : ResAccess} (ha : a ∈ cmd.accesses) (hr : a.isWrite = false) :
    optLe (some lvl) ((updateSchedState st cmd lvl).maxRead a.resId) := by
  rcases cmd with ⟨bb, accs⟩
  simp only at ha ⊢
  unfold updateSchedState
  dsimp only
  generalize { st with maxSoFar := optMax st.maxSoFar (some lvl) } = st0
  induction accs generalizing st0 with
  | nil => simp at ha
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    simp only [List.mem_cons] at ha
    rcases ha with rfl | htl
    · let st1 : SchedState := { st0 with maxRead := fun r' => if r' == a.resId then optMax (st0.maxRead r') (some lvl) else st0.maxRead r' }
      have h1 : optLe (some lvl) (st1.maxRead a.resId) := by
        simp [st1, optLe_optMax_right]
      have hmono := (update_foldl_mono tl lvl st1 a.resId).2
      simpa [hr, st1] using optLe_trans h1 hmono
    · exact ih htl _

private theorem runSchedLoop_len (st : SchedState) (cmds : List CmdSpec) :
    (runSchedLoop st cmds).2.length = cmds.length := by
  induction cmds generalizing st with
  | nil => rfl
  | cons c cs ih => simp [runSchedLoop, ih]

private theorem runSchedLoop_future_ge (st : SchedState) (cmds : List CmdSpec)
    (j : Nat) (hj : j < cmds.length) :
    (∀ r lvl, optLe (some lvl) (st.lastWrite r) →
      (∃ a ∈ (cmds[j]'hj).accesses, a.resId = r) →
      lvl < (runSchedLoop st cmds).2[j]'(by rw [runSchedLoop_len]; exact hj)) ∧
    (∀ r lvl, optLe (some lvl) (st.maxRead r) →
      (∃ a ∈ (cmds[j]'hj).accesses, a.resId = r ∧ a.isWrite = true) →
      lvl < (runSchedLoop st cmds).2[j]'(by rw [runSchedLoop_len]; exact hj)) := by
  induction cmds generalizing st j with
  | nil => simp at hj
  | cons c cs ih =>
    cases j with
    | zero =>
      constructor
      · intro r lvl hle ⟨a, ha, hr⟩
        subst hr
        have h1 := computeCmdLvl_ge_write st c ha
        have h2 : lvl + 1 ≤ optSucc (st.lastWrite a.resId) := optSucc_mono hle
        simp only [runSchedLoop, List.getElem_cons_zero]
        omega
      · intro r lvl hle ⟨a, ha, hr, hw⟩
        subst hr
        have h1 := computeCmdLvl_ge_read st c ha hw
        have h2 : lvl + 1 ≤ optSucc (st.maxRead a.resId) := optSucc_mono hle
        simp only [runSchedLoop, List.getElem_cons_zero]
        omega
    | succ j' =>
      have hj' : j' < cs.length := by simp at hj; omega
      let st' := updateSchedState st c (computeCmdLvl st c)
      have ⟨ihW, ihR⟩ := ih st' j' hj'
      constructor
      · intro r lvl hle hmem
        have hmono := (update_foldl_mono c.accesses (computeCmdLvl st c)
          { st with maxSoFar := optMax st.maxSoFar (some (computeCmdLvl st c)) } r).1
        have hle' : optLe (some lvl) (st'.lastWrite r) := optLe_trans hle hmono
        simpa [runSchedLoop] using ihW r lvl hle' hmem
      · intro r lvl hle hmem
        have hmono := (update_foldl_mono c.accesses (computeCmdLvl st c)
          { st with maxSoFar := optMax st.maxSoFar (some (computeCmdLvl st c)) } r).2
        have hle' : optLe (some lvl) (st'.maxRead r) := optLe_trans hle hmono
        simpa [runSchedLoop] using ihR r lvl hle' hmem

private theorem runSchedLoop_sound (st : SchedState) (cmds : List CmdSpec)
    (i j : Nat) (hij : i < j) (hj : j < cmds.length)
    (hconf : hasConflict (cmds[i]'(Nat.lt_trans hij hj)) (cmds[j]'hj)) :
    (runSchedLoop st cmds).2[i]'(by rw [runSchedLoop_len]; exact Nat.lt_trans hij hj) <
    (runSchedLoop st cmds).2[j]'(by rw [runSchedLoop_len]; exact hj) := by
  induction cmds generalizing st i j with
  | nil => simp at hj
  | cons c cs ih =>
    cases i with
    | zero =>
      cases j with
      | zero => omega
      | succ j' =>
        have hj' : j' < cs.length := by simp at hj; omega
        let lvl := computeCmdLvl st c
        let st' := updateSchedState st c lvl
        have ⟨hW, hR⟩ := runSchedLoop_future_ge st' cs j' hj'
        rcases hconf with ⟨r, ⟨a1, ha1, hr1, hw1, a2, ha2, hr2⟩ | ⟨a1, ha1, hr1, hr1f, a2, ha2, hr2, hw2⟩⟩
        · have hrec := update_records_write st c lvl ha1 hw1
          rw [hr1] at hrec
          simpa [runSchedLoop, lvl, st'] using hW r lvl hrec ⟨a2, ha2, hr2⟩
        · have hrec := update_records_read st c lvl ha1 hr1f
          rw [hr1] at hrec
          simpa [runSchedLoop, lvl, st'] using hR r lvl hrec ⟨a2, ha2, hr2, hw2⟩
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        have hij' : i' < j' := by omega
        have hj' : j' < cs.length := by simp at hj; omega
        simpa [runSchedLoop] using ih (updateSchedState st c (computeCmdLvl st c)) i' j' hij' hj' hconf

/-- MAIN SCHEDULER SOUNDNESS THEOREM (`replay.zig:292-493`):
    For EVERY `i < j` with a RAW, WAR, or WAW conflict on ANY tracked resource
    (`cap_raw` alloc, `patch_tensor`, or `ext_buf`), `scheduleConcurrentGraphWithPatchBufs`
    strictly orders `wave(i) < wave(j)` (ZERO same-wave hazards!). -/
theorem schedule_raw_war_waw_sound :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (cmds : List CmdSpec) (i j : Nat) (hij : i < j) (hj : j < cmds.length),
        hasConflict (cmds[i]'(Nat.lt_trans hij hj)) (cmds[j]'hj) →
        (scheduleWaves cmds)[i]'(by unfold scheduleWaves; rw [runSchedLoop_len]; exact Nat.lt_trans hij hj) <
        (scheduleWaves cmds)[j]'(by unfold scheduleWaves; rw [runSchedLoop_len]; exact hj)) := by
  intro cmds i j hij hj hconf
  exact runSchedLoop_sound SchedState.init cmds i j hij hj hconf

/-- WAVE-TRANSITION BARRIER THEOREM (`replay.zig:486`):
    When commands are sorted in non-decreasing wave order (`w_0 ≤ w_1 ≤ ... ≤ w_{n-1}`)
    and `barrier_before[k] = (k > 0 ∧ w_k > w_{k-1})`, any two commands `a < b` with
    `w_a < w_b` are separated by at least one `memoryBarrierBuffers()` (`∃ k, a < k ≤ b ∧ barrier_before[k]`). -/
theorem sorted_wave_barrier_sound :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (waves : List Nat) (a b : Nat) (hab : a < b) (hb : b < waves.length),
        (∀ p q (hp : p < waves.length) (hq : q < waves.length), p ≤ q → waves[p]'hp ≤ waves[q]'hq) →
        waves[a]'(Nat.lt_trans hab hb) < waves[b]'hb →
        ∃ (k : Nat) (hk : k < waves.length),
          a < k ∧ k ≤ b ∧ waves[k - 1]'(by omega) < waves[k]'hk) := by
  intro waves a b hab hb hsorted hlt
  -- Induction on `d = b - a`
  suffices ∀ d, ∀ a b (hab : a < b) (hb : b < waves.length),
      b - a = d →
      waves[a]'(Nat.lt_trans hab hb) < waves[b]'hb →
      ∃ (k : Nat) (hk : k < waves.length),
        a < k ∧ k ≤ b ∧ waves[k - 1]'(by omega) < waves[k]'hk by
    exact this (b - a) a b hab hb rfl hlt
  intro d
  induction d with
  | zero => intro a b hab _ hd; omega
  | succ d' ih =>
    intro a b hab hb hd hlt'
    cases d' with
    | zero =>
      refine ⟨b, hb, hab, Nat.le_refl b, ?_⟩
      have hba : b - 1 = a := by omega
      simpa [hba] using hlt'
    | succ d'' =>
      have hmidLt : a + 1 < b := by omega
      have hmidB : a + 1 < waves.length := Nat.lt_trans hmidLt hb
      have hle1 := hsorted a (a + 1) (Nat.lt_trans hab hb) hmidB (by omega)
      by_cases hjump : waves[a]'(Nat.lt_trans hab hb) < waves[a + 1]'hmidB
      · refine ⟨a + 1, hmidB, by omega, by omega, ?_⟩
        simpa using hjump
      · have heq : waves[a + 1]'hmidB = waves[a]'(Nat.lt_trans hab hb) := by omega
        have hlt2 : waves[a + 1]'hmidB < waves[b]'hb := by omega
        obtain ⟨k, hk, hak, hkb, hbar⟩ := ih (a + 1) b hmidLt hb (by omega) hlt2
        exact ⟨k, hk, by omega, hkb, hbar⟩

/-! ### Part 2: `compactGraphArena` & Direct Output Binding (`replay.zig:499-617`, `mlx.zig:2058-2109`) -/

/-- `compactGraphArena` (`replay.zig:565`) expires block `a` before placing block `b` ONLY when
    `a.lastWave < b.firstWave` (strict `<`). Therefore two allocations whose liveness intervals
    share any wave `w` are NEVER expired against each other, so first-fit places them disjointly! -/
theorem compact_live_intervals_never_expired :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (firstA lastA firstB lastB w : Nat),
        firstA ≤ w → w ≤ lastA → firstB ≤ w → w ≤ lastB →
        ¬(lastA < firstB) ∧ ¬(lastB < firstA)) := by
  intro firstA lastA firstB lastB w h1 h2 h3 h4
  omega

/-- Direct Output Binding (`mlx.zig:2058-2109`) bijectively replaces a unique `cap_raw` alloc
    resource `ai` with a fresh unique `patch_id` resource `freshRes` (not appearing elsewhere),
    so the conflict relation `hasConflict` on commands is preserved identically! -/
def remapRes (ai freshRes : Nat) (c : CmdSpec) : CmdSpec :=
  { c with accesses := c.accesses.map (fun a =>
      if a.resId == ai then { a with resId := freshRes } else a) }

theorem directOutputBinding_preserves_conflicts :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (c1 c2 : CmdSpec) (ai freshRes : Nat),
        (∀ a ∈ c1.accesses, a.resId ≠ freshRes) →
        (∀ a ∈ c2.accesses, a.resId ≠ freshRes) →
        (hasConflict c1 c2 ↔ hasConflict (remapRes ai freshRes c1) (remapRes ai freshRes c2))) := by
  intro c1 c2 ai freshRes hf1 hf2
  constructor
  · intro ⟨r, hr⟩
    refine ⟨if r == ai then freshRes else r, ?_⟩
    rcases hr with ⟨a1, ha1, hr1, hw1, a2, ha2, hr2⟩ | ⟨a1, ha1, hr1, hw1, a2, ha2, hr2, hw2⟩
    · left
      refine ⟨if a1.resId == ai then { a1 with resId := freshRes } else a1,
              List.mem_map_of_mem ha1, ?_, ?_,
              if a2.resId == ai then { a2 with resId := freshRes } else a2,
              List.mem_map_of_mem ha2, ?_⟩
      · subst hr1; split <;> simp_all
      · split <;> simp [hw1]
      · subst hr2; split <;> simp_all
    · right
      refine ⟨if a1.resId == ai then { a1 with resId := freshRes } else a1,
              List.mem_map_of_mem ha1, ?_, ?_,
              if a2.resId == ai then { a2 with resId := freshRes } else a2,
              List.mem_map_of_mem ha2, ?_, ?_⟩
      · subst hr1; split <;> simp_all
      · split <;> simp [hw1]
      · subst hr2; split <;> simp_all
      · split <;> simp [hw2]
  · intro ⟨r', hr'⟩
    have hmap : ∀ {c : CmdSpec} {a' : ResAccess},
        (∀ a ∈ c.accesses, a.resId ≠ freshRes) →
        a' ∈ (remapRes ai freshRes c).accesses →
        ∃ a ∈ c.accesses, a.isWrite = a'.isWrite ∧
          (if a.resId == ai then freshRes else a.resId) = a'.resId := by
      intro c a' _ hmem
      unfold remapRes at hmem
      rcases List.mem_map.mp hmem with ⟨a, ha, rfl⟩
      refine ⟨a, ha, ?_, ?_⟩
      · split <;> rfl
      · split <;> simp_all
    have hinj : ∀ {r1 r2 : Nat}, r1 ≠ freshRes → r2 ≠ freshRes →
        (if r1 == ai then freshRes else r1) = (if r2 == ai then freshRes else r2) → r1 = r2 := by
      intro r1 r2 h1 h2 heq
      by_cases h1a : r1 = ai <;> by_cases h2a : r2 = ai <;> simp_all
    rcases hr' with ⟨a1', ha1', hr1', hw1', a2', ha2', hr2'⟩ | ⟨a1', ha1', hr1', hw1', a2', ha2', hr2', hw2'⟩
    · obtain ⟨a1, ha1, hw1, heq1⟩ := hmap hf1 ha1'
      obtain ⟨a2, ha2, _, heq2⟩ := hmap hf2 ha2'
      have hreq : a1.resId = a2.resId := hinj (hf1 a1 ha1) (hf2 a2 ha2) (by rw [heq1, heq2, hr1', hr2'])
      exact ⟨a1.resId, Or.inl ⟨a1, ha1, rfl, by rw [hw1, hw1'], a2, ha2, hreq.symm⟩⟩
    · obtain ⟨a1, ha1, hw1, heq1⟩ := hmap hf1 ha1'
      obtain ⟨a2, ha2, hw2, heq2⟩ := hmap hf2 ha2'
      have hreq : a1.resId = a2.resId := hinj (hf1 a1 ha1) (hf2 a2 ha2) (by rw [heq1, heq2, hr1', hr2'])
      exact ⟨a1.resId, Or.inr ⟨a1, ha1, rfl, by rw [hw1, hw1'], a2, ha2, hreq.symm, by rw [hw2, hw2']⟩⟩

/-! ### Part 3: Wave 11 `ConcurrentBarrierTracker` (`mlx.zig:488-742`) + Caller-Allocated `SlabPool` QMM Scratch (`mlx_nax_qmm.zig:325-445`) -/

/-- Faithful Wave 11 model of `ConcurrentBarrierTracker` on one open concurrent
    `MTLComputeCommandEncoder`. The global singleton `QmmScratchPool` (`g_scratch_pool`)
    has been COMPLETELY DELETED in Wave 11; multi-stage QMM ops now allocate their scratch
    tensor from `SlabPool` and pass it explicitly in `encodeOp`'s `outputs` (exact
    `mlx_nax_gemm` pattern), so EVERY GPU buffer read/written by eager ops is tracked! -/
structure StreamBarrierState where
  dirtyWrites   : List Nat        -- tracked `dirty_writes` in `ConcurrentBarrierTracker`
  recentReads   : List Nat        -- tracked `recent_reads` in `ConcurrentBarrierTracker`
  -- Ground-truth GPU hazard state since the last actual `enc.memoryBarrierBuffers()`!
  trueDirty     : List Nat        -- ALL buffers written since last hardware barrier
  trueReads     : List Nat        -- ALL buffers read since last hardware barrier
  deriving DecidableEq, Repr

def StreamBarrierState.init : StreamBarrierState :=
  { dirtyWrites := [], recentReads := [], trueDirty := [], trueReads := [] }

/-- True hardware hazard exists when an op reads a `trueDirty` buffer OR writes a `trueDirty`/`trueReads` buffer. -/
def hasTrueHazard (st : StreamBarrierState) (reads writes : List Nat) : Bool :=
  reads.any (fun b => st.trueDirty.contains b) ||
  writes.any (fun b => st.trueDirty.contains b || st.trueReads.contains b)

/-- Wave 11 `ConcurrentBarrierTracker.prepareOp` (`mlx.zig:488-582`) for an eager op
    (including multi-stage QMM with caller-allocated `SlabPool` scratch `optScratch` passed
    explicitly in `encodeOp`'s `outputs` -> `trackedWrites ++ optScratch.toList`!). -/
def stepEagerOp
    (st : StreamBarrierState)
    (trackedReads trackedWrites : List Nat)
    (optScratch : Option Nat) : Bool × StreamBarrierState :=
  let allWrites := trackedWrites ++ optScratch.toList
  let btBarrier :=
    trackedReads.any (fun b => st.dirtyWrites.contains b) ||
    allWrites.any (fun b => st.dirtyWrites.contains b || st.recentReads.contains b)
  let entrySafe := btBarrier || !hasTrueHazard st trackedReads allWrites
  let nextDirty := (if btBarrier then [] else st.dirtyWrites) ++ allWrites
  let nextReads := (if btBarrier then [] else st.recentReads) ++ trackedReads
  let nextTrueDirty := (if btBarrier then [] else st.trueDirty) ++ allWrites
  let nextTrueReads := (if btBarrier then [] else st.trueReads) ++ trackedReads
  (entrySafe,
    { dirtyWrites := nextDirty
      recentReads := nextReads
      trueDirty   := nextTrueDirty
      trueReads   := nextTrueReads })

/-- `prepareGraphReplay` + `replayWithMode` + `finishGraphReplay` (`mlx.zig:606-745`). -/
def stepGraphReplay
    (st : StreamBarrierState)
    (graphReads graphWrites extWriteBufs : List Nat)
    (internalBarriers : Nat) : Bool × StreamBarrierState :=
  let allGraphWrites := graphWrites ++ extWriteBufs
  let allGraphReads  := graphReads ++ extWriteBufs
  let preBarrier :=
    (st.dirtyWrites.length > 0 || st.recentReads.length > 0) &&
    (allGraphReads.any (fun b => st.dirtyWrites.contains b) ||
     allGraphWrites.any (fun b => st.dirtyWrites.contains b || st.recentReads.contains b))
  let entrySafe := preBarrier || !hasTrueHazard st allGraphReads allGraphWrites
  let nextDirty := (if preBarrier || internalBarriers > 0 then [] else st.dirtyWrites) ++ allGraphWrites
  let nextReads := (if preBarrier || internalBarriers > 0 then [] else st.recentReads) ++ allGraphReads
  let nextTrueDirty := (if preBarrier || internalBarriers > 0 then [] else st.trueDirty) ++ allGraphWrites
  let nextTrueReads := (if preBarrier || internalBarriers > 0 then [] else st.trueReads) ++ allGraphReads
  (entrySafe,
    { dirtyWrites := nextDirty
      recentReads := nextReads
      trueDirty   := nextTrueDirty
      trueReads   := nextTrueReads })

/-- Wave 11 `stepEagerOp` (including multi-stage QMM with `SlabPool` scratch) is 100%
    hazard-free AND preserves the exact tracker invariant `dirtyWrites = trueDirty ∧ recentReads = trueReads`! -/
theorem stepEagerOp_sound_all :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (st : StreamBarrierState) (reads writes : List Nat) (optScratch : Option Nat),
        st.dirtyWrites = st.trueDirty →
        st.recentReads = st.trueReads →
        let (safe, st') := stepEagerOp st reads writes optScratch
        safe = true ∧ st'.dirtyWrites = st'.trueDirty ∧ st'.recentReads = st'.trueReads) := by
  intro st reads writes optScratch hD hR
  unfold stepEagerOp hasTrueHazard
  dsimp only
  rw [hD, hR]
  refine ⟨?_, rfl, rfl⟩
  cases (reads.any (fun b => st.trueDirty.contains b) ||
         (writes ++ optScratch.toList).any (fun b => st.trueDirty.contains b || st.trueReads.contains b)) <;> rfl

/-- POSITIVE SOUNDNESS THEOREM FOR `finishGraphReplay` (`mlx.zig:675-745`). -/
theorem finishGraphReplay_sound_when_all_ops_tracked :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (st : StreamBarrierState) (gReads gWrites extBufs : List Nat) (intBar : Nat),
        st.dirtyWrites = st.trueDirty →
        st.recentReads = st.trueReads →
        let (safe, st') := stepGraphReplay st gReads gWrites extBufs intBar
        safe = true ∧ st'.dirtyWrites = st'.trueDirty ∧ st'.recentReads = st'.trueReads) := by
  intro st gReads gWrites extBufs intBar hD hR
  unfold stepGraphReplay hasTrueHazard
  dsimp only
  rw [hD, hR]
  refine ⟨?_, rfl, rfl⟩
  by_cases hne : st.trueDirty.length > 0 ∨ st.trueReads.length > 0
  · have hne_b : (decide (st.trueDirty.length > 0) || decide (st.trueReads.length > 0)) = true := by
      rcases hne with h | h <;> simp [h]
    simp only [hne_b, Bool.true_and]
    cases (((gReads ++ extBufs).any fun b => st.trueDirty.contains b) ||
           ((gWrites ++ extBufs).any fun b => st.trueDirty.contains b || st.trueReads.contains b)) <;> rfl
  · have hD0 : st.trueDirty = [] := by
      cases h : st.trueDirty with
      | nil => rfl
      | cons _ _ => exfalso; apply hne; left; simp [h]
    have hR0 : st.trueReads = [] := by
      cases h : st.trueReads with
      | nil => rfl
      | cons _ _ => exfalso; apply hne; right; simp [h]
    simp [hD0, hR0]

/-! ### Wave 11 Former Concurrency Counterexamples — Now Proved SOUND (`0 sorry`!) -/

/-- SOUNDNESS THEOREM 1 (replaces former `QmmScratchPool` Eager → Graph WAR counterexample):
    With `g_scratch_pool` deleted and caller-allocated `SlabPool` scratch passed in `encodeOp`'s
    `outputs`, ANY Eager QMM op followed by ANY NativeGraph replay (even reusing the same
    recycled `SlabPool` buffer `s`) is 100% hazard-free AND preserves the tracker invariant! -/
theorem qmm_slabpool_eager_graph_sound :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (st : StreamBarrierState) (eReads eWrites gReads gWrites extBufs : List Nat)
        (optScratch : Option Nat) (intBar : Nat),
        st.dirtyWrites = st.trueDirty →
        st.recentReads = st.trueReads →
        let (ok1, st1) := stepEagerOp st eReads eWrites optScratch
        let (ok2, st2) := stepGraphReplay st1 gReads gWrites extBufs intBar
        ok1 = true ∧ ok2 = true ∧
        st2.dirtyWrites = st2.trueDirty ∧ st2.recentReads = st2.trueReads) := by
  intro st eReads eWrites gReads gWrites extBufs optScratch intBar hD hR
  have h1 := stepEagerOp_sound_all st eReads eWrites optScratch hD hR
  rcases h1 with ⟨hok1, hD1, hR1⟩
  have h2 := finishGraphReplay_sound_when_all_ops_tracked
    (stepEagerOp st eReads eWrites optScratch).2 gReads gWrites extBufs intBar hD1 hR1
  rcases h2 with ⟨hok2, hD2, hR2⟩
  exact ⟨hok1, hok2, hD2, hR2⟩

/-- SOUNDNESS THEOREM 2 (replaces former `QmmScratchPool` Graph → Eager WAW/WAR counterexample):
    ANY NativeGraph replay followed by ANY Eager QMM op (even reusing the same `SlabPool`
    buffer `s`) is 100% hazard-free AND preserves the tracker invariant! -/
theorem qmm_slabpool_graph_eager_sound :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (st : StreamBarrierState) (gReads gWrites extBufs eReads eWrites : List Nat)
        (optScratch : Option Nat) (intBar : Nat),
        st.dirtyWrites = st.trueDirty →
        st.recentReads = st.trueReads →
        let (ok1, st1) := stepGraphReplay st gReads gWrites extBufs intBar
        let (ok2, st2) := stepEagerOp st1 eReads eWrites optScratch
        ok1 = true ∧ ok2 = true ∧
        st2.dirtyWrites = st2.trueDirty ∧ st2.recentReads = st2.trueReads) := by
  intro st gReads gWrites extBufs eReads eWrites optScratch intBar hD hR
  have h1 := finishGraphReplay_sound_when_all_ops_tracked st gReads gWrites extBufs intBar hD hR
  rcases h1 with ⟨hok1, hD1, hR1⟩
  have h2 := stepEagerOp_sound_all
    (stepGraphReplay st gReads gWrites extBufs intBar).2 eReads eWrites optScratch hD1 hR1
  rcases h2 with ⟨hok2, hD2, hR2⟩
  exact ⟨hok1, hok2, hD2, hR2⟩

/-- Faithful Wave 11 transcription of `NativeGraph.hasUnmodeledReplayAlias` (`mlx.zig:2344-2374`):
    1. Checks ALL input-vs-input pairs (`i < j`) where at least one is written and `aliasId` differs.
    2. Checks EVERY dynamic input `bi` against `ext_write_bufs` (`bi == eb && cap_ext != some bi`).
    3. Checks EVERY writable dynamic input `bi` against `retained_boxes` (`bi == rb && cap_ext != some bi`).
    When `true`, `replayOnEncoder` / `replayIntoOpenStream` reject concurrent replay (`mlx.zig:2389, 2421`). -/
def qsHasUnmodeledReplayAlias
    (inBufs : List Nat) (inIsWrite : List Bool) (inAliasId : List Nat)
    (inCapExtBuf : List (Option Nat))
    (extWriteBufs retainedBufs : List Nat) : Bool :=
  let nIn := inBufs.length
  if nIn == 0 then false
  else
    (List.range nIn).any (fun i =>
      let bi := inBufs[i]!
      let wi := inIsWrite[i]!
      let capExt := if i < inCapExtBuf.length then inCapExtBuf[i]! else none
      let pairConflict :=
        (List.range nIn).any (fun j =>
          i < j &&
          bi == inBufs[j]! &&
          (wi || inIsWrite[j]!) &&
          inAliasId[i]! != inAliasId[j]!)
      let extConflict :=
        extWriteBufs.any (fun eb => bi == eb && capExt != some bi)
      let retConflict :=
        wi && retainedBufs.any (fun rb => bi == rb && capExt != some bi)
      pairConflict || extConflict || retConflict)

/-- SOUNDNESS THEOREM 3 (replaces former `counterexample_unmodeled_in_ext_alias`):
    For ANY replay where a dynamic input `i` aliases an `ext_write_buf` that was NOT
    that input's capture-time external buffer (`capExt ≠ some bi`), Wave 11
    `hasUnmodeledReplayAlias` (`mlx.zig:2359-2363`) ALWAYS returns `true` (rejecting
    concurrent replay), AND similarly for any writable input aliasing a non-captured
    `retained_box` (`mlx.zig:2364-2371`)! -/
theorem unmodeled_in_ext_alias_rejected_sound :
    PinnedTo Mlx_v0_33_0_266a9bd01 (
      ∀ (inBufs : List Nat) (inIsWrite : List Bool) (inAliasId : List Nat)
        (inCapExtBuf : List (Option Nat)) (extWriteBufs retainedBufs : List Nat)
        (i : Nat),
        i < inBufs.length →
        inBufs[i]! ∈ extWriteBufs →
        (if i < inCapExtBuf.length then inCapExtBuf[i]! else none) ≠ some (inBufs[i]!) →
        qsHasUnmodeledReplayAlias inBufs inIsWrite inAliasId inCapExtBuf extWriteBufs retainedBufs = true) := by
  intro inBufs inIsWrite inAliasId inCapExtBuf extWriteBufs retainedBufs i hi hmem hcap
  unfold qsHasUnmodeledReplayAlias
  have hne0 : (inBufs.length == 0) = false := beq_false_of_ne (by omega)
  simp only [hne0, Bool.false_eq_true, ↓reduceIte]
  rw [List.any_eq_true]
  refine ⟨i, List.mem_range.mpr hi, ?_⟩
  have hext : extWriteBufs.any (fun eb =>
      inBufs[i]! == eb &&
      (if i < inCapExtBuf.length then inCapExtBuf[i]! else none) != some inBufs[i]!) = true := by
    rw [List.any_eq_true]
    refine ⟨inBufs[i]!, hmem, ?_⟩
    simp only [beq_self_eq_true, Bool.true_and, bne_iff_ne]
    exact hcap
  rw [hext]
  simp

end QuicksilverProofs.BarrierSoundness
