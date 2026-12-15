//! `quicksilver.ext.DoubleBufferedScheduler` — Async Pipelined Decode Round Overlap.
//!
//! Alternates two static scratch `Arena`s and a GPU `Event` timeline counter so round `N+1`
//! encodes and submits on the GPU while the CPU reads round `N`'s outputs from slot `N`'s
//! shared buffer — eliminating CPU-side GPU idle bubbles between decode rounds!
//!
//! Safety invariants:
//! - `committed_timeline` only advances inside `submitAsync` AFTER `cb.commitAsync()` succeeds,
//!   so an aborted round between `beginRound()` and `submitAsync()` never deadlocks the GPU event.
//! - `submitAsync` takes `cb: *CommandBuffer`, moves ownership into `inflight[slot]`, and clears
//!   `cb.raw = null` so caller `errdefer cb.release()` can never double-release.
//! - `waitSlot` always clears `inflight[slot] = null` (even on execution error), and `drainAll()`
//!   always drains BOTH slots unconditionally before returning the first error.

const types = @import("../types.zig");
const device = @import("../device.zig");
const arena_mod = @import("../arena.zig");
const encoder_mod = @import("../encoder.zig");
const Error = types.Error;
const Arena = arena_mod.Arena;
const Event = device.Event;
const CommandBuffer = encoder_mod.CommandBuffer;
const GpuTiming = encoder_mod.GpuTiming;

pub const DoubleBufferedScheduler = struct {
    arenas: [2]Arena,
    inflight: [2]?CommandBuffer = .{ null, null },
    active_gen: [2]u64 = .{ 0, 0 },
    event: Event,
    next_slot: u1 = 0,
    committed_timeline: u64 = 0,

    pub fn init(dev: device.Device, arena_capacity_bytes: usize) Error!DoubleBufferedScheduler {
        var a0 = try Arena.init(dev, arena_capacity_bytes);
        errdefer a0.deinit();
        var a1 = try Arena.init(dev, arena_capacity_bytes);
        errdefer a1.deinit();
        const ev = try dev.createEvent();
        return .{
            .arenas = .{ a0, a1 },
            .event = ev,
        };
    }

    pub fn deinit(self: *DoubleBufferedScheduler) void {
        self.drainAll() catch {};
        self.event.deinit();
        self.arenas[0].deinit();
        self.arenas[1].deinit();
    }

    pub const RoundTicket = struct {
        slot: u1,
        gen: u64,
        arena: *Arena,
        wait_value: u64,
        signal_value: u64,
        event: Event,
    };

    /// Acquire the next ping-pong slot. Waits for any in-flight command buffer in that slot
    /// before resetting its `Arena`, while the other slot remains running asynchronously on GPU.
    /// Does NOT advance `committed_timeline` until `submitAsync` succeeds, preventing GPU deadlocks
    /// if the caller aborts mid-round.
    pub fn beginRound(self: *DoubleBufferedScheduler) Error!RoundTicket {
        const s = self.next_slot;
        if (self.inflight[s] != null) {
            _ = try self.waitSlot(s);
        }
        self.arenas[s].reset();
        self.next_slot ^= 1;
        self.active_gen[s] += 1;
        const wait_v = self.committed_timeline;
        return .{
            .slot = s,
            .gen = self.active_gen[s],
            .arena = &self.arenas[s],
            .wait_value = wait_v,
            .signal_value = wait_v + 1,
            .event = self.event,
        };
    }

    /// Submit `cb` asynchronously for `ticket.slot`, transferring command buffer ownership into
    /// the scheduler (`cb.raw` is nulled on success) and advancing `committed_timeline`.
    pub fn submitAsync(self: *DoubleBufferedScheduler, ticket: RoundTicket, cb: *CommandBuffer) Error!void {
        if (ticket.gen != self.active_gen[ticket.slot]) return Error.UnsupportedOperation;
        if (self.inflight[ticket.slot] != null) return Error.UnsupportedOperation;
        try cb.commitAsync();
        self.inflight[ticket.slot] = cb.*;
        cb.raw = null;
        if (ticket.signal_value > self.committed_timeline) {
            self.committed_timeline = ticket.signal_value;
        }
    }

    /// Wait for a specific submitted slot and return its GPU execution timing.
    /// Always clears `inflight[slot]` even if GPU execution failed.
    pub fn waitSlot(self: *DoubleBufferedScheduler, slot: u1) Error!GpuTiming {
        if (self.inflight[slot]) |*cb| {
            defer self.inflight[slot] = null;
            return try cb.wait();
        }
        return .{};
    }

    /// Unconditionally drains BOTH slots before returning any error so `deinit()` never frees
    /// an active `Arena` or `Event` while slot 1 is still executing on GPU.
    pub fn drainAll(self: *DoubleBufferedScheduler) Error!void {
        var first_err: ?Error = null;
        _ = self.waitSlot(0) catch |e| {
            first_err = e;
        };
        _ = self.waitSlot(1) catch |e| {
            if (first_err == null) first_err = e;
        };
        if (first_err) |e| return e;
    }
};
