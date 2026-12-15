//! `quicksilver.ext.DoubleBufferedScheduler` — Async Pipelined Decode Round Overlap.
//!
//! Alternates two static scratch `Arena`s and a GPU `Event` timeline counter so round `N+1`
//! encodes and submits on the GPU while the CPU reads round `N`'s outputs from slot `N`'s
//! shared buffer — eliminating CPU-side GPU idle bubbles between decode rounds!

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
    event: Event,
    next_slot: u1 = 0,
    timeline: u64 = 0,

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
        arena: *Arena,
        wait_value: u64,
        signal_value: u64,
        event: Event,
    };

    /// Acquire the next ping-pong slot. If that slot still has an in-flight command buffer from
    /// 2 rounds ago, waits for it before resetting its `Arena`, while the immediately previous
    /// round remains running asynchronously on the GPU!
    pub fn beginRound(self: *DoubleBufferedScheduler) Error!RoundTicket {
        const s = self.next_slot;
        self.next_slot ^= 1;
        if (self.inflight[s]) |*cb| {
            _ = try cb.wait();
            self.inflight[s] = null;
        }
        self.arenas[s].reset();
        const wait_v = self.timeline;
        self.timeline += 1;
        return .{
            .slot = s,
            .arena = &self.arenas[s],
            .wait_value = wait_v,
            .signal_value = self.timeline,
            .event = self.event,
        };
    }

    /// Submit `cb` asynchronously for `ticket.slot`, keeping GPU utilization continuous.
    pub fn submitAsync(self: *DoubleBufferedScheduler, ticket: RoundTicket, cb: CommandBuffer) Error!void {
        try cb.commitAsync();
        self.inflight[ticket.slot] = cb;
    }

    /// Wait for a specific submitted slot and return its GPU execution timing.
    pub fn waitSlot(self: *DoubleBufferedScheduler, slot: u1) Error!GpuTiming {
        if (self.inflight[slot]) |*cb| {
            const t = try cb.wait();
            self.inflight[slot] = null;
            return t;
        }
        return .{};
    }

    pub fn drainAll(self: *DoubleBufferedScheduler) Error!void {
        _ = try self.waitSlot(0);
        _ = try self.waitSlot(1);
    }
};
