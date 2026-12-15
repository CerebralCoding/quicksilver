//! `TransferRing` — Zero-Allocation Double/Triple-Buffered Host Staging Ring.
//!
//! Pre-allocates `num_slots` fixed-capacity host staging buffers at `init` time and drives
//! every slot through an explicit, DMA-safe lifecycle:
//!   `idle` -> `acquireStaging()` -> `staging`
//!          -> `markInFlight(slot_idx, gen, byte_len)` -> `in_flight`
//!          -> `completeGeneration(gen)` -> `ready`
//!          -> `peekReady()` / consume -> `releaseSlot(slot_idx)` -> `idle`
//!
//! Zero heap allocations occur on the hot path (`acquireStaging`, `markInFlight`,
//! `completeGeneration`, `peekReady`, `releaseSlot`, `inFlightCount`).

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const TransferError = error{
    InvalidConfig,
    Overflow,
    InvalidSlot,
    PayloadTooLarge,
    InvalidStateTransition,
    SlotInFlight,
    OutOfMemory,
};

pub const SlotState = enum(u8) {
    idle,
    staging,
    in_flight,
    ready,
};

pub const TransferSlot = struct {
    slot_idx: usize,
    generation: u64 = 0,
    byte_len: usize = 0,
    state: SlotState = .idle,
    buf: []u8,

    /// Active payload slice currently staged or ready in this slot.
    pub fn payload(self: *const TransferSlot) []const u8 {
        return self.buf[0..self.byte_len];
    }
};

/// Pre-allocated double/triple-buffered host staging ring for async weight/activation transfers.
pub const TransferRing = struct {
    allocator: Allocator,
    slots: []TransferSlot,
    backing: []u8,
    slot_bytes: usize,
    next_acquire_cursor: usize = 0,

    /// Allocate `num_slots` staging slots of `slot_bytes` bytes each from one contiguous backing slab.
    pub fn init(allocator: Allocator, num_slots: usize, slot_bytes: usize) TransferError!TransferRing {
        if (num_slots == 0 or slot_bytes == 0) return error.InvalidConfig;

        const total_bytes = std.math.mul(usize, num_slots, slot_bytes) catch return error.Overflow;
        const backing = try allocator.alloc(u8, total_bytes);
        errdefer allocator.free(backing);

        const slots = try allocator.alloc(TransferSlot, num_slots);
        for (slots, 0..) |*slot, idx| {
            const start = idx * slot_bytes;
            slot.* = .{
                .slot_idx = idx,
                .generation = 0,
                .byte_len = 0,
                .state = .idle,
                .buf = backing[start .. start + slot_bytes],
            };
        }

        return .{
            .allocator = allocator,
            .slots = slots,
            .backing = backing,
            .slot_bytes = slot_bytes,
            .next_acquire_cursor = 0,
        };
    }

    pub fn deinit(self: *TransferRing) void {
        if (self.slots.len > 0) self.allocator.free(self.slots);
        if (self.backing.len > 0) self.allocator.free(self.backing);
        self.slots = &.{};
        self.backing = &.{};
        self.slot_bytes = 0;
        self.next_acquire_cursor = 0;
    }

    /// Acquire the next `.idle` staging slot in round-robin order, transitioning it to `.staging`.
    /// Returns `null` when all slots are busy (`.staging`, `.in_flight`, or `.ready`).
    pub fn acquireStaging(self: *TransferRing) ?*TransferSlot {
        const n = self.slots.len;
        if (n == 0) return null;

        for (0..n) |step| {
            const idx = (self.next_acquire_cursor + step) % n;
            const slot = &self.slots[idx];
            if (slot.state == .idle) {
                slot.state = .staging;
                slot.generation = 0;
                slot.byte_len = 0;
                self.next_acquire_cursor = (idx + 1) % n;
                return slot;
            }
        }
        return null;
    }

    /// Submit a `.staging` slot as `.in_flight` tagged with monotonic fence `gen` and payload `byte_len`.
    pub fn markInFlight(self: *TransferRing, slot_idx: usize, gen: u64, byte_len: usize) TransferError!void {
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        if (byte_len > self.slot_bytes) return error.PayloadTooLarge;

        const slot = &self.slots[slot_idx];
        if (slot.state != .staging) return error.InvalidStateTransition;

        slot.generation = gen;
        slot.byte_len = byte_len;
        slot.state = .in_flight;
    }

    /// Complete all `.in_flight` slots whose `generation <= gen` (monotonic fence semantics),
    /// transitioning them to `.ready`. Returns the number of slots newly marked `.ready`.
    pub fn completeGeneration(self: *TransferRing, gen: u64) usize {
        var completed: usize = 0;
        for (self.slots) |*slot| {
            if (slot.state == .in_flight and slot.generation <= gen) {
                slot.state = .ready;
                completed += 1;
            }
        }
        return completed;
    }

    /// Return the oldest `.ready` slot (lowest `generation`, tie-break lowest `slot_idx`),
    /// or `null` if no slot is ready to consume.
    pub fn peekReady(self: *TransferRing) ?*TransferSlot {
        var best: ?*TransferSlot = null;
        for (self.slots) |*slot| {
            if (slot.state != .ready) continue;
            if (best == null or
                slot.generation < best.?.generation or
                (slot.generation == best.?.generation and slot.slot_idx < best.?.slot_idx))
            {
                best = slot;
            }
        }
        return best;
    }

    /// Release a `.ready` slot (or abort a `.staging` slot) back to `.idle`.
    /// Rejects releasing an `.in_flight` slot to prevent DMA use-after-free.
    pub fn releaseSlot(self: *TransferRing, slot_idx: usize) TransferError!void {
        if (slot_idx >= self.slots.len) return error.InvalidSlot;
        const slot = &self.slots[slot_idx];
        switch (slot.state) {
            .ready, .staging => {
                slot.state = .idle;
                slot.generation = 0;
                slot.byte_len = 0;
            },
            .in_flight => return error.SlotInFlight,
            .idle => return error.InvalidStateTransition,
        }
    }

    /// Number of slots currently `.in_flight`.
    pub fn inFlightCount(self: *const TransferRing) usize {
        var cnt: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .in_flight) cnt += 1;
        }
        return cnt;
    }

    /// Number of slots currently `.ready`.
    pub fn readyCount(self: *const TransferRing) usize {
        var cnt: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .ready) cnt += 1;
        }
        return cnt;
    }

    /// Number of slots currently `.idle`.
    pub fn idleCount(self: *const TransferRing) usize {
        var cnt: usize = 0;
        for (self.slots) |slot| {
            if (slot.state == .idle) cnt += 1;
        }
        return cnt;
    }

    pub fn slotCount(self: *const TransferRing) usize {
        return self.slots.len;
    }
};
