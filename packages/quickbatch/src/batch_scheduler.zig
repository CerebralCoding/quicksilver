//! `BatchScheduler` — Continuous Batching State Machine (Chunked Prefill + Batched Decode).
//!
//! Coordinates request admission, chunked prefill token budgets, active decode lane assignment
//! (up to `max_batch_size`, e.g., `B = 64`), and completion/cancellation cleanly in pure CPU
//! metadata so serving engines drive `quicksilver.ext` graphs with zero ad-hoc lane bookkeeping.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const BatchSchedulerConfig = struct {
    max_batch_size: usize = 64,
    max_prefill_chunk_tokens: usize = 2048,
    max_draft_tokens: usize = 8,
};

pub const RequestPhase = enum(u8) {
    queued,
    prefilling,
    decoding,
    finished,
    cancelled,
};

pub const RequestState = struct {
    request_id: u64,
    phase: RequestPhase = .queued,
    lane: ?u16 = null,
    prompt_len: usize,
    prefilled_tokens: usize = 0,
    generated_tokens: usize = 0,
    max_new_tokens: usize,
    prefix_leaf_node: u32 = 0,

    pub fn remainingPrefill(self: RequestState) usize {
        return if (self.prompt_len > self.prefilled_tokens) self.prompt_len - self.prefilled_tokens else 0;
    }
};

pub const PrefillSlice = struct {
    request_id: u64,
    lane: u16,
    start_pos: usize,
    num_tokens: usize,
};

pub const DecodeLane = struct {
    request_id: u64,
    lane: u16,
    seq_pos: usize,
    draft_budget: usize,
};

pub const StepPlan = struct {
    prefill: []PrefillSlice,
    decode: []DecodeLane,

    pub fn deinit(self: *StepPlan, allocator: Allocator) void {
        allocator.free(self.prefill);
        allocator.free(self.decode);
    }
};

pub const BatchScheduler = struct {
    allocator: Allocator,
    cfg: BatchSchedulerConfig,
    requests: std.ArrayListUnmanaged(RequestState) = .empty,
    lane_owner: []?u64,

    pub fn init(allocator: Allocator, cfg: BatchSchedulerConfig) !BatchScheduler {
        if (cfg.max_batch_size == 0 or cfg.max_batch_size > std.math.maxInt(u16) or cfg.max_prefill_chunk_tokens == 0) {
            return error.InvalidShape;
        }
        const lane_owner = try allocator.alloc(?u64, cfg.max_batch_size);
        @memset(lane_owner, null);
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .lane_owner = lane_owner,
        };
    }

    pub fn deinit(self: *BatchScheduler) void {
        self.requests.deinit(self.allocator);
        self.allocator.free(self.lane_owner);
    }

    pub fn enqueue(self: *BatchScheduler, request_id: u64, prompt_len: usize, cached_prefix_tokens: usize, max_new_tokens: usize) !void {
        if (prompt_len == 0 or max_new_tokens == 0) return error.InvalidShape;
        const pre = @min(cached_prefix_tokens, prompt_len);
        try self.requests.append(self.allocator, .{
            .request_id = request_id,
            .phase = .queued,
            .prompt_len = prompt_len,
            .prefilled_tokens = pre,
            .max_new_tokens = max_new_tokens,
        });
    }

    fn allocLane(self: *BatchScheduler, request_id: u64) ?u16 {
        for (self.lane_owner, 0..) |*slot, i| {
            if (slot.* == null) {
                slot.* = request_id;
                return @intCast(i);
            }
        }
        return null;
    }

    fn releaseLane(self: *BatchScheduler, lane: u16) void {
        if (lane < self.lane_owner.len) {
            self.lane_owner[lane] = null;
        }
    }

    /// Admit queued requests into free lanes and build the next step's chunked prefill + decode plan.
    pub fn planNextStep(self: *BatchScheduler, allocator: Allocator) !StepPlan {
        // 1. Admit queued requests into available lanes in FIFO order.
        for (self.requests.items) |*req| {
            if (req.phase != .queued) continue;
            const lane = self.allocLane(req.request_id) orelse break;
            req.lane = lane;
            req.phase = if (req.remainingPrefill() > 0) .prefilling else .decoding;
        }

        var pre_list: std.ArrayListUnmanaged(PrefillSlice) = .empty;
        errdefer pre_list.deinit(allocator);
        var dec_list: std.ArrayListUnmanaged(DecodeLane) = .empty;
        errdefer dec_list.deinit(allocator);

        var prefill_budget = self.cfg.max_prefill_chunk_tokens;

        // 2. Schedule chunked prefill slices within `max_prefill_chunk_tokens` and all active decode lanes.
        for (self.requests.items) |req| {
            const lane = req.lane orelse continue;
            switch (req.phase) {
                .prefilling => {
                    if (prefill_budget == 0) continue;
                    const take = @min(req.remainingPrefill(), prefill_budget);
                    if (take == 0) continue;
                    try pre_list.append(allocator, .{
                        .request_id = req.request_id,
                        .lane = lane,
                        .start_pos = req.prefilled_tokens,
                        .num_tokens = take,
                    });
                    prefill_budget -= take;
                },
                .decoding => {
                    const rem = if (req.max_new_tokens > req.generated_tokens) req.max_new_tokens - req.generated_tokens else 0;
                    if (rem == 0) continue;
                    try dec_list.append(allocator, .{
                        .request_id = req.request_id,
                        .lane = lane,
                        .seq_pos = req.prompt_len + req.generated_tokens,
                        .draft_budget = @min(self.cfg.max_draft_tokens, rem),
                    });
                },
                else => {},
            }
        }

        const prefill = try pre_list.toOwnedSlice(allocator);
        errdefer allocator.free(prefill);
        const decode = try dec_list.toOwnedSlice(allocator);
        return .{
            .prefill = prefill,
            .decode = decode,
        };
    }

    pub fn commitPrefill(self: *BatchScheduler, request_id: u64, tokens_processed: usize) void {
        for (self.requests.items) |*req| {
            if (req.request_id != request_id or req.phase != .prefilling) continue;
            req.prefilled_tokens = @min(req.prompt_len, req.prefilled_tokens +| tokens_processed);
            if (req.prefilled_tokens >= req.prompt_len) {
                req.phase = .decoding;
            }
            return;
        }
    }

    pub fn commitDecode(self: *BatchScheduler, request_id: u64, accepted_tokens: usize, hit_eos: bool) void {
        for (self.requests.items, 0..) |*req, idx| {
            if (req.request_id != request_id or req.phase != .decoding) continue;
            req.generated_tokens +|= accepted_tokens;
            if (hit_eos or req.generated_tokens >= req.max_new_tokens) {
                req.phase = .finished;
                if (req.lane) |l| {
                    self.releaseLane(l);
                    req.lane = null;
                }
                _ = self.requests.orderedRemove(idx);
            }
            return;
        }
    }

    pub fn cancel(self: *BatchScheduler, request_id: u64) bool {
        for (self.requests.items, 0..) |*req, idx| {
            if (req.request_id != request_id) continue;
            if (req.phase == .finished or req.phase == .cancelled) return false;
            req.phase = .cancelled;
            if (req.lane) |l| {
                self.releaseLane(l);
                req.lane = null;
            }
            _ = self.requests.orderedRemove(idx);
            return true;
        }
        return false;
    }

    pub fn activeLaneCount(self: *const BatchScheduler) usize {
        var n: usize = 0;
        for (self.lane_owner) |o| {
            if (o != null) n += 1;
        }
        return n;
    }
};
