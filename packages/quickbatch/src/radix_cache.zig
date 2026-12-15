//! `RadixPrefixCache` — Page-Granular Prefix KV Cache with Pinning and Deterministic LRU Eviction.
//!
//! Maps full-page token blocks (`page_size` tokens per block) to physical `quicksilver.ext.KvPool`
//! page IDs so requests sharing system prompts, tool schemas, or multi-turn history reuse cached
//! KV pages with zero recompute. Unpinned leaf blocks evict in strict LRU order when free pages
//! run low.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const PrefixMatch = struct {
    /// Number of matched full pages (prefix tokens covered = `matched_pages * page_size`).
    matched_pages: usize = 0,
    /// Deepest matched node index (used to pin/unpin the prefix chain while a request runs).
    leaf_node: u32 = 0,
};

const Node = struct {
    parent: u32 = 0,
    /// Physical KV page ID (`null` for sentinel root node 0).
    page_id: ?u32 = null,
    /// Exact block hash (Wyhash of `page_size` tokens) + token copy for collision-free verification.
    block_hash: u64 = 0,
    tokens: []i32 = &.{},
    children: std.ArrayListUnmanaged(u32) = .empty,
    pin_count: u32 = 0,
    last_access_tick: u64 = 0,
    alive: bool = true,
};

pub const RadixPrefixCache = struct {
    allocator: Allocator,
    page_size: usize,
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    tick: u64 = 1,

    pub fn init(allocator: Allocator, page_size: usize) !RadixPrefixCache {
        if (page_size == 0) return error.InvalidShape;
        var self: RadixPrefixCache = .{
            .allocator = allocator,
            .page_size = page_size,
        };
        try self.nodes.append(allocator, .{ .parent = 0, .page_id = null, .alive = true });
        return self;
    }

    pub fn deinit(self: *RadixPrefixCache) void {
        for (self.nodes.items) |*n| {
            if (n.tokens.len > 0) self.allocator.free(n.tokens);
            n.children.deinit(self.allocator);
        }
        self.nodes.deinit(self.allocator);
    }

    fn hashBlock(toks: []const i32) u64 {
        return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(toks));
    }

    /// Match the longest prefix of `tokens` (at `page_size` granularity), copying matched physical
    /// page IDs into `out_pages` and updating LRU timestamps along the matched path.
    pub fn matchPrefix(self: *RadixPrefixCache, tokens: []const i32, out_pages: []u32) PrefixMatch {
        const full_pages = @min(tokens.len / self.page_size, out_pages.len);
        var cur: u32 = 0;
        var matched: usize = 0;
        self.tick += 1;
        const now = self.tick;

        for (0..full_pages) |p| {
            const blk = tokens[p * self.page_size .. (p + 1) * self.page_size];
            const h = hashBlock(blk);
            var next_node: ?u32 = null;
            for (self.nodes.items[cur].children.items) |cid| {
                const cn = &self.nodes.items[cid];
                if (cn.alive and cn.block_hash == h and std.mem.eql(i32, cn.tokens, blk)) {
                    next_node = cid;
                    break;
                }
            }
            const cid = next_node orelse break;
            self.nodes.items[cid].last_access_tick = now;
            out_pages[matched] = self.nodes.items[cid].page_id.?;
            matched += 1;
            cur = cid;
        }
        return .{ .matched_pages = matched, .leaf_node = cur };
    }

    /// Insert a full-page prefix chain `tokens` -> `page_ids` into the radix tree.
    /// Existing identical prefix blocks are reused (their original `page_id` is preserved);
    /// returns the leaf node ID and the count of newly inserted pages.
    pub fn insertPrefix(
        self: *RadixPrefixCache,
        tokens: []const i32,
        page_ids: []const u32,
    ) !struct { leaf_node: u32, inserted_pages: usize } {
        const full_pages = @min(tokens.len / self.page_size, page_ids.len);
        var cur: u32 = 0;
        var inserted: usize = 0;
        self.tick += 1;
        const now = self.tick;

        for (0..full_pages) |p| {
            const blk = tokens[p * self.page_size .. (p + 1) * self.page_size];
            const h = hashBlock(blk);
            var existing: ?u32 = null;
            for (self.nodes.items[cur].children.items) |cid| {
                const cn = &self.nodes.items[cid];
                if (cn.alive and cn.block_hash == h and std.mem.eql(i32, cn.tokens, blk)) {
                    existing = cid;
                    break;
                }
            }
            if (existing) |cid| {
                self.nodes.items[cid].last_access_tick = now;
                cur = cid;
                continue;
            }
            const tok_copy = try self.allocator.dupe(i32, blk);
            errdefer self.allocator.free(tok_copy);
            const new_id: u32 = @intCast(self.nodes.items.len);
            try self.nodes.append(self.allocator, .{
                .parent = cur,
                .page_id = page_ids[p],
                .block_hash = h,
                .tokens = tok_copy,
                .last_access_tick = now,
                .alive = true,
            });
            errdefer _ = self.nodes.pop();
            try self.nodes.items[cur].children.append(self.allocator, new_id);
            inserted += 1;
            cur = new_id;
        }
        return .{ .leaf_node = cur, .inserted_pages = inserted };
    }

    /// Pin all alive nodes from `leaf_node` up to root so they cannot be evicted while in-flight.
    pub fn pinChain(self: *RadixPrefixCache, leaf_node: u32) void {
        var cur = leaf_node;
        while (cur != 0 and cur < self.nodes.items.len) {
            if (!self.nodes.items[cur].alive) break;
            self.nodes.items[cur].pin_count += 1;
            cur = self.nodes.items[cur].parent;
        }
    }

    /// Unpin all nodes from `leaf_node` up to root once a request finishes.
    pub fn unpinChain(self: *RadixPrefixCache, leaf_node: u32) void {
        var cur = leaf_node;
        while (cur != 0 and cur < self.nodes.items.len) {
            if (self.nodes.items[cur].pin_count > 0) {
                self.nodes.items[cur].pin_count -= 1;
            }
            cur = self.nodes.items[cur].parent;
        }
    }

    /// Evict up to `out_freed_pages.len` unpinned leaf blocks in deterministic LRU order
    /// (oldest `last_access_tick` first, lowest node index tie-break).
    /// Returns the number of evicted physical page IDs written to `out_freed_pages`.
    pub fn evictLru(self: *RadixPrefixCache, out_freed_pages: []u32) usize {
        var evicted: usize = 0;
        while (evicted < out_freed_pages.len) {
            var best_idx: ?u32 = null;
            var best_tick: u64 = std.math.maxInt(u64);
            for (self.nodes.items[1..], 1..) |*n, idx| {
                if (!n.alive or n.pin_count > 0) continue;
                // Only evict leaves (no alive children).
                var has_alive_child = false;
                for (n.children.items) |cid| {
                    if (self.nodes.items[cid].alive) {
                        has_alive_child = true;
                        break;
                    }
                }
                if (has_alive_child) continue;
                if (best_idx == null or n.last_access_tick < best_tick) {
                    best_tick = n.last_access_tick;
                    best_idx = @intCast(idx);
                }
            }
            const vic_id = best_idx orelse break;
            const vic = &self.nodes.items[vic_id];
            const parent_id = vic.parent;
            vic.alive = false;
            if (vic.page_id) |pid| {
                out_freed_pages[evicted] = pid;
                evicted += 1;
            }
            if (vic.tokens.len > 0) {
                self.allocator.free(vic.tokens);
                vic.tokens = &.{};
            }
            vic.children.deinit(self.allocator);
            vic.children = .empty;
            // Remove `vic_id` from parent's children list so lookups don't degrade over time.
            const p_children = &self.nodes.items[parent_id].children;
            for (p_children.items, 0..) |cid, ci| {
                if (cid == vic_id) {
                    _ = p_children.swapRemove(ci);
                    break;
                }
            }
        }
        return evicted;
    }

    pub fn cachedPageCount(self: *const RadixPrefixCache) usize {
        var cnt: usize = 0;
        for (self.nodes.items[1..]) |n| {
            if (n.alive and n.page_id != null) cnt += 1;
        }
        return cnt;
    }
};
