const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const hal = @import("../hal/device.zig");

pub const PageId = u32;
pub const NONE: u32 = std.math.maxInt(u32);

pub const Tier = enum(u8) {
    none,
    vram,
    ram,
    disk,
};

pub const TransferKind = enum(u8) {
    idle,
    h2d,
    d2h,
};

pub const SlruSeg = enum(u8) {
    none,
    probationary,
    protected,
};

pub const PageEntry = struct {
    tier: Tier = .none,
    transfer: TransferKind = .idle,
    dirty: bool = false,
    has_disk: bool = false,
    pin_count: u16 = 0,
    vram_slot: u32 = NONE,
    ram_slot: u32 = NONE,
    disk_offset: u64 = 0,
    hot_score: f32 = 0.0,
    inflight_sig: ?hal.Signal = null,
    inflight_batch: u8 = 0,
};

pub const BatchSlot = struct {
    sig: ?hal.Signal = null,
    active: bool = false,
};

pub const VramSlotMeta = struct {
    page_id: u32 = NONE,
    seg: SlruSeg = .none,
    prev: u32 = NONE,
    next: u32 = NONE,
};

pub const Stats = struct {
    hits_vram: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    evictions_disk: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_disk_read: u64 = 0,
    bytes_disk_write: u64 = 0,
};

pub const PoolConfig = struct {
    dev_idx: u32 = 0,
    page_bytes: usize,
    num_pages: usize,
    num_vram_slots: usize,
    num_ram_slots: usize,
    protected_ratio_pct: u8 = 75,
    disk_fd: ?util.os.fd_t = null,
    vram_kind: hal.MemKind = .device_cached,
};

pub const pwriteExactFd = util.os.pwriteExactFd;

/// Shared 3-tier virtual page pool (VRAM <-> Pinned Host RAM <-> Disk) with scan-resistant
/// SLRU eviction, AQL/HIP signal pin-guards, and cross-queue async DMA overlap.
/// Supports both KV blocks and MoE expert slabs without touching compute kernels.
pub const VirtualPagePool = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    cfg: PoolConfig,
    prot_cap: usize,

    vram_buf: ?hal.GpuBuf = null,
    ram_buf: ?hal.GpuBuf = null,
    host_vram_emu: ?[]u8 = null,
    host_ram_emu: ?[]u8 = null,

    entries: []PageEntry,
    vram_slots: []VramSlotMeta,
    vram_free: []u32,
    vram_free_len: usize,
    ram_free: []u32,
    ram_free_len: usize,
    inflight_pages: std.ArrayList(u32) = .empty,
    sig_pool: std.ArrayList(hal.Signal) = .empty,
    batch_slots: [8]BatchSlot = @splat(.{}),

    prob_head: u32 = NONE,
    prob_tail: u32 = NONE,
    prob_len: usize = 0,
    prot_head: u32 = NONE,
    prot_tail: u32 = NONE,
    prot_len: usize = 0,

    stats: Stats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: PoolConfig,
    ) !VirtualPagePool {
        if (cfg.page_bytes == 0 or (cfg.page_bytes & 255) != 0) return error.InvalidAlignment;
        if (cfg.num_pages == 0 or cfg.num_vram_slots == 0) return error.InvalidArgs;

        const prot_cap: usize = if (cfg.num_vram_slots >= 2)
            @min(cfg.num_vram_slots - 1, @max(@as(usize, 1), (cfg.num_vram_slots * cfg.protected_ratio_pct) / 100))
        else
            0;

        var self = VirtualPagePool{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .cfg = cfg,
            .prot_cap = prot_cap,
            .entries = try allocator.alloc(PageEntry, cfg.num_pages),
            .vram_slots = try allocator.alloc(VramSlotMeta, cfg.num_vram_slots),
            .vram_free = try allocator.alloc(u32, cfg.num_vram_slots),
            .vram_free_len = cfg.num_vram_slots,
            .ram_free = try allocator.alloc(u32, cfg.num_ram_slots),
            .ram_free_len = cfg.num_ram_slots,
        };
        errdefer {
            allocator.free(self.entries);
            allocator.free(self.vram_slots);
            allocator.free(self.vram_free);
            allocator.free(self.ram_free);
        }

        @memset(self.entries, .{});
        @memset(self.vram_slots, .{});
        for (0..cfg.num_vram_slots) |s| {
            self.vram_free[s] = @intCast(cfg.num_vram_slots - 1 - s);
        }
        for (0..cfg.num_ram_slots) |s| {
            self.ram_free[s] = @intCast(cfg.num_ram_slots - 1 - s);
        }

        const vram_bytes = cfg.num_vram_slots * cfg.page_bytes;
        const ram_bytes = cfg.num_ram_slots * cfg.page_bytes;
        if (device) |dev| {
            self.vram_buf = try dev.allocMem(cfg.dev_idx, vram_bytes, cfg.vram_kind);
            errdefer if (self.vram_buf) |vb| dev.freeMem(vb);
            if (ram_bytes > 0) {
                // On macOS UT4G, keep large Tier-2 RAM pools in regular aligned RAM (transferred async
                // via hipMemcpyAsync staging) so we never exhaust the bounded Thunderbolt DMA aperture.
                const prefer_host_alloc = (comptime builtin.os.tag == .macos) and ram_bytes > 8 * 1024 * 1024;
                if (!prefer_host_alloc) {
                    self.ram_buf = dev.allocMem(cfg.dev_idx, ram_bytes, .host_pinned) catch |err| switch (err) {
                        error.OutOfMemory, error.Unsupported => null,
                        else => return err,
                    };
                }
                if (self.ram_buf == null) {
                    self.host_ram_emu = try allocator.alignedAlloc(u8, .fromByteUnits(64), ram_bytes);
                }
            }
        } else {
            self.host_vram_emu = try allocator.alloc(u8, vram_bytes);
            errdefer if (self.host_vram_emu) |hv| allocator.free(hv);
            @memset(self.host_vram_emu.?, 0);
            if (ram_bytes > 0) {
                self.host_ram_emu = try allocator.alignedAlloc(u8, .fromByteUnits(64), ram_bytes);
                @memset(self.host_ram_emu.?, 0);
            }
        }
        return self;
    }

    pub fn deinit(self: *VirtualPagePool) void {
        self.drainAll() catch {};
        self.inflight_pages.deinit(self.allocator);
        if (self.device) |dev| {
            for (self.sig_pool.items) |sig| dev.freeSignal(self.cfg.dev_idx, sig);
            for (&self.batch_slots) |*bs| {
                if (bs.sig) |sig| dev.freeSignal(self.cfg.dev_idx, sig);
                bs.* = .{};
            }
            if (self.ram_buf) |rb| dev.freeMem(rb);
            if (self.vram_buf) |vb| dev.freeMem(vb);
        }
        self.sig_pool.deinit(self.allocator);
        if (self.host_ram_emu) |hr| self.allocator.free(@as([]align(64) u8, @alignCast(hr)));
        if (self.host_vram_emu) |hv| self.allocator.free(hv);
        self.allocator.free(self.entries);
        self.allocator.free(self.vram_slots);
        self.allocator.free(self.vram_free);
        self.allocator.free(self.ram_free);
    }

    pub fn vramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_vram_slots);
        const off = @as(u64, slot) * self.cfg.page_bytes;
        if (self.vram_buf) |vb| return vb.va + off;
        return @intFromPtr(self.host_vram_emu.?.ptr) + off;
    }

    pub fn ramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_ram_slots);
        const off = @as(u64, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_ram_slots) return null;
        const off = @as(usize, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.cfg.page_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.cfg.page_bytes];
        return null;
    }

    pub fn vramSlotEmuSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_vram_slots) return null;
        const hr = self.host_vram_emu orelse return null;
        const off = @as(usize, slot) * self.cfg.page_bytes;
        return hr[off .. off + self.cfg.page_bytes];
    }

    pub fn allocRamSlot(self: *VirtualPagePool) !u32 {
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *VirtualPagePool, slot: u32) void {
        if (slot == NONE or slot >= self.cfg.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.cfg.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn bindRamPage(self: *VirtualPagePool, page_id: PageId, ram_slot: u32, dirty: bool) void {
        std.debug.assert(page_id < self.cfg.num_pages and ram_slot < self.cfg.num_ram_slots);
        const e = &self.entries[page_id];
        e.tier = .ram;
        e.transfer = .idle;
        e.dirty = dirty;
        e.ram_slot = ram_slot;
    }

    pub fn bindVramPage(self: *VirtualPagePool, page_id: PageId, dirty: bool) !u32 {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];
        if (e.vram_slot != NONE) {
            e.tier = .vram;
            e.dirty = e.dirty or dirty;
            self.touch(page_id);
            return e.vram_slot;
        }
        const slot = try self.allocOrEvictVramSlot();
        e.tier = .vram;
        e.transfer = .idle;
        e.dirty = dirty;
        e.vram_slot = slot;
        self.vram_slots[slot].page_id = page_id;
        self.slruInsertProbHead(slot);
        return slot;
    }

    pub fn bindDiskPage(self: *VirtualPagePool, page_id: PageId, disk_offset: u64) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];
        e.tier = .disk;
        e.transfer = .idle;
        e.dirty = false;
        e.has_disk = true;
        e.disk_offset = disk_offset;
    }

    pub fn markDirty(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].dirty = true;
    }

    pub fn pin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].pin_count +|= 1;
    }

    pub fn unpin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        if (self.entries[page_id].pin_count > 0) {
            self.entries[page_id].pin_count -= 1;
        }
    }

    pub fn setPageScore(self: *VirtualPagePool, page_id: PageId, score: f32) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].hot_score = score;
    }

    pub fn bumpPageScore(self: *VirtualPagePool, page_id: PageId, delta: f32) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].hot_score += delta;
    }

    pub fn promoteToProtected(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        if (self.prot_cap == 0) return;
        const slot = self.entries[page_id].vram_slot;
        if (slot == NONE) return;
        const seg = self.vram_slots[slot].seg;
        if (seg == .protected and self.prot_head == slot) return;
        if (seg != .none) self.slruUnlink(slot);
        self.slruInsertHead(slot, .protected);
        if (self.prot_len > self.prot_cap) {
            const demote = self.prot_tail;
            if (demote != NONE) {
                self.slruUnlink(demote);
                self.slruInsertHead(demote, .probationary);
            }
        }
    }

    // -----------------------------------------------------------------------
    // O(1) Intrusive SLRU (Probationary + Protected queues over vram_slots)
    // -----------------------------------------------------------------------

    fn slruUnlink(self: *VirtualPagePool, slot: u32) void {
        const m = &self.vram_slots[slot];
        if (m.seg == .none) return;
        const head: *u32 = if (m.seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (m.seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (m.seg == .probationary) &self.prob_len else &self.prot_len;

        if (m.prev != NONE) {
            self.vram_slots[m.prev].next = m.next;
        } else {
            head.* = m.next;
        }
        if (m.next != NONE) {
            self.vram_slots[m.next].prev = m.prev;
        } else {
            tail.* = m.prev;
        }
        m.prev = NONE;
        m.next = NONE;
        m.seg = .none;
        len_p.* -= 1;
    }

    fn slruInsertHead(self: *VirtualPagePool, slot: u32, seg: SlruSeg) void {
        std.debug.assert(seg != .none);
        const m = &self.vram_slots[slot];
        std.debug.assert(m.seg == .none);
        const head: *u32 = if (seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (seg == .probationary) &self.prob_len else &self.prot_len;

        m.seg = seg;
        m.prev = NONE;
        m.next = head.*;
        if (head.* != NONE) {
            self.vram_slots[head.*].prev = slot;
        } else {
            tail.* = slot;
        }
        head.* = slot;
        len_p.* += 1;
    }

    fn slruInsertProbHead(self: *VirtualPagePool, slot: u32) void {
        self.slruInsertHead(slot, .probationary);
    }

    /// Promotes hits in probationary -> protected (demoting protected tail if over cap),
    /// and moves protected hits to protected head.
    pub fn touch(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const slot = self.entries[page_id].vram_slot;
        if (slot == NONE) return;
        const seg = self.vram_slots[slot].seg;
        if (seg == .protected) {
            if (self.prot_head != slot) {
                self.slruUnlink(slot);
                self.slruInsertHead(slot, .protected);
            }
            return;
        }
        if (seg == .probationary and self.prot_cap > 0) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .protected);
            if (self.prot_len > self.prot_cap) {
                const demote = self.prot_tail;
                if (demote != NONE) {
                    self.slruUnlink(demote);
                    self.slruInsertHead(demote, .probationary);
                }
            }
            return;
        }
        if (seg == .probationary and self.prob_head != slot) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .probationary);
        }
    }

    // -----------------------------------------------------------------------
    // Async Transfer Tracking & Completion
    // -----------------------------------------------------------------------

    fn acquireSignal(self: *VirtualPagePool, dev: hal.DeviceHAL) !hal.Signal {
        if (self.sig_pool.items.len > 0) {
            return self.sig_pool.pop().?;
        }
        return dev.allocSignal(self.cfg.dev_idx);
    }

    fn releaseSignal(self: *VirtualPagePool, dev: hal.DeviceHAL, sig: hal.Signal) void {
        if (self.sig_pool.items.len < 64) {
            self.sig_pool.append(self.allocator, sig) catch {
                dev.freeSignal(self.cfg.dev_idx, sig);
            };
        } else {
            dev.freeSignal(self.cfg.dev_idx, sig);
        }
    }

    fn completeTransfer(self: *VirtualPagePool, page_id: PageId) void {
        const e = &self.entries[page_id];
        if (e.inflight_sig) |sig| {
            if (self.device) |dev| self.releaseSignal(dev, sig);
            e.inflight_sig = null;
        }
        e.inflight_batch = 0;
        switch (e.transfer) {
            .h2d => {
                e.transfer = .idle;
                e.tier = .vram;
                if (e.vram_slot != NONE and self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            },
            .d2h => {
                e.transfer = .idle;
                const slot = e.vram_slot;
                if (slot != NONE) {
                    self.slruUnlink(slot);
                    self.vram_slots[slot] = .{};
                    self.vram_free[self.vram_free_len] = slot;
                    self.vram_free_len += 1;
                    e.vram_slot = NONE;
                }
                e.tier = if (e.ram_slot != NONE) .ram else if (e.has_disk) .disk else .none;
            },
            .idle => {},
        }
    }

    fn completeBatchSlot(self: *VirtualPagePool, bi: usize) void {
        self.batch_slots[bi].active = false;
        const tag: u8 = @intCast(bi + 1);
        var i: usize = 0;
        while (i < self.inflight_pages.items.len) {
            const pid = self.inflight_pages.items[i];
            if (self.entries[pid].inflight_batch == tag) {
                self.completeTransfer(pid);
                _ = self.inflight_pages.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Reaps any finished async H2D/D2H transfers without blocking.
    pub fn pollCompletions(self: *VirtualPagePool) void {
        const dev = self.device orelse return;
        for (&self.batch_slots) |*bs| {
            if (bs.active) {
                if (bs.sig == null or dev.pollSignal(&bs.sig.?)) {
                    bs.active = false;
                }
            }
        }
        var i: usize = 0;
        while (i < self.inflight_pages.items.len) {
            const pid = self.inflight_pages.items[i];
            const e = &self.entries[pid];
            if (e.transfer == .idle) {
                _ = self.inflight_pages.swapRemove(i);
                continue;
            }
            const done = if (e.inflight_batch != 0)
                !self.batch_slots[e.inflight_batch - 1].active
            else if (e.inflight_sig) |*sig|
                dev.pollSignal(sig)
            else
                true;
            if (done) {
                self.completeTransfer(pid);
                _ = self.inflight_pages.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    fn waitPageTransfer(self: *VirtualPagePool, page_id: PageId) !void {
        const e = &self.entries[page_id];
        if (e.transfer == .idle) return;
        if (e.inflight_batch != 0) {
            const bi: usize = e.inflight_batch - 1;
            if (self.device) |dev| {
                if (self.batch_slots[bi].active) {
                    if (self.batch_slots[bi].sig) |*sig| {
                        const q = self.q_copy orelse return error.InvalidGpu;
                        try dev.waitSignal(q, sig, 30_000_000_000);
                    }
                }
            }
            self.completeBatchSlot(bi);
            return;
        }
        if (self.device) |dev| {
            if (e.inflight_sig) |*sig| {
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.waitSignal(q, sig, 30_000_000_000);
            }
        }
        self.completeTransfer(page_id);
        for (self.inflight_pages.items, 0..) |pid, idx| {
            if (pid == page_id) {
                _ = self.inflight_pages.swapRemove(idx);
                break;
            }
        }
    }

    pub fn drainAll(self: *VirtualPagePool) !void {
        while (self.inflight_pages.items.len > 0) {
            const pid = self.inflight_pages.items[self.inflight_pages.items.len - 1];
            try self.waitPageTransfer(pid);
        }
        if (self.device) |dev| {
            for (&self.batch_slots) |*bs| {
                if (bs.active) {
                    if (bs.sig) |*sig| {
                        const q = self.q_copy orelse return error.InvalidGpu;
                        try dev.waitSignal(q, sig, 30_000_000_000);
                    }
                    bs.active = false;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Eviction & Allocation
    // -----------------------------------------------------------------------

    fn findEvictCandidateInSeg(self: *const VirtualPagePool, tail: u32) ?u32 {
        var cur = tail;
        var best_slot: ?u32 = null;
        var best_score: f32 = std.math.inf(f32);
        var scanned: usize = 0;
        while (cur != NONE and scanned < 8) {
            const m = self.vram_slots[cur];
            const pid = m.page_id;
            if (pid != NONE) {
                const e = self.entries[pid];
                if (e.pin_count == 0 and e.transfer == .idle) {
                    if (best_slot == null or e.hot_score < best_score) {
                        best_slot = cur;
                        best_score = e.hot_score;
                        if (e.hot_score == 0.0) break;
                    }
                    scanned += 1;
                }
            }
            cur = m.prev;
        }
        return best_slot;
    }

    pub fn evictOneVramSlot(self: *VirtualPagePool) !u32 {
        self.pollCompletions();

        // Wait on an in-flight D2H if one is about to free a slot before evicting another page.
        if (self.vram_free_len == 0) {
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .d2h) {
                    try self.waitPageTransfer(pid);
                    break;
                }
            }
        }
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }

        const cand = self.findEvictCandidateInSeg(self.prob_tail) orelse
            self.findEvictCandidateInSeg(self.prot_tail) orelse blk: {
            // Drain an idle-able in-flight H2D transfer if all remaining pages are busy/pinned.
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .h2d and self.entries[pid].pin_count == 0) {
                    try self.waitPageTransfer(pid);
                    break;
                }
            }
            break :blk self.findEvictCandidateInSeg(self.prob_tail) orelse
                self.findEvictCandidateInSeg(self.prot_tail) orelse
                return error.AllSlotsPinned;
        };

        const victim_pid = self.vram_slots[cand].page_id;
        try self.evictSpecificPageToLowerTier(victim_pid, true);
        if (self.vram_free_len == 0) return error.OutOfMemory;
        self.vram_free_len -= 1;
        return self.vram_free[self.vram_free_len];
    }

    fn allocOrEvictVramSlot(self: *VirtualPagePool) !u32 {
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }
        return self.evictOneVramSlot();
    }

    fn evictSpecificPageToLowerTier(self: *VirtualPagePool, page_id: PageId, sync_wait: bool) !void {
        const e = &self.entries[page_id];
        if (e.pin_count > 0) return error.PagePinned;
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.tier != .vram or e.vram_slot == NONE) return;

        const vslot = e.vram_slot;
        if (!e.dirty and e.ram_slot != NONE) {
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .ram;
            self.stats.evictions_clean += 1;
            return;
        }
        if (!e.dirty and e.has_disk and self.cfg.disk_fd != null) {
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .disk;
            self.stats.evictions_clean += 1;
            return;
        }

        const rslot = if (e.ram_slot != NONE) e.ram_slot else try self.allocRamSlot();
        e.ram_slot = rslot;
        e.dirty = false;
        self.stats.evictions_dirty_d2h += 1;
        self.stats.bytes_d2h += self.cfg.page_bytes;

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try self.acquireSignal(dev);
            errdefer self.releaseSignal(dev, sig);
            try dev.submitCopyAsync(q, self.ramSlotVa(rslot), self.vramSlotVa(vslot), self.cfg.page_bytes, &sig);
            e.transfer = .d2h;
            e.inflight_sig = sig;
            e.inflight_batch = 0;
            try self.inflight_pages.append(self.allocator, page_id);
            if (sync_wait) try self.waitPageTransfer(page_id);
        } else {
            const src = self.vramSlotEmuSlice(vslot).?;
            const dst = self.ramSlotSlice(rslot).?;
            @memcpy(dst, src);
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .ram;
        }
    }

    pub fn demoteToRam(self: *VirtualPagePool, page_id: PageId) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        try self.evictSpecificPageToLowerTier(page_id, false);
    }

    pub fn demoteRamToDisk(self: *VirtualPagePool, page_id: PageId, disk_offset: ?u64) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const fd = self.cfg.disk_fd orelse return error.Unsupported;
        const e = &self.entries[page_id];
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.ram_slot == NONE) return error.InvalidArgs;

        const off = disk_offset orelse if (e.has_disk) e.disk_offset else @as(u64, page_id) * self.cfg.page_bytes;
        const rslice = self.ramSlotSlice(e.ram_slot) orelse return error.Unsupported;
        try pwriteExactFd(fd, rslice, off);
        self.stats.evictions_disk += 1;
        self.stats.bytes_disk_write += self.cfg.page_bytes;

        self.freeRamSlot(e.ram_slot);
        e.ram_slot = NONE;
        e.has_disk = true;
        e.disk_offset = off;
        e.dirty = false;
        if (e.tier == .ram) e.tier = .disk;
    }

    fn reclaimCleanRamSlot(self: *VirtualPagePool) void {
        self.pollCompletions();
        if (self.ram_free_len > 0) return;
        var picked: ?usize = null;
        for (self.entries, 0..) |cand, pid| {
            if (!cand.dirty and cand.has_disk and cand.ram_slot != NONE and cand.transfer == .idle and cand.pin_count == 0) {
                if (cand.tier == .ram) {
                    picked = pid;
                    break;
                }
                if (picked == null and cand.tier == .vram) picked = pid;
            }
        }
        const pid = picked orelse return;
        const cand = &self.entries[pid];
        self.freeRamSlot(cand.ram_slot);
        cand.ram_slot = NONE;
        if (cand.tier == .ram) cand.tier = .disk;
    }

    fn stageDiskToRam(self: *VirtualPagePool, page_id: PageId) !void {
        const e = &self.entries[page_id];
        if (e.ram_slot != NONE) return;
        const fd = self.cfg.disk_fd orelse return error.Unsupported;
        if (!e.has_disk) return error.InvalidArgs;
        if (self.ram_free_len == 0) self.reclaimCleanRamSlot();
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const dst = self.ramSlotSlice(rslot) orelse return error.Unsupported;
        try util.common.preadExactFd(fd, dst, e.disk_offset);
        self.stats.bytes_disk_read += self.cfg.page_bytes;
        e.ram_slot = rslot;
        if (e.tier == .disk) e.tier = .ram;
    }

    // -----------------------------------------------------------------------
    // H2D Prefetch & Residency Guarantee (Cross-Queue Barrier Overlap)
    // -----------------------------------------------------------------------

    fn submitH2DIntoSlot(self: *VirtualPagePool, page_id: PageId, vslot: u32) !void {
        const e = &self.entries[page_id];
        errdefer {
            e.vram_slot = NONE;
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
        }

        e.vram_slot = vslot;
        self.vram_slots[vslot].page_id = page_id;
        self.stats.misses_h2d += 1;
        self.stats.prefetches_issued += 1;
        self.stats.bytes_h2d += self.cfg.page_bytes;

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try self.acquireSignal(dev);
            errdefer self.releaseSignal(dev, sig);
            try dev.submitCopyAsync(q, self.vramSlotVa(vslot), self.ramSlotVa(e.ram_slot), self.cfg.page_bytes, &sig);
            e.transfer = .h2d;
            e.inflight_sig = sig;
            e.inflight_batch = 0;
            try self.inflight_pages.append(self.allocator, page_id);
        } else {
            @memcpy(self.vramSlotEmuSlice(vslot).?, self.ramSlotSlice(e.ram_slot).?);
            e.tier = .vram;
            e.transfer = .idle;
            self.slruInsertProbHead(vslot);
        }
    }

    /// Issues a non-blocking H2D promotion for a RAM/Disk page. Returns true if an H2D transfer started.
    pub fn prefetchH2D(self: *VirtualPagePool, page_id: PageId) !bool {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        const e = &self.entries[page_id];
        if (e.tier == .vram and e.transfer == .idle) return false;
        if (e.transfer == .h2d) return false;
        if (e.transfer == .d2h) try self.waitPageTransfer(page_id);
        if (e.tier == .vram and e.transfer == .idle) return false;

        if (e.ram_slot == NONE) {
            try self.stageDiskToRam(page_id);
        }

        const vslot = try self.allocOrEvictVramSlot();
        try self.submitH2DIntoSlot(page_id, vslot);
        return true;
    }

    /// Safe advisory H2D prefetch: only uses free slots or clean probationary victims
    /// whose `hot_score` does not exceed `page_id`'s score. Never evicts `.protected` pages
    /// and never blocks on disk I/O or in-flight transfers.
    pub fn prefetchH2DAdvisory(self: *VirtualPagePool, page_id: PageId) !bool {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        const e = &self.entries[page_id];
        if (e.tier == .vram and e.transfer == .idle) return false;
        if (e.transfer != .idle) return false;
        if (e.ram_slot == NONE) return false;

        const vslot: u32 = if (self.vram_free_len > 0) blk: {
            self.vram_free_len -= 1;
            break :blk self.vram_free[self.vram_free_len];
        } else blk: {
            const cand = self.findEvictCandidateInSeg(self.prob_tail) orelse return false;
            const victim_pid = self.vram_slots[cand].page_id;
            const ve = &self.entries[victim_pid];
            if (ve.dirty or ve.ram_slot == NONE or ve.hot_score > e.hot_score) return false;
            try self.evictSpecificPageToLowerTier(victim_pid, false);
            if (self.vram_free_len == 0) return false;
            self.vram_free_len -= 1;
            break :blk self.vram_free[self.vram_free_len];
        };

        try self.submitH2DIntoSlot(page_id, vslot);
        return true;
    }

    pub const EnsurePending = struct {
        va: u64,
        sig: ?hal.Signal = null,
    };

    /// Ensures `page_id` is resident or has an H2D transfer in flight on `q_copy`,
    /// returning its VRAM address and any inflight H2D signal for batched barrier sync.
    pub fn ensureResidentDeferred(self: *VirtualPagePool, page_id: PageId) !EnsurePending {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];

        if (e.transfer == .d2h) {
            try self.waitPageTransfer(page_id);
        }

        if (e.tier == .vram and e.transfer == .idle) {
            self.stats.hits_vram += 1;
            self.touch(page_id);
            return .{ .va = self.vramSlotVa(e.vram_slot), .sig = null };
        }

        if (e.transfer != .h2d) {
            _ = try self.prefetchH2D(page_id);
        } else {
            self.pollCompletions();
        }

        var pending_sig: ?hal.Signal = null;
        if (e.transfer == .h2d) {
            if (self.device != null) {
                pending_sig = e.inflight_sig orelse return error.InvalidGpu;
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            }
        }

        return .{ .va = self.vramSlotVa(e.vram_slot), .sig = pending_sig };
    }

    pub const QueuedPage = struct {
        va: u64,
        needs_fence: bool,
    };

    /// Queues an async H2D copy onto `q_copy` WITHOUT allocating/recording a per-page signal.
    /// Call `commitH2DBatch` after queuing a wave/layer of pages to emit ONE shared fence signal.
    pub fn ensureResidentQueued(self: *VirtualPagePool, page_id: PageId) !QueuedPage {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];

        if (e.transfer == .d2h) {
            try self.waitPageTransfer(page_id);
        }

        if (e.tier == .vram and e.transfer == .idle) {
            self.stats.hits_vram += 1;
            self.touch(page_id);
            return .{ .va = self.vramSlotVa(e.vram_slot), .needs_fence = false };
        }

        if (e.transfer == .h2d) {
            if (self.device != null and e.vram_slot != NONE and self.vram_slots[e.vram_slot].seg == .none) {
                self.slruInsertProbHead(e.vram_slot);
            }
            return .{ .va = self.vramSlotVa(e.vram_slot), .needs_fence = true };
        }

        if (e.ram_slot == NONE) {
            try self.stageDiskToRam(page_id);
        }

        const vslot = try self.allocOrEvictVramSlot();
        errdefer {
            e.vram_slot = NONE;
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
        }

        e.vram_slot = vslot;
        self.vram_slots[vslot].page_id = page_id;
        self.stats.misses_h2d += 1;
        self.stats.prefetches_issued += 1;
        self.stats.bytes_h2d += self.cfg.page_bytes;

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            try dev.submitCopyAsync(q, self.vramSlotVa(vslot), self.ramSlotVa(e.ram_slot), self.cfg.page_bytes, null);
            e.transfer = .h2d;
            e.inflight_sig = null;
            e.inflight_batch = 0;
            self.slruInsertProbHead(vslot);
            try self.inflight_pages.append(self.allocator, page_id);
            return .{ .va = self.vramSlotVa(vslot), .needs_fence = true };
        } else {
            @memcpy(self.vramSlotEmuSlice(vslot).?, self.ramSlotSlice(e.ram_slot).?);
            e.tier = .vram;
            e.transfer = .idle;
            self.slruInsertProbHead(vslot);
            return .{ .va = self.vramSlotVa(vslot), .needs_fence = false };
        }
    }

    /// Emits a SINGLE reusable fence event on `q_copy` covering all un-fenced `.h2d` pages in `page_ids`
    /// (and any preceding async descriptor copies on `q_copy`).
    pub fn commitH2DBatch(self: *VirtualPagePool, page_ids: []const PageId, force_fence: bool) !?hal.Signal {
        const dev = self.device orelse return null;
        var has_h2d = false;
        for (page_ids) |pid| {
            if (self.entries[pid].transfer == .h2d) {
                has_h2d = true;
                break;
            }
        }
        if (!has_h2d and !force_fence) return null;

        self.pollCompletions();
        var picked: ?usize = null;
        for (self.batch_slots, 0..) |bs, bi| {
            if (!bs.active) {
                picked = bi;
                break;
            }
        }
        if (picked == null) {
            if (self.batch_slots[0].sig) |*s0| {
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.waitSignal(q, s0, 30_000_000_000);
            }
            self.completeBatchSlot(0);
            picked = 0;
        }
        const bi = picked.?;
        if (self.batch_slots[bi].sig == null) {
            self.batch_slots[bi].sig = try dev.allocSignal(self.cfg.dev_idx);
        }
        const q = self.q_copy orelse return error.InvalidGpu;
        try dev.submitBarrier(q, &.{}, &self.batch_slots[bi].sig.?);
        self.batch_slots[bi].active = true;

        const tag: u8 = @intCast(bi + 1);
        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.transfer == .h2d and e.inflight_sig == null and e.inflight_batch == 0) {
                e.inflight_batch = tag;
            }
        }
        return self.batch_slots[bi].sig.?;
    }

    /// Guarantees `page_id` is mapped in VRAM and visible to kernels on `q_compute`, inserting
    /// a hardware AQL/HIP barrier on `q_compute` if its async H2D copy is still in flight.
    pub fn ensureResident(self: *VirtualPagePool, page_id: PageId, q_compute: ?hal.QueueHandle) !u64 {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        const res = try self.ensureResidentDeferred(page_id);
        if (res.sig) |sig| {
            if (self.device) |dev| {
                const qc = q_compute orelse return error.InvalidGpu;
                try dev.submitBarrier(qc, &.{sig}, null);
            }
        }
        return res.va;
    }
};

/// Non-uniform knapsack slot partitioner: distributes `total_slots` across layers
/// proportionally to `weights`, clamped to `max_per_layer`.
pub fn allocateLayerSlots(
    total_slots: usize,
    weights: []const f32,
    max_per_layer: []const usize,
    out_slots: []usize,
) void {
    std.debug.assert(weights.len == max_per_layer.len and weights.len == out_slots.len);
    const n = weights.len;
    @memset(out_slots, 0);
    if (n == 0 or total_slots == 0) return;

    var max_sum: usize = 0;
    for (max_per_layer) |m| max_sum +|= m;
    var remaining: usize = @min(total_slots, max_sum);
    if (remaining == 0) return;

    while (remaining > 0) {
        var w_sum: f64 = 0.0;
        var uncapped_count: usize = 0;
        for (0..n) |i| {
            if (out_slots[i] < max_per_layer[i]) {
                uncapped_count += 1;
                w_sum += @max(@as(f64, weights[i]), 0.0);
            }
        }
        if (uncapped_count == 0) break;

        var added_any: usize = 0;
        if (w_sum <= 0.0) {
            const per = @max(@as(usize, 1), remaining / uncapped_count);
            for (0..n) |i| {
                if (remaining == 0) break;
                if (out_slots[i] < max_per_layer[i]) {
                    const give = @min(remaining, @min(per, max_per_layer[i] - out_slots[i]));
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
        } else {
            const budget = remaining;
            for (0..n) |i| {
                if (out_slots[i] >= max_per_layer[i]) continue;
                const w = @max(@as(f64, weights[i]), 0.0);
                const ideal: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(budget)) * (w / w_sum)));
                const give = @min(remaining, @min(ideal, max_per_layer[i] - out_slots[i]));
                if (give > 0) {
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
            if (remaining > 0 and added_any == 0) {
                // Largest-weight uncapped remainder distribution when floor rounded all to 0.
                while (remaining > 0) {
                    var best_i: ?usize = null;
                    var best_w: f64 = -1.0;
                    for (0..n) |i| {
                        if (out_slots[i] < max_per_layer[i]) {
                            const w = @max(@as(f64, weights[i]), 0.0);
                            if (w > best_w) {
                                best_w = w;
                                best_i = i;
                            }
                        }
                    }
                    const bi = best_i orelse break;
                    out_slots[bi] += 1;
                    remaining -= 1;
                }
            }
        }
    }
}

test "VirtualPagePool SLRU protects hot working set under scan churn" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 16,
        .num_vram_slots = 4, // prot_cap = 3, prob = 1
        .num_ram_slots = 16,
        .protected_ratio_pct = 75,
    });
    defer pool.deinit();

    // Populate 16 pages in RAM with distinct byte markers
    for (0..16) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(pid + 1)));
    }

    // Touch hot pages {0, 1} twice so they promote to SLRU protected segment
    for (0..2) |_| {
        const va0 = try pool.ensureResident(0, null);
        const va1 = try pool.ensureResident(1, null);
        try std.testing.expect(va0 != 0 and va1 != 0);
    }

    // Stream 14 cold scan pages {2..15} once each -> should cycle in probationary without evicting hot {0, 1}
    for (2..16) |pid| {
        const va = try pool.ensureResident(@intCast(pid), null);
        try std.testing.expectEqual(@as(u8, @intCast(pid + 1)), @as([*]const u8, @ptrFromInt(va))[0]);
    }

    // Both hot pages {0, 1} must still hit in VRAM
    const hits_before = pool.stats.hits_vram;
    _ = try pool.ensureResident(0, null);
    _ = try pool.ensureResident(1, null);
    try std.testing.expectEqual(hits_before + 2, pool.stats.hits_vram);
}

test "VirtualPagePool pin guard prevents eviction and tracks clean vs dirty evictions" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 4,
        .num_vram_slots = 2,
        .num_ram_slots = 4,
    });
    defer pool.deinit();

    for (0..4) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(0x40 + pid)));
    }

    // Load page 0 (dirty) and page 1 (clean), pin both -> page 2 must fail AllSlotsPinned
    _ = try pool.ensureResident(0, null);
    pool.markDirty(0);
    pool.pin(0);
    _ = try pool.ensureResident(1, null);
    pool.pin(1);
    try std.testing.expectError(error.AllSlotsPinned, pool.ensureResident(2, null));

    // Unpin page 1 (clean) -> evicting it must increment evictions_clean, keeping page 0 pinned
    pool.unpin(1);
    _ = try pool.ensureResident(2, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_clean);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);

    // Unpin page 0 (dirty), ensure page 3 -> must spill dirty D2H to RAM and increment evictions_dirty_d2h
    pool.unpin(0);
    pool.markDirty(2);
    const slot0 = pool.entries[0].vram_slot;
    @memset(pool.vramSlotEmuSlice(slot0).?, 0xAB);
    _ = try pool.ensureResident(3, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_dirty_d2h);
    try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
    try std.testing.expectEqual(@as(u8, 0xAB), pool.ramSlotSlice(pool.entries[0].ram_slot).?[17]);
}

test "allocateLayerSlots handles skewed weights, clamping, and exact totals" {
    const weights = [_]f32{ 10.0, 4.0, 2.0, 0.0 };
    const caps = [_]usize{ 6, 20, 20, 4 };
    var out: [4]usize = undefined;

    allocateLayerSlots(20, &weights, &caps, &out);
    try std.testing.expectEqual(@as(usize, 6), out[0]); // clamped
    try std.testing.expect(out[1] > out[2]);
    try std.testing.expectEqual(@as(usize, 20), out[0] + out[1] + out[2] + out[3]);

    // Total exceeding capacity sum clamps cleanly
    allocateLayerSlots(100, &weights, &caps, &out);
    try std.testing.expectEqualSlices(usize, &caps, &out);
}

test "VirtualPagePool 3-tier read-only oversubscribed RAM reclaims clean disk-backed RAM slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_ro3_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            util.os.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/ro_spill.bin", .{tmp_dir}, 0);
    defer {
        util.os.unlink(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd = try util.os.openReadWriteCreateTrunc(disk_path.ptr, 0o600);
    defer util.os.close(fd);

    const page_bytes: usize = 256;
    const num_pages: usize = 16;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 4,
        .num_ram_slots = 6,
        .disk_fd = fd,
    });
    defer pool.deinit();

    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&page_buf, @as(u8, @intCast(0x20 + pid)));
        const off = @as(u64, pid) * page_bytes;
        try pwriteExactFd(fd, &page_buf, off);
        pool.bindDiskPage(@intCast(pid), off);
        if (pid < 6) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, &page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }

    for (0..2) |_| {
        for (0..num_pages) |pid| {
            const va = try pool.ensureResident(@intCast(pid), null);
            try std.testing.expectEqual(@as(u8, @intCast(0x20 + pid)), @as([*]const u8, @ptrFromInt(va))[0]);
        }
    }
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);
    try std.testing.expect(pool.stats.bytes_disk_read > 0);
}

test "VirtualPagePool hot_score protects hot pages and prefetchH2DAdvisory preserves Protected" {
    const allocator = std.testing.allocator;
    const page_bytes: usize = 256;
    const num_pages: usize = 8;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 4,
        .num_ram_slots = num_pages,
        .protected_ratio_pct = 50,
    });
    defer pool.deinit();

    var buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&buf, @as(u8, @intCast(0x40 + pid)));
        const rs = try pool.allocRamSlot();
        @memcpy(pool.ramSlotSlice(rs).?, &buf);
        pool.bindRamPage(@intCast(pid), rs, false);
    }

    // Load page 0 & 1 and pre-promote both to Protected (prot_cap = 2).
    pool.setPageScore(0, 100.0);
    pool.setPageScore(1, 50.0);
    _ = try pool.ensureResident(0, null);
    _ = try pool.ensureResident(1, null);
    pool.promoteToProtected(0);
    pool.promoteToProtected(1);

    // Fill remaining 2 probationary slots with cold pages 2 and 3.
    pool.setPageScore(2, 5.0);
    pool.setPageScore(3, 1.0);
    _ = try pool.ensureResident(2, null);
    _ = try pool.ensureResident(3, null);

    // Advisory prefetch for colder page 4 (hot_score=0.5 < prob min 1.0): must NOT evict.
    pool.setPageScore(4, 0.5);
    try std.testing.expect(!(try pool.prefetchH2DAdvisory(4)));
    try std.testing.expectEqual(Tier.ram, pool.entries[4].tier);

    // Advisory prefetch for hotter page 5 (hot_score=20.0 > prob min 1.0): evicts prob min (page 3), preserves 0 & 1!
    pool.setPageScore(5, 20.0);
    try std.testing.expect(try pool.prefetchH2DAdvisory(5));
    try std.testing.expectEqual(Tier.vram, pool.entries[5].tier);
    try std.testing.expectEqual(Tier.ram, pool.entries[3].tier);
    try std.testing.expectEqual(Tier.vram, pool.entries[0].tier);
    try std.testing.expectEqual(Tier.vram, pool.entries[1].tier);
}

test "VirtualPagePool ensureResidentQueued + commitH2DBatch + drainAll" {
    const allocator = std.testing.allocator;
    const page_bytes: usize = 256;
    const num_pages: usize = 8;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 4,
        .num_ram_slots = num_pages,
    });
    defer pool.deinit();

    var buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&buf, @as(u8, @intCast(0x80 + pid)));
        const rs = try pool.allocRamSlot();
        @memcpy(pool.ramSlotSlice(rs).?, &buf);
        pool.bindRamPage(@intCast(pid), rs, false);
    }

    const req = [_]PageId{ 0, 2, 5, 7 };
    for (req) |pid| {
        const qp = try pool.ensureResidentQueued(pid);
        try std.testing.expect(qp.va != 0);
        try std.testing.expectEqual(@as(u8, @intCast(0x80 + pid)), @as([*]const u8, @ptrFromInt(qp.va))[0]);
    }
    const sig = try pool.commitH2DBatch(&req, true);
    try std.testing.expectEqual(@as(?hal.Signal, null), sig);
    pool.pollCompletions();
    try pool.drainAll();

    // Repeat hit on queued pages must count VRAM hits cleanly
    const hits0 = pool.stats.hits_vram;
    for (req) |pid| {
        const qp = try pool.ensureResidentQueued(pid);
        try std.testing.expect(!qp.needs_fence);
    }
    try std.testing.expectEqual(hits0 + req.len, pool.stats.hits_vram);
}
