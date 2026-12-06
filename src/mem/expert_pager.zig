const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/device.zig");
const hi2_v5 = @import("../loader/hi2_v5.zig");
const vpage = @import("vpage.zig");
const expert_profile = @import("expert_profile.zig");

pub const MoeOffloadConfig = struct {
    dev_idx: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    vram_budget_mb: usize = 0,
    ram_budget_mb: usize = 0,
    vram_slots_per_layer: usize = 0,
    ram_slots_per_layer: usize = 0,
    disk_path: ?[]const u8 = null,
    layer_weights: ?[]const f32 = null,
    min_slots_per_layer: usize = 8,
    profile: ?*expert_profile.ExpertProfile = null,
    enable_transition_prefetch: bool = false,
    max_prefetch_per_layer: usize = 4,
};

pub const MoeOffloadStats = struct {
    hits_vram: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    lookahead_hits: u64 = 0,
    prewarmed_experts: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_read: u64 = 0,
};

const SliceRelMeta = struct {
    codes_copy_len: usize,
    block_off_copy_len: usize,
    block_nbits_copy_len: usize,
    row_scale_copy_len: usize,
    inv_col_scale_copy_len: usize,

    codes_rel: u64,
    block_off_rel: u64,
    block_nbits_rel: u64,
    row_scale_rel: u64,
    inv_col_scale_rel: u64,
    has_inv_col_scale: bool,
    total_bytes: usize,

    codes_src_off: usize,
    block_off_src_off: usize,
    block_nbits_src_off: usize,
    row_scale_src_off: usize,
    inv_col_scale_src_off: usize,

    cb2_i8: u32,
    cb3_i8_pos: u32,
    cb3_i8_neg: u32,
    cb4_i8: [4]u32,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    flags: u32,
    col_off: u32,
    row_off: u32,

    fn parse(blob_bytes: []const u8, rec: hi2_v5.Hi2V5BlobRecord, base_rel: u64) !SliceRelMeta {
        const g_r: usize = (rec.r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
        const bo_off: usize = @intCast(rec.block_off_off);
        const bo_len: usize = (g_r + 1) * 4;
        if (bo_off + bo_len > blob_bytes.len) return error.InvalidBlob;
        const bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + bo_off));

        const codes_len: usize = @as(usize, bo[g_r]) * 4;
        const bnb_len: usize = g_r;
        const rs_len: usize = @as(usize, rec.r_total) * 4;
        const has_ics = (rec.inv_col_scale_off != 0);
        const ics_len: usize = if (has_ics) @as(usize, rec.k_cols) * 2 else 0;

        if (@as(usize, @intCast(rec.codes_off)) + codes_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.block_nbits_off)) + bnb_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.row_scale_off)) + rs_len > blob_bytes.len) return error.InvalidBlob;
        if (has_ics and @as(usize, @intCast(rec.inv_col_scale_off)) + ics_len > blob_bytes.len) return error.InvalidBlob;

        var cur: u64 = 0;
        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, codes_len, 64);
        const bo_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bo_len, 64);
        const bnb_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bnb_len, 64);
        const rs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, rs_len, 64);
        var ics_rel: u64 = 0;
        if (has_ics) {
            ics_rel = base_rel + cur;
            cur += std.mem.alignForward(u64, ics_len, 64);
        }

        return .{
            .codes_copy_len = codes_len,
            .block_off_copy_len = bo_len,
            .block_nbits_copy_len = bnb_len,
            .row_scale_copy_len = rs_len,
            .inv_col_scale_copy_len = ics_len,
            .codes_rel = codes_rel,
            .block_off_rel = bo_rel,
            .block_nbits_rel = bnb_rel,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = ics_rel,
            .has_inv_col_scale = has_ics,
            .total_bytes = @intCast(cur),
            .codes_src_off = @intCast(rec.codes_off),
            .block_off_src_off = bo_off,
            .block_nbits_src_off = @intCast(rec.block_nbits_off),
            .row_scale_src_off = @intCast(rec.row_scale_off),
            .inv_col_scale_src_off = if (has_ics) @intCast(rec.inv_col_scale_off) else 0,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .r_total = rec.r_total,
            .k_cols = rec.k_cols,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = rec.flags,
            .col_off = rec.col_off,
            .row_off = rec.row_off,
        };
    }

    fn copyIntoSlab(self: *const SliceRelMeta, dst_slab: []u8, blob_bytes: []const u8) void {
        @memcpy(dst_slab[@intCast(self.codes_rel)..][0..self.codes_copy_len], blob_bytes[self.codes_src_off..][0..self.codes_copy_len]);
        @memcpy(dst_slab[@intCast(self.block_off_rel)..][0..self.block_off_copy_len], blob_bytes[self.block_off_src_off..][0..self.block_off_copy_len]);
        @memcpy(dst_slab[@intCast(self.block_nbits_rel)..][0..self.block_nbits_copy_len], blob_bytes[self.block_nbits_src_off..][0..self.block_nbits_copy_len]);
        @memcpy(dst_slab[@intCast(self.row_scale_rel)..][0..self.row_scale_copy_len], blob_bytes[self.row_scale_src_off..][0..self.row_scale_copy_len]);
        if (self.has_inv_col_scale) {
            @memcpy(dst_slab[@intCast(self.inv_col_scale_rel)..][0..self.inv_col_scale_copy_len], blob_bytes[self.inv_col_scale_src_off..][0..self.inv_col_scale_copy_len]);
        }
    }

    fn toDesc(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return .{
            .codes_va = slot_va + self.codes_rel,
            .block_off_va = slot_va + self.block_off_rel,
            .block_nbits_va = slot_va + self.block_nbits_rel,
            .row_scale_va = slot_va + self.row_scale_rel,
            .inv_col_scale_va = if (self.has_inv_col_scale) slot_va + self.inv_col_scale_rel else 0,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8_pos = self.cb3_i8_pos,
            .cb3_i8_neg = self.cb3_i8_neg,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .pad = 0,
        };
    }
};

pub const ExpertRelMeta = struct {
    w13: SliceRelMeta,
    w2: SliceRelMeta,

    pub fn makeDescW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w13.toDesc(slot_va);
    }

    pub fn makeDescW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w2.toDesc(slot_va);
    }
};

pub const WaveDescVas = struct {
    w13_va: u64,
    w2_va: u64,
};

pub const LayerExpertPool = struct {
    pool: vpage.VirtualPagePool,
    metas: []ExpertRelMeta,
    cached_slot_va: []u64,
    host_descs_w13: []abi.Hix2Hi2V5Desc,
    host_descs_w2: []abi.Hix2Hi2V5Desc,
    descs_w13_buf: ?hal.GpuBuf = null,
    descs_w13_offset: usize = 0,
    descs_w2_buf: ?hal.GpuBuf = null,
    descs_w2_offset: usize = 0,
    descs_vram_stale: bool = false,
    emu_descs_w13: ?[]abi.Hix2Hi2V5Desc = null,
    emu_descs_w2: ?[]abi.Hix2Hi2V5Desc = null,
    pinned_eids: std.ArrayList(u32) = .empty,
    prefetched_eids: std.ArrayList(u32) = .empty,
    trans_eids: [][2]u32,
    trans_cnts: [][2]u16,
    last_primary_eid: u32 = vpage.NONE,
};

var moe_tmp_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// 3-tier MoE Expert Weight Pager (VRAM slot pool <-> Pinned Host RAM <-> Disk)
/// built on `VirtualPagePool` + `allocateLayerSlots` knapsack allocation.
/// Patches device `Hix2Hi2V5Desc` descriptor pointers on slot moves so compute kernels
/// require zero changes and stay bit-exact with pure-VRAM execution.
pub const MoeExpertPager = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    dev_idx: u32,
    num_layers: usize,
    num_experts: usize,
    layers: []LayerExpertPool,
    desc_stage_buf: ?hal.GpuBuf = null,
    desc_table_bytes: usize = 0,
    desc_stage_stride: usize = 0,
    disk_fd: ?util.os.fd_t = null,
    owns_disk_fd: bool = false,
    owned_disk_path_z: ?[:0]u8 = null,
    disk_next_off: u64 = 0,
    lookahead_hits: u64 = 0,
    lookahead_prefetches: u64 = 0,
    prewarmed_experts: u64 = 0,
    profile: ?*expert_profile.ExpertProfile = null,
    enable_transition_prefetch: bool = false,
    max_prefetch_per_layer: usize = 2,

    pub fn initFromBlobs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        w13_blobs: []const []const u8,
        w2_blobs: []const []const u8,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        if (w13_blobs.len == 0 or w13_blobs.len != w2_blobs.len) return error.InvalidArgs;
        if (device != null and q_copy == null) return error.InvalidGpu;

        const n_layers = w13_blobs.len;
        var n_exp: usize = 0;

        const all_metas = try allocator.alloc([]ExpertRelMeta, n_layers);
        defer {
            for (all_metas) |m| allocator.free(m);
            allocator.free(all_metas);
        }
        @memset(all_metas, &.{});

        const page_bytes_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(page_bytes_per_layer);

        for (0..n_layers) |l| {
            const b13 = w13_blobs[l];
            const b2 = w2_blobs[l];
            if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) or b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) {
                return error.InvalidBlob;
            }
            const h13: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b13.ptr));
            const h2: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b2.ptr));
            if (!std.mem.eql(u8, &h13.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
                !std.mem.eql(u8, &h2.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
                h13.num_experts == 0 or h13.num_experts != h2.num_experts)
            {
                return error.InvalidBlobMagic;
            }
            if (l == 0) {
                n_exp = h13.num_experts;
            } else if (h13.num_experts != n_exp) {
                return error.LengthMismatch;
            }

            if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord) or
                b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord))
            {
                return error.InvalidBlob;
            }

            const recs13: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b13.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
            const recs2: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b2.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
            const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
            all_metas[l] = metas_l;

            var max_slab_l: usize = 256;
            for (0..n_exp) |e| {
                const m13 = try SliceRelMeta.parse(b13, recs13[e], 0);
                const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
                const m2 = try SliceRelMeta.parse(b2, recs2[e], w2_base);
                metas_l[e] = .{ .w13 = m13, .w2 = m2 };
                max_slab_l = @max(max_slab_l, @as(usize, @intCast(w2_base)) + m2.total_bytes);
            }
            page_bytes_per_layer[l] = std.mem.alignForward(usize, max_slab_l, 256);
        }

        // Compute non-uniform VRAM slot allocation via `vpage.allocateLayerSlots`.
        const min_floor = @min(n_exp, @max(@as(usize, 1), cfg.min_slots_per_layer));
        const vram_slots_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(vram_slots_per_layer);
        if (cfg.vram_slots_per_layer > 0) {
            @memset(vram_slots_per_layer, @min(n_exp, @max(min_floor, cfg.vram_slots_per_layer)));
        } else {
            var pb_sum: usize = 0;
            for (page_bytes_per_layer) |pb| pb_sum += pb;
            const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
            const budget_bytes = cfg.vram_budget_mb * 1024 * 1024;
            const raw_total_slots = @max(n_layers * min_floor, budget_bytes / avg_pb);
            const bonus_budget = raw_total_slots -| (n_layers * min_floor);

            const bonus_caps = try allocator.alloc(usize, n_layers);
            defer allocator.free(bonus_caps);
            const bonus_out = try allocator.alloc(usize, n_layers);
            defer allocator.free(bonus_out);
            const default_weights = try allocator.alloc(f32, n_layers);
            defer allocator.free(default_weights);
            for (0..n_layers) |l| {
                bonus_caps[l] = n_exp - min_floor;
                default_weights[l] = 1.0;
            }
            if (cfg.layer_weights == null) {
                if (cfg.profile) |prof| {
                    if (prof.total_tokens > 0 and prof.num_layers == n_layers) {
                        prof.computeLayerWeights(default_weights);
                    }
                }
            }
            const weights = if (cfg.layer_weights) |lw| blk: {
                if (lw.len != n_layers) return error.LengthMismatch;
                break :blk lw;
            } else default_weights;

            vpage.allocateLayerSlots(bonus_budget, weights, bonus_caps, bonus_out);
            for (0..n_layers) |l| {
                vram_slots_per_layer[l] = min_floor + bonus_out[l];
            }
        }

        // Determine per-layer RAM slots & whether 3-tier Disk backing is needed.
        const ram_slots_per_layer = try allocator.alloc(usize, n_layers);
        defer allocator.free(ram_slots_per_layer);
        var need_disk = false;
        if (cfg.ram_slots_per_layer > 0) {
            for (0..n_layers) |l| {
                ram_slots_per_layer[l] = @min(n_exp, cfg.ram_slots_per_layer);
                if (ram_slots_per_layer[l] < n_exp) need_disk = true;
            }
        } else if (cfg.ram_budget_mb > 0) {
            var total_exp_bytes: usize = 0;
            for (page_bytes_per_layer) |pb| total_exp_bytes += pb * n_exp;
            const ram_budget_bytes = cfg.ram_budget_mb * 1024 * 1024;
            if (ram_budget_bytes < total_exp_bytes) {
                need_disk = true;
                var pb_sum: usize = 0;
                for (page_bytes_per_layer) |pb| pb_sum += pb;
                const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                const per_l = @max(@as(usize, 1), (ram_budget_bytes / avg_pb) / n_layers);
                for (0..n_layers) |l| {
                    ram_slots_per_layer[l] = @min(n_exp, @max(per_l, @min(n_exp, vram_slots_per_layer[l])));
                }
            } else {
                @memset(ram_slots_per_layer, n_exp);
            }
        } else {
            @memset(ram_slots_per_layer, n_exp);
        }

        var disk_fd_opt: ?util.os.fd_t = null;
        var owns_disk_fd = false;
        var path_z_opt: ?[:0]u8 = null;
        errdefer {
            if (owns_disk_fd) {
                if (disk_fd_opt) |fd| util.os.close(fd);
            }
            if (path_z_opt) |pz| {
                util.os.unlink(pz.ptr);
                allocator.free(pz);
            }
        }
        if (need_disk or cfg.disk_path != null) {
            const pz = if (cfg.disk_path) |dp|
                try allocator.allocSentinel(u8, dp.len, 0)
            else blk: {
                const pid: u32 = util.os.getpid();
                const seq = moe_tmp_seq.fetchAdd(1, .monotonic);
                break :blk try std.fmt.allocPrintSentinel(allocator, "/tmp/hix2_moe_spill_{d}_{d}.bin", .{ pid, seq }, 0);
            };
            path_z_opt = pz;
            if (cfg.disk_path) |dp| @memcpy(pz, dp);
            disk_fd_opt = try util.os.openReadWriteCreateTrunc(pz.ptr, 0o600);
            owns_disk_fd = true;
        }

        const layers = try allocator.alloc(LayerExpertPool, n_layers);
        errdefer allocator.free(layers);

        var inited_layers: usize = 0;
        errdefer {
            for (0..inited_layers) |li| {
                layers[li].pinned_eids.deinit(allocator);
                layers[li].prefetched_eids.deinit(allocator);
                allocator.free(layers[li].trans_eids);
                allocator.free(layers[li].trans_cnts);
                allocator.free(layers[li].host_descs_w13);
                allocator.free(layers[li].host_descs_w2);
                allocator.free(layers[li].cached_slot_va);
                allocator.free(layers[li].metas);
                layers[li].pool.deinit();
            }
        }

        var disk_next_off: u64 = 0;
        for (0..n_layers) |l| {
            var pool = try vpage.VirtualPagePool.init(allocator, device, q_copy, .{
                .dev_idx = cfg.dev_idx,
                .page_bytes = page_bytes_per_layer[l],
                .num_pages = n_exp,
                .num_vram_slots = vram_slots_per_layer[l],
                .num_ram_slots = ram_slots_per_layer[l],
                .disk_fd = disk_fd_opt,
                .vram_kind = cfg.vram_kind,
            });
            errdefer pool.deinit();

            const owned_metas = try allocator.dupe(ExpertRelMeta, all_metas[l]);
            errdefer allocator.free(owned_metas);
            const cached_va = try allocator.alloc(u64, n_exp);
            errdefer allocator.free(cached_va);
            @memset(cached_va, 0);
            const host_d13 = try allocator.alloc(abi.Hix2Hi2V5Desc, n_exp);
            errdefer allocator.free(host_d13);
            const host_d2 = try allocator.alloc(abi.Hix2Hi2V5Desc, n_exp);
            errdefer allocator.free(host_d2);
            for (0..n_exp) |e| {
                host_d13[e] = owned_metas[e].makeDescW13(0);
                host_d2[e] = owned_metas[e].makeDescW2(0);
            }
            const trans_eids = try allocator.alloc([2]u32, n_exp);
            errdefer allocator.free(trans_eids);
            @memset(trans_eids, .{ vpage.NONE, vpage.NONE });
            const trans_cnts = try allocator.alloc([2]u16, n_exp);
            errdefer allocator.free(trans_cnts);
            @memset(trans_cnts, .{ 0, 0 });

            const stage_slab = if (disk_fd_opt != null) blk: {
                const sb = try allocator.alloc(u8, page_bytes_per_layer[l]);
                break :blk sb;
            } else null;
            defer if (stage_slab) |sb| allocator.free(sb);

            for (0..n_exp) |e| {
                const em = &owned_metas[e];
                if (disk_fd_opt) |dfd| {
                    const sb = stage_slab.?;
                    @memset(sb, 0);
                    em.w13.copyIntoSlab(sb, w13_blobs[l]);
                    em.w2.copyIntoSlab(sb, w2_blobs[l]);
                    try vpage.pwriteExactFd(dfd, sb, disk_next_off);
                    pool.bindDiskPage(@intCast(e), disk_next_off);
                    disk_next_off += page_bytes_per_layer[l];
                    if (pool.ram_free_len > 0) {
                        const rs = try pool.allocRamSlot();
                        @memcpy(pool.ramSlotSlice(rs).?, sb);
                        pool.bindRamPage(@intCast(e), rs, false);
                    }
                } else {
                    const rs = try pool.allocRamSlot();
                    const dst = pool.ramSlotSlice(rs).?;
                    @memset(dst, 0);
                    em.w13.copyIntoSlab(dst, w13_blobs[l]);
                    em.w2.copyIntoSlab(dst, w2_blobs[l]);
                    pool.bindRamPage(@intCast(e), rs, false);
                }
            }

            layers[l] = .{
                .pool = pool,
                .metas = owned_metas,
                .cached_slot_va = cached_va,
                .host_descs_w13 = host_d13,
                .host_descs_w2 = host_d2,
                .trans_eids = trans_eids,
                .trans_cnts = trans_cnts,
            };
            inited_layers = l + 1;
        }

        const desc_table_bytes = n_exp * @sizeOf(abi.Hix2Hi2V5Desc);
        const desc_stage_stride = std.mem.alignForward(usize, desc_table_bytes, 256);
        const desc_stage_buf: ?hal.GpuBuf = if (device) |dev|
            dev.allocMem(cfg.dev_idx, 2 * 2 * desc_stage_stride, .host_pinned) catch null
        else
            null;

        return .{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .dev_idx = cfg.dev_idx,
            .num_layers = n_layers,
            .num_experts = n_exp,
            .layers = layers,
            .desc_stage_buf = desc_stage_buf,
            .desc_table_bytes = desc_table_bytes,
            .desc_stage_stride = desc_stage_stride,
            .disk_fd = disk_fd_opt,
            .owns_disk_fd = owns_disk_fd,
            .owned_disk_path_z = path_z_opt,
            .disk_next_off = disk_next_off,
            .profile = cfg.profile,
            .enable_transition_prefetch = cfg.enable_transition_prefetch,
            .max_prefetch_per_layer = cfg.max_prefetch_per_layer,
        };
    }

    pub fn deinit(self: *MoeExpertPager) void {
        if (self.device) |dev| {
            if (self.desc_stage_buf) |dsb| dev.freeMem(dsb);
        }
        for (self.layers) |*lp| {
            lp.pinned_eids.deinit(self.allocator);
            lp.prefetched_eids.deinit(self.allocator);
            self.allocator.free(lp.trans_eids);
            self.allocator.free(lp.trans_cnts);
            self.allocator.free(lp.host_descs_w13);
            self.allocator.free(lp.host_descs_w2);
            self.allocator.free(lp.cached_slot_va);
            self.allocator.free(lp.metas);
            lp.pool.deinit();
        }
        self.allocator.free(self.layers);
        if (self.owns_disk_fd) {
            if (self.disk_fd) |fd| util.os.close(fd);
        }
        if (self.owned_disk_path_z) |pz| {
            util.os.unlink(pz.ptr);
            self.allocator.free(pz);
        }
    }

    pub fn attachLayerDescTables(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        const lp = &self.layers[layer_idx];
        lp.descs_w13_buf = w13_buf;
        lp.descs_w13_offset = w13_off;
        lp.descs_w2_buf = w2_buf;
        lp.descs_w2_offset = w2_off;
    }

    pub fn attachHostEmuDescs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2V5Desc,
        w2_descs: []abi.Hix2Hi2V5Desc,
    ) void {
        const lp = &self.layers[layer_idx];
        lp.emu_descs_w13 = w13_descs;
        lp.emu_descs_w2 = w2_descs;
    }

    pub fn layerVramSlots(self: *const MoeExpertPager, layer_idx: usize) usize {
        return self.layers[layer_idx].pool.cfg.num_vram_slots;
    }

    pub fn isExpertResident(self: *const MoeExpertPager, layer_idx: usize, eid: u32) bool {
        if (eid >= self.num_experts) return false;
        const e = self.layers[layer_idx].pool.entries[eid];
        return e.tier == .vram and e.transfer == .idle;
    }

    pub fn unpinLayer(self: *MoeExpertPager, layer_idx: usize) void {
        const lp = &self.layers[layer_idx];
        for (lp.pinned_eids.items) |eid| {
            lp.pool.unpin(eid);
        }
        lp.pinned_eids.clearRetainingCapacity();
    }

    pub fn unpinAllLayers(self: *MoeExpertPager) void {
        for (0..self.num_layers) |l| self.unpinLayer(l);
    }

    fn containsU32(haystack: []const u32, needle: u32) bool {
        for (haystack) |v| {
            if (v == needle) return true;
        }
        return false;
    }

    fn updateHostDescCache(self: *MoeExpertPager, lp: *LayerExpertPool, eid: u32, slot_va: u64) void {
        const d13 = lp.metas[eid].makeDescW13(slot_va);
        const d2 = lp.metas[eid].makeDescW2(slot_va);
        lp.host_descs_w13[eid] = d13;
        lp.host_descs_w2[eid] = d2;
        lp.cached_slot_va[eid] = slot_va;
        if (self.device == null) {
            if (lp.emu_descs_w13) |e13| e13[eid] = d13;
            if (lp.emu_descs_w2) |e2| e2[eid] = d2;
        }
    }

    fn patchExpertDesc(self: *MoeExpertPager, lp: *LayerExpertPool, eid: u32, slot_va: u64) !void {
        self.updateHostDescCache(lp, eid, slot_va);
        if (self.device) |dev| {
            if (lp.descs_w13_buf) |b13| {
                const off = lp.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try dev.copyH2D(b13, off, std.mem.asBytes(&lp.host_descs_w13[eid]));
            }
            if (lp.descs_w2_buf) |b2| {
                const off = lp.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try dev.copyH2D(b2, off, std.mem.asBytes(&lp.host_descs_w2[eid]));
            }
        }
    }

    fn stageAndCopyTablesAsync(
        self: *MoeExpertPager,
        lp: *LayerExpertPool,
        q: hal.QueueHandle,
        stage_slot: usize,
    ) !void {
        const dev = self.device orelse return;
        const dsb = self.desc_stage_buf orelse {
            if (lp.descs_w13_buf) |b13| {
                try dev.copyH2D(b13, lp.descs_w13_offset, std.mem.sliceAsBytes(lp.host_descs_w13));
            }
            if (lp.descs_w2_buf) |b2| {
                try dev.copyH2D(b2, lp.descs_w2_offset, std.mem.sliceAsBytes(lp.host_descs_w2));
            }
            return;
        };
        const hp = dsb.host_ptr orelse return error.InvalidGpu;
        const slot_base_off = (stage_slot & 1) * 2 * self.desc_stage_stride;
        const w13_off = slot_base_off;
        const w2_off = slot_base_off + self.desc_stage_stride;
        @memcpy(hp[w13_off..][0..self.desc_table_bytes], std.mem.sliceAsBytes(lp.host_descs_w13));
        @memcpy(hp[w2_off..][0..self.desc_table_bytes], std.mem.sliceAsBytes(lp.host_descs_w2));
        if (lp.descs_w13_buf) |b13| {
            try dev.submitCopyAsync(q, b13.va + lp.descs_w13_offset, dsb.va + w13_off, self.desc_table_bytes, null);
        }
        if (lp.descs_w2_buf) |b2| {
            try dev.submitCopyAsync(q, b2.va + lp.descs_w2_offset, dsb.va + w2_off, self.desc_table_bytes, null);
        }
    }

    fn recordTransition(lp: *LayerExpertPool, prev_eid: u32, next_eid: u32) void {
        if (prev_eid >= lp.trans_eids.len or next_eid == vpage.NONE) return;
        const slots = &lp.trans_eids[prev_eid];
        const cnts = &lp.trans_cnts[prev_eid];
        if (slots[0] == next_eid) {
            cnts[0] +|= 1;
            return;
        }
        if (slots[1] == next_eid) {
            cnts[1] +|= 1;
            if (cnts[1] > cnts[0]) {
                std.mem.swap(u32, &slots[0], &slots[1]);
                std.mem.swap(u16, &cnts[0], &cnts[1]);
            }
            return;
        }
        if (cnts[0] == 0) {
            slots[0] = next_eid;
            cnts[0] = 1;
        } else if (cnts[1] == 0) {
            slots[1] = next_eid;
            cnts[1] = 1;
        } else {
            cnts[1] -|= 1;
            if (cnts[1] == 0) {
                slots[1] = next_eid;
                cnts[1] = 1;
            }
        }
    }

    /// Pre-loads the hottest experts from `prof` into VRAM at model load time and
    /// promotes them directly into SLRU Protected, keeping a small headroom for dynamic misses.
    pub fn prewarmFromProfile(self: *MoeExpertPager, prof: *const expert_profile.ExpertProfile) !usize {
        if (prof.num_layers != self.num_layers or prof.num_experts != self.num_experts) {
            return error.LengthMismatch;
        }

        const top_buf = try self.allocator.alloc(u32, self.num_experts);
        defer self.allocator.free(top_buf);

        var total_warmed: usize = 0;
        for (0..self.num_layers) |l| {
            const lp = &self.layers[l];
            for (0..self.num_experts) |e| {
                lp.pool.setPageScore(@intCast(e), prof.layerScores(l)[e]);
            }
            if (prof.total_tokens == 0) continue;

            const slots = lp.pool.cfg.num_vram_slots;
            const headroom: usize = if (slots > 8) @min(@as(usize, 8), slots / 6) else 0;
            const warm_k = slots -| headroom;
            if (warm_k == 0) continue;

            const got = prof.topExpertsForLayer(l, top_buf[0..warm_k]);
            if (got == 0) continue;

            for (top_buf[0..got]) |eid| {
                _ = try lp.pool.prefetchH2D(eid);
                const va = lp.pool.vramSlotVa(lp.pool.entries[eid].vram_slot);
                try self.patchExpertDesc(lp, eid, va);
            }
            try lp.pool.drainAll();

            const prot_target = @min(got, lp.pool.prot_cap);
            var ri = prot_target;
            while (ri > 0) {
                ri -= 1;
                lp.pool.promoteToProtected(top_buf[ri]);
            }
            lp.pool.stats = .{};
            total_warmed += got;
        }

        self.prewarmed_experts = total_warmed;
        return total_warmed;
    }

    pub fn onTokenStep(self: *MoeExpertPager, n_tokens: u64) void {
        const prof = self.profile orelse return;
        const decayed = prof.onTokenStep(n_tokens);
        if (!decayed) return;
        for (0..self.num_layers) |l| {
            const lp = &self.layers[l];
            const row = prof.layerScores(l);
            for (0..self.num_experts) |e| {
                lp.pool.setPageScore(@intCast(e), row[e]);
            }
        }
    }

    /// Pins and queues H2D paging for `expert_ids` on `q_copy`, updates descriptors,
    /// triggers advisory lookahead for `layer_idx + 1`, and returns the batch completion signal
    /// so caller can overlap shared-expert work before submitting the `q_compute` barrier.
    pub fn prepareLayerExpertsBegin(
        self: *MoeExpertPager,
        layer_idx: usize,
        expert_ids: []const u32,
    ) !?hal.Signal {
        const lp = &self.layers[layer_idx];
        self.unpinLayer(layer_idx);

        for (expert_ids) |eid| {
            if (eid >= self.num_experts) return error.InvalidExpertId;
            if (containsU32(lp.pinned_eids.items, eid)) continue;
            if (lp.pinned_eids.items.len >= lp.pool.cfg.num_vram_slots) return error.TooManyActiveExperts;
            lp.pool.pin(eid);
            try lp.pinned_eids.append(self.allocator, eid);
            lp.pool.bumpPageScore(eid, 1.0);
            if (containsU32(lp.prefetched_eids.items, eid)) {
                self.lookahead_hits += 1;
            }
        }
        lp.prefetched_eids.clearRetainingCapacity();

        if (self.profile) |prof| {
            prof.recordLayerHits(layer_idx, lp.pinned_eids.items, 1.0);
        }
        if (layer_idx > 0 and expert_ids.len > 0) {
            const prev_lp = &self.layers[layer_idx - 1];
            if (prev_lp.last_primary_eid != vpage.NONE) {
                const n_rec = @min(@as(usize, 2), expert_ids.len);
                for (expert_ids[0..n_rec]) |eid| {
                    if (eid < self.num_experts) {
                        recordTransition(prev_lp, prev_lp.last_primary_eid, eid);
                    }
                }
            }
        }
        lp.last_primary_eid = if (expert_ids.len > 0 and expert_ids[0] < self.num_experts) expert_ids[0] else vpage.NONE;

        lp.pool.pollCompletions();

        var dirty_eids: [512]u32 = undefined;
        var n_dirty: usize = 0;
        for (lp.pinned_eids.items) |eid| {
            const res = try lp.pool.ensureResidentQueued(eid);
            if (lp.cached_slot_va[eid] != res.va) {
                self.updateHostDescCache(lp, eid, res.va);
                if (n_dirty < dirty_eids.len) {
                    dirty_eids[n_dirty] = eid;
                }
                n_dirty += 1;
            }
        }

        var wait_sig: ?hal.Signal = null;
        var desc_copy_on_qcopy = false;
        if (self.device) |dev| {
            if (n_dirty > 0 or lp.descs_vram_stale) {
                const b13_hp = if (lp.descs_w13_buf) |b13| b13.host_ptr else null;
                const b2_hp = if (lp.descs_w2_buf) |b2| b2.host_ptr else null;
                if (b13_hp != null and b2_hp != null and !lp.descs_vram_stale and n_dirty <= dirty_eids.len) {
                    const desc_sz = @sizeOf(abi.Hix2Hi2V5Desc);
                    for (dirty_eids[0..n_dirty]) |eid| {
                        const off13 = lp.descs_w13_offset + @as(usize, eid) * desc_sz;
                        const off2 = lp.descs_w2_offset + @as(usize, eid) * desc_sz;
                        @memcpy(b13_hp.?[off13..][0..desc_sz], std.mem.asBytes(&lp.host_descs_w13[eid]));
                        @memcpy(b2_hp.?[off2..][0..desc_sz], std.mem.asBytes(&lp.host_descs_w2[eid]));
                    }
                    lp.descs_vram_stale = false;
                } else if (self.desc_stage_buf != null and self.q_copy != null) {
                    try self.stageAndCopyTablesAsync(lp, self.q_copy.?, 0);
                    desc_copy_on_qcopy = true;
                    lp.descs_vram_stale = false;
                } else if (lp.descs_vram_stale) {
                    if (lp.descs_w13_buf) |b13| {
                        try dev.copyH2D(b13, lp.descs_w13_offset, std.mem.sliceAsBytes(lp.host_descs_w13));
                    }
                    if (lp.descs_w2_buf) |b2| {
                        try dev.copyH2D(b2, lp.descs_w2_offset, std.mem.sliceAsBytes(lp.host_descs_w2));
                    }
                    lp.descs_vram_stale = false;
                } else {
                    for (lp.pinned_eids.items) |eid| {
                        try self.patchExpertDesc(lp, eid, lp.cached_slot_va[eid]);
                    }
                }
            }
            wait_sig = try lp.pool.commitH2DBatch(lp.pinned_eids.items, desc_copy_on_qcopy);
        }

        if (self.enable_transition_prefetch and
            layer_idx + 1 < self.num_layers and
            expert_ids.len > 0 and
            expert_ids.len <= 8)
        {
            var preds: [8]u32 = undefined;
            var n_preds: usize = 0;
            const n_src = @min(@as(usize, 2), expert_ids.len);
            for (expert_ids[0..n_src]) |src_eid| {
                if (src_eid >= self.num_experts) continue;
                const cand_eids = lp.trans_eids[src_eid];
                const cand_cnts = lp.trans_cnts[src_eid];
                for (0..2) |j| {
                    const peid = cand_eids[j];
                    if (peid < self.num_experts and cand_cnts[j] >= 2 and n_preds < preds.len) {
                        preds[n_preds] = peid;
                        n_preds += 1;
                    }
                }
            }
            if (n_preds < self.max_prefetch_per_layer and n_preds < preds.len) {
                if (self.profile) |prof| {
                    var top_next: [16]u32 = undefined;
                    const want = @min(top_next.len, self.num_experts);
                    const got = prof.topExpertsForLayer(layer_idx + 1, top_next[0..want]);
                    for (top_next[0..got]) |teid| {
                        if (n_preds >= self.max_prefetch_per_layer or n_preds >= preds.len) break;
                        if (self.isExpertResident(layer_idx + 1, teid)) continue;
                        if (!containsU32(preds[0..n_preds], teid)) {
                            preds[n_preds] = teid;
                            n_preds += 1;
                        }
                    }
                }
            }
            if (n_preds > 0) {
                try self.prefetchLayerExpertsAdvisory(layer_idx + 1, preds[0..n_preds], self.max_prefetch_per_layer);
            }
        }
        return wait_sig;
    }

    /// Guarantees every deduplicated expert in `expert_ids` is pinned in VRAM for `layer_idx`,
    /// synchronized via a hardware cross-queue barrier on `q_compute`, with device `descs` patched.
    pub fn prepareLayerExperts(
        self: *MoeExpertPager,
        layer_idx: usize,
        expert_ids: []const u32,
        q_compute: ?hal.QueueHandle,
    ) !void {
        if (try self.prepareLayerExpertsBegin(layer_idx, expert_ids)) |bs| {
            const dev = self.device orelse return error.InvalidGpu;
            const qc = q_compute orelse return error.InvalidGpu;
            try dev.submitBarrier(qc, &.{bs}, null);
        }
    }

    /// Ping-pong wave preparation: unpins ONLY `unpin_eids` (already finished on GPU, e.g. Wave w-2),
    /// queues `wave_eids` (`<= slot_cap/2`) on `q_copy` concurrently with Wave w-1 compute, fences once,
    /// and returns zero-copy host-pinned descriptor VAs at `stage_slot` when `desc_stage_buf` is mapped.
    pub fn prepareLayerWaveExperts(
        self: *MoeExpertPager,
        layer_idx: usize,
        wave_eids: []const u32,
        unpin_eids: ?[]const u32,
        q_compute: ?hal.QueueHandle,
        stage_slot: usize,
    ) !WaveDescVas {
        const lp = &self.layers[layer_idx];
        if (unpin_eids) |ueids| {
            for (ueids) |eid| {
                var i: usize = 0;
                while (i < lp.pinned_eids.items.len) {
                    if (lp.pinned_eids.items[i] == eid) {
                        lp.pool.unpin(eid);
                        _ = lp.pinned_eids.swapRemove(i);
                        break;
                    }
                    i += 1;
                }
            }
        }

        for (wave_eids) |eid| {
            if (eid >= self.num_experts) return error.InvalidExpertId;
            if (containsU32(lp.pinned_eids.items, eid)) continue;
            if (lp.pinned_eids.items.len >= lp.pool.cfg.num_vram_slots) return error.TooManyActiveExperts;
            lp.pool.pin(eid);
            try lp.pinned_eids.append(self.allocator, eid);
            lp.pool.bumpPageScore(eid, 1.0);
            if (containsU32(lp.prefetched_eids.items, eid)) {
                self.lookahead_hits += 1;
            }
        }
        lp.prefetched_eids.clearRetainingCapacity();

        if (self.profile) |prof| {
            prof.recordLayerHits(layer_idx, wave_eids, 1.0);
        }

        lp.pool.pollCompletions();

        var any_dirty = false;
        for (wave_eids) |eid| {
            const res = try lp.pool.ensureResidentQueued(eid);
            if (lp.cached_slot_va[eid] != res.va) {
                self.updateHostDescCache(lp, eid, res.va);
                any_dirty = true;
            }
        }
        if (any_dirty) {
            lp.descs_vram_stale = true;
        }

        if (self.device) |dev| {
            const qc = q_compute orelse return error.InvalidGpu;
            if (try lp.pool.commitH2DBatch(wave_eids, false)) |bs| {
                try dev.submitBarrier(qc, &.{bs}, null);
            }
            if (self.desc_stage_buf) |dsb| {
                const hp = dsb.host_ptr orelse return error.InvalidGpu;
                const slot_base_off = (stage_slot & 1) * 2 * self.desc_stage_stride;
                const w13_off = slot_base_off;
                const w2_off = slot_base_off + self.desc_stage_stride;
                @memcpy(hp[w13_off..][0..self.desc_table_bytes], std.mem.sliceAsBytes(lp.host_descs_w13));
                @memcpy(hp[w2_off..][0..self.desc_table_bytes], std.mem.sliceAsBytes(lp.host_descs_w2));
                return .{ .w13_va = dsb.va + w13_off, .w2_va = dsb.va + w2_off };
            }
            if (any_dirty) {
                if (lp.descs_w13_buf) |b13| {
                    try dev.copyH2D(b13, lp.descs_w13_offset, std.mem.sliceAsBytes(lp.host_descs_w13));
                }
                if (lp.descs_w2_buf) |b2| {
                    try dev.copyH2D(b2, lp.descs_w2_offset, std.mem.sliceAsBytes(lp.host_descs_w2));
                }
                lp.descs_vram_stale = false;
            }
            return .{
                .w13_va = if (lp.descs_w13_buf) |b13| b13.va + lp.descs_w13_offset else 0,
                .w2_va = if (lp.descs_w2_buf) |b2| b2.va + lp.descs_w2_offset else 0,
            };
        }
        return .{ .w13_va = 0, .w2_va = 0 };
    }

    /// Protected-preserving advisory prefetch capped to `max_count` new transfers.
    pub fn prefetchLayerExpertsAdvisory(
        self: *MoeExpertPager,
        layer_idx: usize,
        pred_ids: []const u32,
        max_count: usize,
    ) !void {
        const lp = &self.layers[layer_idx];
        self.unpinLayer(layer_idx);
        lp.prefetched_eids.clearRetainingCapacity();

        var started_count: usize = 0;
        for (pred_ids) |eid| {
            if (started_count >= max_count) break;
            if (eid >= self.num_experts) continue;
            if (containsU32(lp.prefetched_eids.items, eid)) continue;
            const started = try lp.pool.prefetchH2DAdvisory(eid);
            if (started) {
                self.lookahead_prefetches += 1;
                try lp.prefetched_eids.append(self.allocator, eid);
                started_count += 1;
            }
        }
    }

    /// Advisory lookahead H2D prefetch for predicted `layer_idx` experts on `q_copy`.
    /// Never pins or alters computation results.
    pub fn prefetchLayerExperts(
        self: *MoeExpertPager,
        layer_idx: usize,
        pred_ids: []const u32,
    ) !void {
        const lp = &self.layers[layer_idx];
        // Safe: caller has waited on layer_idx - 1 router, so previous step's layer_idx kernels already finished.
        self.unpinLayer(layer_idx);
        lp.prefetched_eids.clearRetainingCapacity();

        var count: usize = 0;
        for (pred_ids) |eid| {
            if (eid >= self.num_experts) continue;
            if (containsU32(lp.prefetched_eids.items, eid)) continue;
            if (count >= lp.pool.cfg.num_vram_slots) break;
            const started = try lp.pool.prefetchH2D(eid);
            if (started) self.lookahead_prefetches += 1;
            try lp.prefetched_eids.append(self.allocator, eid);
            count += 1;
        }
    }

    pub fn snapshotStats(self: *const MoeExpertPager) MoeOffloadStats {
        var s = MoeOffloadStats{
            .lookahead_hits = self.lookahead_hits,
            .prewarmed_experts = self.prewarmed_experts,
        };
        for (self.layers) |lp| {
            s.hits_vram += lp.pool.stats.hits_vram;
            s.misses_h2d += lp.pool.stats.misses_h2d;
            s.prefetches_issued += lp.pool.stats.prefetches_issued;
            s.evictions_clean += lp.pool.stats.evictions_clean;
            s.evictions_dirty_d2h += lp.pool.stats.evictions_dirty_d2h;
            s.bytes_h2d += lp.pool.stats.bytes_h2d;
            s.bytes_disk_read += lp.pool.stats.bytes_disk_read;
        }
        return s;
    }
};

fn buildTestBlob(
    allocator: std.mem.Allocator,
    n_exp: usize,
    r_total: u32,
    k_cols: u32,
    tag: u32,
) ![]u8 {
    const slices = try allocator.alloc(hi2_v5.RepackedV5Slice, n_exp);
    defer {
        for (slices) |*sl| sl.deinit();
        allocator.free(slices);
    }
    const g_r: usize = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    const raw_off = try allocator.alloc(u32, g_r + 1);
    defer allocator.free(raw_off);
    const nbits = try allocator.alloc(u8, g_r);
    defer allocator.free(nbits);
    @memset(nbits, 4);

    const wr = try hi2_v5.rowWordsV5(k_cols, 4);
    var cur_w: u32 = 0;
    raw_off[0] = 0;
    for (0..g_r) |g| {
        const br: u32 = @min(hi2_v5.ROW_GROUP, r_total - @as(u32, @intCast(g)) * hi2_v5.ROW_GROUP);
        cur_w += br * wr;
        raw_off[g + 1] = cur_w;
    }
    const codes = try allocator.alloc(u32, cur_w);
    defer allocator.free(codes);
    const rs = try allocator.alloc(f32, r_total);
    defer allocator.free(rs);

    for (0..n_exp) |e| {
        for (codes, 0..) |*cw, i| {
            const x = (@as(u32, @intCast(i)) +% @as(u32, @intCast(e * 37)) +% tag) *% 0x9E37_79B9;
            cw.* = x & 0x7777_7777;
        }
        for (rs, 0..) |*rv, r| {
            rv.* = @as(f32, @floatFromInt(r + e * 3 + 1)) * 0.01;
        }
        slices[e] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = 128,
            .rot_out = 1,
            .codes = codes,
            .block_off = raw_off,
            .block_nbits = nbits,
            .row_scale = rs,
        });
    }
    return hi2_v5.packHi2V5BlobFromSlices(allocator, slices);
}

test "MoeExpertPager 4-layer HI2BLOB2 knapsack slots + descriptor patching" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x100 + l * 31));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x500 + l * 31));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    const layer_wts = [_]f32{ 4.0, 2.0, 1.0, 1.0 };
    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_budget_mb = 0,
        .min_slots_per_layer = 4,
        .layer_weights = &layer_wts,
    });
    defer pager.deinit();

    // Verify floor >= 4 slots per layer
    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 4), pager.layerVramSlots(l));
    }

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);
    }

    // Demand active sets and verify descriptor VAs match resident slab contents
    const active0 = [_]u32{ 0, 3, 7, 15 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.layers[0].pool.vramSlotVa(pager.layers[0].pool.entries[eid].vram_slot);
        try std.testing.expectEqual(exp_va, d13_emu[0][eid].codes_va);
        try std.testing.expect(d2_emu[0][eid].codes_va > d13_emu[0][eid].codes_va);
    }

    // Rotate through all remaining experts -> triggers clean evictions only
    const active1 = [_]u32{ 1, 2, 4, 5 };
    try pager.prepareLayerExperts(0, &active1, null);
    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 8);
    try std.testing.expect(st.evictions_clean >= 4);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
}

test "MoeExpertPager 3-tier oversubscribed RAM + disk reload + lookahead hit tracking" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x900 + l * 19));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0xC00 + l * 19));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);

    // Walk all 16 experts across layer 0 (ram=6 < 16 forces disk reload) + test lookahead hit on layer 1
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);

    // Check layer 0 expert 15 row_scale matches expected packed value via patched desc pointer!
    const rs_ptr: [*]const f32 = @ptrFromInt(d13_emu[0][15].row_scale_va);
    try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(15 * 3 + 1)) * 0.01, rs_ptr[0], 1e-6);

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.bytes_disk_read > 0);
}

test "MoeExpertPager profile knapsack, prewarmFromProfile, live update, and transition prefetch" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 256, 256, @intCast(0x400 + l * 17));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 256, 256, @intCast(0x700 + l * 17));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    var prof = try expert_profile.ExpertProfile.init(allocator, n_layers, n_exp);
    defer prof.deinit();
    // Layer 0 skewed: experts 2, 5, 9 hot. Layer 1 flat across experts 0..11.
    prof.recordLayerHits(0, &.{ 2, 5, 9 }, 50.0);
    for (0..12) |e| prof.recordLayerHits(1, &.{@intCast(e)}, 5.0);
    _ = prof.onTokenStep(10);

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_budget_mb = 1,
        .vram_slots_per_layer = 0,
        .min_slots_per_layer = 2,
        .profile = &prof,
        .enable_transition_prefetch = true,
        .max_prefetch_per_layer = 2,
    });
    defer pager.deinit();
    try std.testing.expect(pager.layerVramSlots(1) > pager.layerVramSlots(0));

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);

    const warmed = try pager.prewarmFromProfile(&prof);
    try std.testing.expect(warmed > 0);
    // Hottest expert 2 in layer 0 must already be resident in VRAM with 0 runtime misses.
    try std.testing.expectEqual(vpage.Tier.vram, pager.layers[0].pool.entries[2].tier);
    try std.testing.expectEqual(@as(u64, 0), pager.snapshotStats().misses_h2d);

    // Prepare layer 0 active experts; live scores must increase in `prof`.
    const before_s = prof.layerScores(0)[1];
    try pager.prepareLayerExperts(0, &.{ 2, 1 }, null);
    try std.testing.expect(prof.layerScores(0)[1] > before_s);

    // Repeated co-activation 2 -> 14 trains transition table and safely prefetches 14 into layer 1.
    for (0..3) |_| {
        try pager.prepareLayerExperts(0, &.{2}, null);
        try pager.prepareLayerExperts(1, &.{14}, null);
    }
    try pager.prepareLayerExperts(0, &.{2}, null);
    pager.onTokenStep(1);
    try std.testing.expectEqual(@as(u64, 11), prof.total_tokens);
}
