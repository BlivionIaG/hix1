const std = @import("std");
const hal = @import("../hal/hal.zig");
const Hip = @import("../hal/hip_thin.zig");
const cfg_mod = @import("../loader/config.zig");

pub const LayerKv = struct {
    k_cache: hal.DeviceBuf, // [B, H, cap_slots, D] f16
    v_cache: hal.DeviceBuf, // [B, H, cap_slots, D] f16
    kpos: hal.DeviceBuf,    // [B, cap_slots] i32
    canon_q: hal.DeviceBuf, // [B, 3, C] f32
    canon_k: hal.DeviceBuf, // [B, 3, C] f32
    canon_v: hal.DeviceBuf, // [B, 3, v_rows] f32
    canon_o: hal.DeviceBuf, // [B, 3, C] f32
    canon_m: hal.DeviceBuf, // [B, 3, fc] f32
    cap_slots: u32,
    window: u32,
};

pub fn kvBytesPerSeq(cfg: *const cfg_mod.ModelConfig, max_seq: u32) usize {
    const c = cfg.width;
    const h = cfg.heads;
    const d = cfg.head_dim;
    const fc = cfg.mlp_fc;
    var total: usize = 0;
    for (0..cfg.layers) |i| {
        const li: u32 = @intCast(i);
        const is_glob = cfg.isGlobalLayer(li);
        const cap_slots: u32 = if (is_glob) max_seq else @min(max_seq, cfg.swa);
        const kv_bytes: usize = @as(usize, h) * cap_slots * d * @sizeOf(f16);
        const v_rows: u32 = if (cfg.has_skipv1 and li >= 1) c / 2 else c;
        total += kv_bytes * 2;
        total += @as(usize, cap_slots) * @sizeOf(i32);
        total += 3 * @as(usize, c) * @sizeOf(f32) * 3; // canon q, k, o
        total += 3 * @as(usize, v_rows) * @sizeOf(f32);
        total += 3 * @as(usize, fc) * @sizeOf(f32);
    }
    return total;
}

pub const KvState = struct {
    layers: []LayerKv,
    allocator: std.mem.Allocator,
    pos: u32 = 0,
    max_seq: u32,
    batch_size: u32 = 1,

    pub fn init(allocator: std.mem.Allocator, dev: *Hip.Device, cfg: *const cfg_mod.ModelConfig, max_seq: u32) !KvState {
        return initBatched(allocator, dev, cfg, max_seq, 1);
    }

    pub fn initBatched(
        allocator: std.mem.Allocator,
        dev: *Hip.Device,
        cfg: *const cfg_mod.ModelConfig,
        max_seq: u32,
        batch_size: u32,
    ) !KvState {
        const layers = try allocator.alloc(LayerKv, cfg.layers);
        errdefer allocator.free(layers);

        const b: usize = @max(batch_size, 1);
        const c = cfg.width;
        const h = cfg.heads;
        const d = cfg.head_dim;
        const fc = cfg.mlp_fc;

        var initialized: usize = 0;
        errdefer {
            for (0..initialized) |i| freeLayer(dev, &layers[i]);
        }

        for (0..cfg.layers) |i| {
            const li: u32 = @intCast(i);
            const is_glob = cfg.isGlobalLayer(li);
            const window: u32 = if (is_glob) 0 else cfg.swa;
            const cap_slots: u32 = if (is_glob) max_seq else @min(max_seq, cfg.swa);
            const kv_bytes: usize = b * @as(usize, h) * cap_slots * d * @sizeOf(f16);
            const v_rows: u32 = if (cfg.has_skipv1 and li >= 1) c / 2 else c;

            layers[i] = .{
                .k_cache = try dev.alloc(kv_bytes),
                .v_cache = try dev.alloc(kv_bytes),
                .kpos = try dev.alloc(b * @as(usize, cap_slots) * @sizeOf(i32)),
                .canon_q = try dev.alloc(b * 3 * @as(usize, c) * @sizeOf(f32)),
                .canon_k = try dev.alloc(b * 3 * @as(usize, c) * @sizeOf(f32)),
                .canon_v = try dev.alloc(b * 3 * @as(usize, v_rows) * @sizeOf(f32)),
                .canon_o = try dev.alloc(b * 3 * @as(usize, c) * @sizeOf(f32)),
                .canon_m = try dev.alloc(b * 3 * @as(usize, fc) * @sizeOf(f32)),
                .cap_slots = cap_slots,
                .window = window,
            };
            initialized += 1;
        }

        var st = KvState{
            .layers = layers,
            .allocator = allocator,
            .max_seq = max_seq,
            .batch_size = @intCast(b),
        };
        try st.resetAsync(dev);
        return st;
    }

    fn freeLayer(dev: *Hip.Device, l: *LayerKv) void {
        dev.free(l.k_cache);
        dev.free(l.v_cache);
        dev.free(l.kpos);
        dev.free(l.canon_q);
        dev.free(l.canon_k);
        dev.free(l.canon_v);
        dev.free(l.canon_o);
        dev.free(l.canon_m);
    }

    pub fn deinit(self: *KvState, dev: *Hip.Device) void {
        for (self.layers) |*l| freeLayer(dev, l);
        self.allocator.free(self.layers);
    }

    pub fn resetAsync(self: *KvState, dev: *Hip.Device) !void {
        self.pos = 0;
        for (self.layers) |l| {
            try dev.memsetAsync(l.kpos, 0xFF, l.kpos.bytes);
            try dev.memsetAsync(l.canon_q, 0, l.canon_q.bytes);
            try dev.memsetAsync(l.canon_k, 0, l.canon_k.bytes);
            try dev.memsetAsync(l.canon_v, 0, l.canon_v.bytes);
            try dev.memsetAsync(l.canon_o, 0, l.canon_o.bytes);
            try dev.memsetAsync(l.canon_m, 0, l.canon_m.bytes);
        }
    }

    pub fn reset(self: *KvState, dev: *Hip.Device) !void {
        try self.resetAsync(dev);
        try dev.sync();
    }

    pub fn totalBytes(self: *const KvState) usize {
        var total: usize = 0;
        for (self.layers) |l| {
            total += l.k_cache.bytes + l.v_cache.bytes + l.kpos.bytes;
        }
        return total;
    }
};
