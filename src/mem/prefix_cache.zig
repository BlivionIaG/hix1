const std = @import("std");
const cfg_mod = @import("../loader/config.zig");
const kv_mod = @import("kv_cache.zig");
const model_mod = @import("../model/vektor1.zig");

const MAGIC = "HIX1KV01";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 8 + 7 * 4;

pub const ModelStamp = struct {
    size: u64,
    mtime: i64,
};

pub fn statFile(allocator: std.mem.Allocator, path: []const u8) !ModelStamp {
    const z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
    return .{
        .size = @intCast(st.size),
        .mtime = @intCast(st.mtime().sec),
    };
}

pub fn defaultCacheDir(allocator: std.mem.Allocator) !?[]u8 {
    const home_c = std.c.getenv("HOME") orelse return null;
    const home = std.mem.span(home_c);
    if (home.len == 0) return null;
    const path = try std.fmt.allocPrint(allocator, "{s}/.cache/hix1", .{home});
    return path;
}

fn mkdirOne(allocator: std.mem.Allocator, path: []const u8) void {
    const z = allocator.dupeSentinel(u8, path, 0) catch return;
    defer allocator.free(z);
    _ = std.c.mkdir(z.ptr, 0o755);
}

pub fn ensureDir(allocator: std.mem.Allocator, dir: []const u8) void {
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| {
        if (slash > 0) mkdirOne(allocator, dir[0..slash]);
    }
    mkdirOne(allocator, dir);
}

pub fn computeCacheKey(
    st_size: u64,
    st_mtime: i64,
    cfg: *const cfg_mod.ModelConfig,
    prefix_ids: []const u32,
) [16]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var u64_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &u64_le, st_size, .little);
    h.update(&u64_le);
    std.mem.writeInt(i64, &u64_le, st_mtime, .little);
    h.update(&u64_le);

    var u32_le: [4]u8 = undefined;
    inline for (.{
        cfg.layers,
        cfg.heads,
        cfg.kv_heads,
        cfg.width,
        cfg.head_dim,
        cfg.vocab,
        cfg.mlp_fc,
        cfg.mlp_hidden,
        cfg.swa,
        cfg.swa_global_every,
        cfg.rope_pairs,
        cfg.rope_orig_context,
        @as(u32, @intFromBool(cfg.has_x0_mix)),
        @as(u32, @intFromBool(cfg.has_unet)),
        @as(u32, @intFromBool(cfg.has_skipv1)),
        @as(u32, @intFromBool(cfg.has_swiglu)),
        @as(u32, @intFromBool(cfg.has_attn_gate)),
        @as(u32, @intCast(prefix_ids.len)),
    }) |v| {
        std.mem.writeInt(u32, &u32_le, v, .little);
        h.update(&u32_le);
    }

    for (prefix_ids) |tid| {
        std.mem.writeInt(u32, &u32_le, tid, .little);
        h.update(&u32_le);
    }

    var digest: [32]u8 = undefined;
    h.final(&digest);
    const hex = "0123456789abcdef";
    var out: [16]u8 = undefined;
    for (0..8) |i| {
        out[i * 2] = hex[(digest[i] >> 4) & 0xf];
        out[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    return out;
}

fn expectedPayloadBytes(cfg: *const cfg_mod.ModelConfig, layers: []const kv_mod.LayerKv, prefix_len: u32) usize {
    const p: usize = prefix_len;
    const h: usize = cfg.heads;
    const d: usize = cfg.head_dim;
    var total: usize = HEADER_BYTES;
    for (layers) |lk| {
        total += h * p * d * @sizeOf(f16); // k_cache slices
        total += h * p * d * @sizeOf(f16); // v_cache slices
        total += p * @sizeOf(i32);         // kpos
        total += lk.canon_q.bytes;
        total += lk.canon_k.bytes;
        total += lk.canon_v.bytes;
        total += lk.canon_o.bytes;
        total += lk.canon_m.bytes;
    }
    return total;
}

fn writeHeader(buf: []u8, cfg: *const cfg_mod.ModelConfig, prefix_len: u32) void {
    @memcpy(buf[0..8], MAGIC);
    std.mem.writeInt(u32, buf[8..12], VERSION, .little);
    std.mem.writeInt(u32, buf[12..16], cfg.layers, .little);
    std.mem.writeInt(u32, buf[16..20], cfg.heads, .little);
    std.mem.writeInt(u32, buf[20..24], cfg.head_dim, .little);
    std.mem.writeInt(u32, buf[24..28], prefix_len, .little);
    std.mem.writeInt(u32, buf[28..32], cfg.width, .little);
    std.mem.writeInt(u32, buf[32..36], cfg.mlp_fc, .little);
}

pub fn tryLoad(
    allocator: std.mem.Allocator,
    model: *model_mod.Vektor1Model,
    path: []const u8,
    expected_len: u32,
) !bool {
    if (expected_len == 0) return false;
    for (model.kv.layers) |lk| {
        if (expected_len > lk.cap_slots) return false;
    }

    const raw = cfg_mod.readEntireFile(allocator, path) catch return false;
    defer allocator.free(raw);

    const expect_bytes = expectedPayloadBytes(&model.cfg, model.kv.layers, expected_len);
    if (raw.len != expect_bytes or raw.len < HEADER_BYTES) return false;
    if (!std.mem.eql(u8, raw[0..8], MAGIC)) return false;
    if (std.mem.readInt(u32, raw[8..12], .little) != VERSION) return false;
    if (std.mem.readInt(u32, raw[12..16], .little) != model.cfg.layers) return false;
    if (std.mem.readInt(u32, raw[16..20], .little) != model.cfg.heads) return false;
    if (std.mem.readInt(u32, raw[20..24], .little) != model.cfg.head_dim) return false;
    if (std.mem.readInt(u32, raw[24..28], .little) != expected_len) return false;
    if (std.mem.readInt(u32, raw[28..32], .little) != model.cfg.width) return false;
    if (std.mem.readInt(u32, raw[32..36], .little) != model.cfg.mlp_fc) return false;

    const p: usize = expected_len;
    const h: usize = model.cfg.heads;
    const d: usize = model.cfg.head_dim;
    const kv_head_bytes: usize = p * d * @sizeOf(f16);
    const kpos_bytes: usize = p * @sizeOf(i32);

    var off: usize = HEADER_BYTES;
    for (model.kv.layers) |lk| {
        if (lk.kpos.bytes > kpos_bytes) {
            try model.dev.memsetAsync(lk.kpos, 0xFF, lk.kpos.bytes);
        }
        const stride_bytes: usize = @as(usize, lk.cap_slots) * d * @sizeOf(f16);
        for (0..h) |hi| {
            try model.dev.htodOffsetAsync(lk.k_cache, hi * stride_bytes, raw[off .. off + kv_head_bytes]);
            off += kv_head_bytes;
        }
        for (0..h) |hi| {
            try model.dev.htodOffsetAsync(lk.v_cache, hi * stride_bytes, raw[off .. off + kv_head_bytes]);
            off += kv_head_bytes;
        }
        try model.dev.htodAsync(lk.kpos, raw[off .. off + kpos_bytes]);
        off += kpos_bytes;

        inline for (.{ lk.canon_q, lk.canon_k, lk.canon_v, lk.canon_o, lk.canon_m }) |cb| {
            try model.dev.htodAsync(cb, raw[off .. off + cb.bytes]);
            off += cb.bytes;
        }
    }

    var pos_v: u32 = expected_len;
    try model.dev.htodAsync(model.d_pos, std.mem.asBytes(&pos_v));
    try model.dev.sync();
    model.kv.pos = expected_len;
    return true;
}

pub fn save(
    allocator: std.mem.Allocator,
    model: *model_mod.Vektor1Model,
    path: []const u8,
    prefix_len: u32,
) !void {
    if (prefix_len == 0) return;
    for (model.kv.layers) |lk| {
        if (prefix_len > lk.cap_slots) return;
    }

    const total = expectedPayloadBytes(&model.cfg, model.kv.layers, prefix_len);
    const buf = try allocator.alloc(u8, total);
    defer allocator.free(buf);
    writeHeader(buf, &model.cfg, prefix_len);

    const p: usize = prefix_len;
    const h: usize = model.cfg.heads;
    const d: usize = model.cfg.head_dim;
    const kv_head_bytes: usize = p * d * @sizeOf(f16);
    const kpos_bytes: usize = p * @sizeOf(i32);

    var off: usize = HEADER_BYTES;
    for (model.kv.layers) |lk| {
        const stride_bytes: usize = @as(usize, lk.cap_slots) * d * @sizeOf(f16);
        for (0..h) |hi| {
            try model.dev.dtohOffsetAsync(buf[off .. off + kv_head_bytes], lk.k_cache, hi * stride_bytes);
            off += kv_head_bytes;
        }
        for (0..h) |hi| {
            try model.dev.dtohOffsetAsync(buf[off .. off + kv_head_bytes], lk.v_cache, hi * stride_bytes);
            off += kv_head_bytes;
        }
        try model.dev.dtohAsync(buf[off .. off + kpos_bytes], lk.kpos);
        off += kpos_bytes;

        inline for (.{ lk.canon_q, lk.canon_k, lk.canon_v, lk.canon_o, lk.canon_m }) |cb| {
            try model.dev.dtohAsync(buf[off .. off + cb.bytes], cb);
            off += cb.bytes;
        }
    }
    try model.dev.sync();

    const pid: c_int = std.c.getpid();
    const tmp_path = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}", .{ path, pid }, 0);
    defer allocator.free(tmp_path);
    const final_z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(final_z);

    const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileOpenFailed;
    var closed = false;
    errdefer if (!closed) {
        _ = std.c.close(fd);
    };

    var woff: usize = 0;
    while (woff < buf.len) {
        const w = std.c.write(fd, buf.ptr + woff, buf.len - woff);
        if (w <= 0) return error.FileWriteFailed;
        woff += @intCast(w);
    }
    _ = std.c.close(fd);
    closed = true;

    if (std.c.rename(tmp_path.ptr, final_z.ptr) != 0) return error.FileRenameFailed;
}
