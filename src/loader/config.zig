const std = @import("std");

pub const ModelConfig = struct {
    layers: u32,
    heads: u32,
    kv_heads: u32,
    width: u32,
    head_dim: u32,
    vocab: u32,
    context: u32,
    mlp_fc: u32,
    mlp_hidden: u32,
    softcap: f32,
    attn_scale: f32,
    ln_eps: f32,
    qk_norm_eps: f32,
    rope_theta: f64,
    rope_scale: f64,
    rope_pairs: u32,
    rope_orig_context: u32,
    swa: u32,
    swa_global_every: u32,
    has_x0_mix: bool,
    has_unet: bool,
    has_skipv1: bool,
    has_swiglu: bool,
    has_attn_gate: bool,
    canon: [5]bool, // q, k, v, o, m

    pub fn isGlobalLayer(self: *const ModelConfig, layer: u32) bool {
        if (self.swa == 0 or self.swa_global_every == 0) return true;
        return ((layer + 1) % self.swa_global_every) == 0;
    }

    pub fn unetSkips(self: *const ModelConfig) u32 {
        if (!self.has_unet) return 0;
        return (self.layers - 1) / 2;
    }

    pub fn unetInto(self: *const ModelConfig, layer: u32) ?u32 {
        const skips = self.unetSkips();
        if (layer >= self.layers) return null;
        const k = self.layers - 1 - layer;
        return if (k < skips) k else null;
    }
};

pub fn readEntireFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const z = try allocator.dupeSentinel(u8, path, 0);
    defer allocator.free(z);
    const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.FileReadFailed;
    if (st.size < 0) return error.FileReadFailed;
    const n: usize = @intCast(st.size);
    const buf = try allocator.alloc(u8, n);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < n) {
        const r = std.c.read(fd, buf.ptr + off, n - off);
        if (r <= 0) return error.FileReadFailed;
        off += @intCast(r);
    }
    return buf;
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8, default: ?u32) !u32 {
    const val = obj.get(key) orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .integer => |v| @intCast(v),
        .float => |v| @intFromFloat(v),
        else => error.InvalidConfigField,
    };
}

fn jsonF64(obj: std.json.ObjectMap, key: []const u8, default: ?f64) !f64 {
    const val = obj.get(key) orelse return default orelse error.MissingConfigField;
    return switch (val) {
        .float => |v| v,
        .integer => |v| @floatFromInt(v),
        else => error.InvalidConfigField,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, default: bool) bool {
    const val = obj.get(key) orelse return default;
    return switch (val) {
        .bool => |b| b,
        else => default,
    };
}

pub fn loadModelConfig(allocator: std.mem.Allocator, model_dir: []const u8) !ModelConfig {
    const path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(path);
    const raw = try readEntireFile(allocator, path);
    defer allocator.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const cfg_val = root.get("config") orelse parsed.value;
    const c = cfg_val.object;
    const lv = (c.get("levers") orelse return error.MissingConfigField).object;

    var canon_mask: [5]bool = @splat(false);
    if (c.get("canon")) |cv| {
        for (cv.array.items) |item| {
            const s = item.string;
            if (std.mem.eql(u8, s, "q")) canon_mask[0] = true;
            if (std.mem.eql(u8, s, "k")) canon_mask[1] = true;
            if (std.mem.eql(u8, s, "v")) canon_mask[2] = true;
            if (std.mem.eql(u8, s, "o")) canon_mask[3] = true;
            if (std.mem.eql(u8, s, "m")) canon_mask[4] = true;
        }
    }

    return .{
        .layers = try jsonU32(c, "layers", null),
        .heads = try jsonU32(c, "heads", null),
        .kv_heads = try jsonU32(c, "kv_heads", null),
        .width = try jsonU32(c, "width", null),
        .head_dim = try jsonU32(c, "head_dim", null),
        .vocab = try jsonU32(c, "vocab", null),
        .context = try jsonU32(c, "context", 1024),
        .mlp_fc = try jsonU32(c, "mlp_fc", null),
        .mlp_hidden = try jsonU32(c, "mlp_hidden", null),
        .softcap = @floatCast(try jsonF64(c, "softcap", 15.0)),
        .attn_scale = @floatCast(try jsonF64(c, "attn_scale", 0.125)),
        .ln_eps = @floatCast(try jsonF64(c, "ln_eps", 1e-5)),
        .qk_norm_eps = @floatCast(try jsonF64(c, "qk_norm_eps", 1e-6)),
        .rope_theta = try jsonF64(c, "rope_theta", 10000.0),
        .rope_scale = try jsonF64(c, "rope_scale", 1.0),
        .rope_pairs = try jsonU32(c, "rope_pairs", 32),
        .rope_orig_context = try jsonU32(c, "rope_orig_context", 1024),
        .swa = try jsonU32(c, "swa", 1024),
        .swa_global_every = try jsonU32(c, "swa_global_every", 4),
        .has_x0_mix = jsonBool(lv, "x0_mix", false),
        .has_unet = jsonBool(lv, "unet", false),
        .has_skipv1 = jsonBool(lv, "skipv1", false),
        .has_swiglu = jsonBool(lv, "swiglu", false),
        .has_attn_gate = jsonBool(lv, "attn_gate", false),
        .canon = canon_mask,
    };
}
