const std = @import("std");
const hal = @import("../hal/hal.zig");
const Hip = @import("../hal/hip_thin.zig");
const cfg_mod = @import("../loader/config.zig");
const st_mod = @import("../loader/safetensors.zig");
const kv_mod = @import("../mem/kv_cache.zig");

const HSACO_BYTES = @embedFile("vektor1_gfx900_hsaco");
pub const MAX_CHUNK_SEQ: u32 = 512;
pub const ATTN_SPLITS: u32 = 16;

pub const LayerWeights = struct {
    qkv_w: hal.DeviceBuf,
    attn_out_w: hal.DeviceBuf,
    fc_w: hal.DeviceBuf,
    proj_w: hal.DeviceBuf,
    ln1_w: hal.DeviceBuf,
    ln1_b: hal.DeviceBuf,
    ln2_w: hal.DeviceBuf,
    ln2_b: hal.DeviceBuf,
    qkv_b: hal.DeviceBuf,
    attn_out_b: hal.DeviceBuf,
    fc_b: hal.DeviceBuf,
    attn_gate_w: hal.DeviceBuf,
    canon_q: hal.DeviceBuf,
    canon_k: hal.DeviceBuf,
    canon_v: hal.DeviceBuf,
    canon_o: hal.DeviceBuf,
    canon_m: hal.DeviceBuf,
};

pub const Kernels = struct {
    mod: Hip.HipModule,
    ping: Hip.HipFunction,
    embed_f16: Hip.HipFunction,
    residual_mix: Hip.HipFunction,
    layernorm: Hip.HipFunction,
    resmix_ln: Hip.HipFunction,
    gemm_f16: Hip.HipFunction,
    gemm_tiled_f16: Hip.HipFunction,
    gemm_smallm_f16: Hip.HipFunction,
    gemv_f16: Hip.HipFunction,
    canon4_bias: Hip.HipFunction,
    canon4_qkv_prefill: Hip.HipFunction,
    canon_resadd_ln: Hip.HipFunction,
    canon_swiglu: Hip.HipFunction,
    qkv_post_kv: Hip.HipFunction,
    canon_qkv_post_kv_decode: Hip.HipFunction,
    fa2_prefill_swa_gate: Hip.HipFunction,
    attn_decode_splitk: Hip.HipFunction,
    attn_decode_reduce_gate: Hip.HipFunction,
    swiglu: Hip.HipFunction,
    residual_add: Hip.HipFunction,
    lm_head_softcap: Hip.HipFunction,
    lm_head_argmax_stage1: Hip.HipFunction,
    argmax_stage2: Hip.HipFunction,
    argmax_rows_stage1: Hip.HipFunction,
    argmax_rows_stage2: Hip.HipFunction,

    pub fn load(dev: *Hip.Device) !Kernels {
        const mod = try dev.loadModuleData(HSACO_BYTES);
        errdefer dev.unloadModule(mod);
        return .{
            .mod = mod,
            .ping = try dev.getFunction(mod, "hix1_ping"),
            .embed_f16 = try dev.getFunction(mod, "hix1_embed_f16"),
            .residual_mix = try dev.getFunction(mod, "hix1_residual_mix_f32"),
            .layernorm = try dev.getFunction(mod, "hix1_layernorm_f32"),
            .resmix_ln = try dev.getFunction(mod, "hix1_resmix_ln_f32"),
            .gemm_f16 = try dev.getFunction(mod, "hix1_gemm_f16_f32"),
            .gemm_tiled_f16 = try dev.getFunction(mod, "hix1_gemm_tiled_f16_f32"),
            .gemm_smallm_f16 = try dev.getFunction(mod, "hix1_gemm_smallm_f16_f32"),
            .gemv_f16 = try dev.getFunction(mod, "hix1_gemv_f16_f32"),
            .canon4_bias = try dev.getFunction(mod, "hix1_canon4_bias_f32"),
            .canon4_qkv_prefill = try dev.getFunction(mod, "hix1_canon4_qkv_prefill_f32"),
            .canon_resadd_ln = try dev.getFunction(mod, "hix1_canon_resadd_ln_f32"),
            .canon_swiglu = try dev.getFunction(mod, "hix1_canon_swiglu_f32"),
            .qkv_post_kv = try dev.getFunction(mod, "hix1_qkv_post_kv_write_f16kv"),
            .canon_qkv_post_kv_decode = try dev.getFunction(mod, "hix1_canon_qkv_post_kv_f16_decode"),
            .fa2_prefill_swa_gate = try dev.getFunction(mod, "hix1_fa2_prefill_swa_gate_f16kv"),
            .attn_decode_splitk = try dev.getFunction(mod, "hix1_attn_decode_splitk_f16kv"),
            .attn_decode_reduce_gate = try dev.getFunction(mod, "hix1_attn_decode_reduce_gate_f32"),
            .swiglu = try dev.getFunction(mod, "hix1_swiglu_f32"),
            .residual_add = try dev.getFunction(mod, "hix1_residual_add_f32"),
            .lm_head_softcap = try dev.getFunction(mod, "hix1_lm_head_softcap_f16_f32"),
            .lm_head_argmax_stage1 = try dev.getFunction(mod, "hix1_lm_head_argmax_stage1_f16_f32"),
            .argmax_stage2 = try dev.getFunction(mod, "hix1_argmax_stage2_f32"),
            .argmax_rows_stage1 = try dev.getFunction(mod, "hix1_argmax_rows_stage1_f32"),
            .argmax_rows_stage2 = try dev.getFunction(mod, "hix1_argmax_rows_stage2_f32"),
        };
    }

    pub fn unload(self: *Kernels, dev: *Hip.Device) void {
        dev.unloadModule(self.mod);
    }
};

pub fn computeRopeTables(
    allocator: std.mem.Allocator,
    cfg: *const cfg_mod.ModelConfig,
    max_seq: u32,
) !struct { cos: []f32, sin: []f32 } {
    const hf: u32 = cfg.head_dim / 2;
    const n: usize = @as(usize, max_seq) * hf;
    const cos_buf = try allocator.alloc(f32, n);
    errdefer allocator.free(cos_buf);
    const sin_buf = try allocator.alloc(f32, n);
    errdefer allocator.free(sin_buf);

    const s = cfg.rope_scale;
    const temp: f64 = if (s > 1.0) 0.1 * @log(s) + 1.0 else 1.0;
    const orig_ctx: f64 = @floatFromInt(cfg.rope_orig_context);
    const hf_f: f64 = @floatFromInt(hf);

    var freqs = try allocator.alloc(f64, hf);
    defer allocator.free(freqs);
    for (0..hf) |i| {
        if (i >= cfg.rope_pairs) {
            freqs[i] = 0.0;
            continue;
        }
        var f = std.math.pow(f64, cfg.rope_theta, -@as(f64, @floatFromInt(i)) / hf_f);
        if (s > 1.0) {
            const r = orig_ctx * f / (2.0 * std.math.pi);
            const g: f64 = if (r <= 1.0) 0.0 else if (r >= 32.0) 1.0 else (r - 1.0) / 31.0;
            f = (1.0 - g) * (f / s) + g * f;
        }
        freqs[i] = f;
    }

    for (0..max_seq) |pos| {
        const pf: f64 = @floatFromInt(pos);
        for (0..hf) |i| {
            const ang = pf * freqs[i];
            const idx = pos * hf + i;
            cos_buf[idx] = @floatCast(temp * @cos(ang));
            sin_buf[idx] = @floatCast(temp * @sin(ang));
        }
    }
    return .{ .cos = cos_buf, .sin = sin_buf };
}

fn readF32LE(bytes: []const u8, idx: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little));
}

fn readF16LE(bytes: []const u8, idx: usize) f16 {
    return @bitCast(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little));
}

fn uploadTensorF16(allocator: std.mem.Allocator, dev: *Hip.Device, tv: st_mod.TensorView) !hal.DeviceBuf {
    if (tv.dtype == .f16) {
        const db = try dev.alloc(tv.bytes.len);
        errdefer dev.free(db);
        try dev.htodAsync(db, tv.bytes);
        return db;
    }
    const n = tv.bytes.len / 4;
    const f16_buf = try allocator.alloc(f16, n);
    defer allocator.free(f16_buf);
    for (0..n) |i| f16_buf[i] = @floatCast(readF32LE(tv.bytes, i));
    const db = try dev.alloc(n * 2);
    errdefer dev.free(db);
    try dev.htod(db, std.mem.sliceAsBytes(f16_buf));
    return db;
}

fn uploadTensorF32(allocator: std.mem.Allocator, dev: *Hip.Device, tv: st_mod.TensorView) !hal.DeviceBuf {
    if (tv.dtype == .f32) {
        const db = try dev.alloc(tv.bytes.len);
        errdefer dev.free(db);
        try dev.htodAsync(db, tv.bytes);
        return db;
    }
    const n = tv.bytes.len / 2;
    const f32_buf = try allocator.alloc(f32, n);
    defer allocator.free(f32_buf);
    for (0..n) |i| f32_buf[i] = @floatCast(readF16LE(tv.bytes, i));
    const db = try dev.alloc(n * 4);
    errdefer dev.free(db);
    try dev.htod(db, std.mem.sliceAsBytes(f32_buf));
    return db;
}

pub const Vektor1Model = struct {
    allocator: std.mem.Allocator,
    dev: *Hip.Device,
    cfg: cfg_mod.ModelConfig,
    batch_size: u32,
    kv_seq_pos: []u32,
    k: Kernels,
    kv: kv_mod.KvState,
    wte: hal.DeviceBuf,
    ln_f_w: hal.DeviceBuf,
    ln_f_b: hal.DeviceBuf,
    layers: []LayerWeights,
    res_scalars: []f32,
    rope_cos: hal.DeviceBuf,
    rope_sin: hal.DeviceBuf,

    // Runtime scratch buffers (sized for MAX_CHUNK_SEQ tokens)
    d_toks: hal.DeviceBuf,
    d_x: hal.DeviceBuf,
    d_x0: hal.DeviceBuf,
    d_a: hal.DeviceBuf,
    d_qkv: hal.DeviceBuf,
    d_q: hal.DeviceBuf,
    d_k: hal.DeviceBuf,
    d_v_own: hal.DeviceBuf,
    d_v1: hal.DeviceBuf,
    d_attn_y: hal.DeviceBuf,
    d_o: hal.DeviceBuf,
    d_h: hal.DeviceBuf,
    d_hc: hal.DeviceBuf,
    d_swiglu: hal.DeviceBuf,
    d_logits: hal.DeviceBuf,
    d_pos: hal.DeviceBuf,
    d_attn_part_m: hal.DeviceBuf,
    d_attn_part_l: hal.DeviceBuf,
    d_attn_part_o: hal.DeviceBuf,
    d_argmax_val: hal.DeviceBuf,
    d_argmax_idx: hal.DeviceBuf,
    h_pinned_tok: hal.PinnedBuf,
    decode_ev: [2]Hip.HipEvent,
    bounds: []hal.DeviceBuf,
    h_logits: []f32,
    decode_graph_exec: ?Hip.HipGraphExec = null,

    pub fn load(allocator: std.mem.Allocator, dev: *Hip.Device, model_dir: []const u8, max_seq: u32) !Vektor1Model {
        return loadWithBatch(allocator, dev, model_dir, max_seq, 1);
    }

    pub fn loadWithBatch(
        allocator: std.mem.Allocator,
        dev: *Hip.Device,
        model_dir: []const u8,
        max_seq: u32,
        batch_size: u32,
    ) !Vektor1Model {
        if (batch_size == 0 or batch_size > MAX_CHUNK_SEQ) return error.InvalidBatchSize;
        const cfg = try cfg_mod.loadModelConfig(allocator, model_dir);
        if (cfg.head_dim != 64) return error.UnsupportedHeadDim;

        const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{model_dir});
        defer allocator.free(st_path);
        var sf = try st_mod.SafetensorsFile.open(allocator, st_path);
        defer sf.deinit();

        var kernels = try Kernels.load(dev);
        errdefer kernels.unload(dev);

        var kv = try kv_mod.KvState.initBatched(allocator, dev, &cfg, max_seq, batch_size);
        errdefer kv.deinit(dev);

        const wte = try uploadTensorF16(allocator, dev, try sf.get("wte"));
        const ln_f_w = try uploadTensorF32(allocator, dev, try sf.get("ln_f.w"));
        const ln_f_b = try uploadTensorF32(allocator, dev, try sf.get("ln_f.b"));

        const rs_tv = try sf.get("residual_scalars");
        const rs_n = rs_tv.bytes.len / rs_tv.dtype.elemBytes();
        const res_scalars = try allocator.alloc(f32, rs_n);
        if (rs_tv.dtype == .f32) {
            @memcpy(std.mem.sliceAsBytes(res_scalars), rs_tv.bytes);
        } else {
            for (0..rs_n) |i| res_scalars[i] = @floatCast(readF16LE(rs_tv.bytes, i));
        }

        const layers = try allocator.alloc(LayerWeights, cfg.layers);
        var name_buf: [128]u8 = undefined;
        for (0..cfg.layers) |i| {
            const p = std.fmt.bufPrint(&name_buf, "h.{d}.qkv.w", .{i}) catch unreachable;
            const qkv_w = try uploadTensorF16(allocator, dev, try sf.get(p));
            const ao_w = try uploadTensorF16(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.attn_out.w", .{i}) catch unreachable));
            const fc_w = try uploadTensorF16(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.fc.w", .{i}) catch unreachable));
            const pr_w = try uploadTensorF16(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.proj.w", .{i}) catch unreachable));

            layers[i] = .{
                .qkv_w = qkv_w,
                .attn_out_w = ao_w,
                .fc_w = fc_w,
                .proj_w = pr_w,
                .ln1_w = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.ln1.w", .{i}) catch unreachable)),
                .ln1_b = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.ln1.b", .{i}) catch unreachable)),
                .ln2_w = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.ln2.w", .{i}) catch unreachable)),
                .ln2_b = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.ln2.b", .{i}) catch unreachable)),
                .qkv_b = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.qkv.b", .{i}) catch unreachable)),
                .attn_out_b = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.attn_out.b", .{i}) catch unreachable)),
                .fc_b = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.fc.b", .{i}) catch unreachable)),
                .attn_gate_w = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.attn_gate.w", .{i}) catch unreachable)),
                .canon_q = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.canon_q", .{i}) catch unreachable)),
                .canon_k = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.canon_k", .{i}) catch unreachable)),
                .canon_v = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.canon_v", .{i}) catch unreachable)),
                .canon_o = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.canon_o", .{i}) catch unreachable)),
                .canon_m = try uploadTensorF32(allocator, dev, try sf.get(std.fmt.bufPrint(&name_buf, "h.{d}.canon_m", .{i}) catch unreachable)),
            };
        }

        const rt = try computeRopeTables(allocator, &cfg, max_seq);
        defer {
            allocator.free(rt.cos);
            allocator.free(rt.sin);
        }
        const rope_cos = try dev.alloc(rt.cos.len * @sizeOf(f32));
        const rope_sin = try dev.alloc(rt.sin.len * @sizeOf(f32));
        try dev.htodAsync(rope_cos, std.mem.sliceAsBytes(rt.cos));
        try dev.htodAsync(rope_sin, std.mem.sliceAsBytes(rt.sin));
        // Flush all async weight + RoPE table uploads before unmapping safetensors or freeing rt.*
        try dev.sync();

        const sc: usize = MAX_CHUNK_SEQ;
        const c: usize = cfg.width;
        const fc: usize = cfg.mlp_fc;
        const hid: usize = cfg.mlp_hidden;

        const n_bounds = cfg.unetSkips() + 1;
        const bounds = try allocator.alloc(hal.DeviceBuf, n_bounds);
        for (0..n_bounds) |bi| bounds[bi] = try dev.alloc(sc * c * @sizeOf(f32));

        const n_splits: usize = @as(usize, batch_size) * @as(usize, cfg.heads) * ATTN_SPLITS;
        const single_arg_parts: usize = (@as(usize, cfg.vocab) + 63) / 64;
        const batch_arg_parts: usize = @as(usize, batch_size) * 64;
        const n_arg_parts: usize = @max(single_arg_parts, batch_arg_parts);
        const h_pinned_tok = try dev.allocPinned(@as(usize, batch_size) * 64 * @sizeOf(u32));
        errdefer dev.freePinned(h_pinned_tok);
        const kv_seq_pos = try allocator.alloc(u32, batch_size);
        errdefer allocator.free(kv_seq_pos);
        @memset(kv_seq_pos, 0);
        const ev0 = try dev.createEvent();
        errdefer dev.destroyEvent(ev0);
        const ev1 = try dev.createEvent();
        errdefer dev.destroyEvent(ev1);

        return .{
            .allocator = allocator,
            .dev = dev,
            .cfg = cfg,
            .batch_size = batch_size,
            .kv_seq_pos = kv_seq_pos,
            .k = kernels,
            .kv = kv,
            .wte = wte,
            .ln_f_w = ln_f_w,
            .ln_f_b = ln_f_b,
            .layers = layers,
            .res_scalars = res_scalars,
            .rope_cos = rope_cos,
            .rope_sin = rope_sin,
            .d_toks = try dev.alloc(sc * @sizeOf(u32)),
            .d_x = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_x0 = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_a = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_qkv = try dev.alloc(sc * (3 * c) * @sizeOf(f32)),
            .d_q = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_k = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_v_own = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_v1 = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_attn_y = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_o = try dev.alloc(sc * c * @sizeOf(f32)),
            .d_h = try dev.alloc(sc * fc * @sizeOf(f32)),
            .d_hc = try dev.alloc(sc * fc * @sizeOf(f32)),
            .d_swiglu = try dev.alloc(sc * hid * @sizeOf(f32)),
            .d_logits = try dev.alloc(@as(usize, batch_size) * @as(usize, cfg.vocab) * @sizeOf(f32)),
            .d_pos = try dev.alloc(@as(usize, batch_size) * @sizeOf(u32)),
            .d_attn_part_m = try dev.alloc(n_splits * @sizeOf(f32)),
            .d_attn_part_l = try dev.alloc(n_splits * @sizeOf(f32)),
            .d_attn_part_o = try dev.alloc(n_splits * cfg.head_dim * @sizeOf(f32)),
            .d_argmax_val = try dev.alloc(n_arg_parts * @sizeOf(f32)),
            .d_argmax_idx = try dev.alloc(n_arg_parts * @sizeOf(u32)),
            .h_pinned_tok = h_pinned_tok,
            .decode_ev = .{ ev0, ev1 },
            .bounds = bounds,
            .h_logits = try allocator.alloc(f32, cfg.vocab),
        };
    }

    pub fn deinit(self: *Vektor1Model) void {
        if (self.decode_graph_exec) |ge| self.dev.destroyGraphExec(ge);
        self.dev.destroyEvent(self.decode_ev[0]);
        self.dev.destroyEvent(self.decode_ev[1]);
        self.dev.freePinned(self.h_pinned_tok);
        self.allocator.free(self.kv_seq_pos);
        self.allocator.free(self.h_logits);
        for (self.bounds) |b| self.dev.free(b);
        self.allocator.free(self.bounds);
        self.dev.free(self.d_toks);
        self.dev.free(self.d_x);
        self.dev.free(self.d_x0);
        self.dev.free(self.d_a);
        self.dev.free(self.d_qkv);
        self.dev.free(self.d_q);
        self.dev.free(self.d_k);
        self.dev.free(self.d_v_own);
        self.dev.free(self.d_v1);
        self.dev.free(self.d_attn_y);
        self.dev.free(self.d_o);
        self.dev.free(self.d_h);
        self.dev.free(self.d_hc);
        self.dev.free(self.d_swiglu);
        self.dev.free(self.d_logits);
        self.dev.free(self.d_pos);
        self.dev.free(self.d_attn_part_m);
        self.dev.free(self.d_attn_part_l);
        self.dev.free(self.d_attn_part_o);
        self.dev.free(self.d_argmax_val);
        self.dev.free(self.d_argmax_idx);
        self.dev.free(self.rope_cos);
        self.dev.free(self.rope_sin);
        for (self.layers) |l| {
            self.dev.free(l.qkv_w);
            self.dev.free(l.attn_out_w);
            self.dev.free(l.fc_w);
            self.dev.free(l.proj_w);
            self.dev.free(l.ln1_w);
            self.dev.free(l.ln1_b);
            self.dev.free(l.ln2_w);
            self.dev.free(l.ln2_b);
            self.dev.free(l.qkv_b);
            self.dev.free(l.attn_out_b);
            self.dev.free(l.fc_b);
            self.dev.free(l.attn_gate_w);
            self.dev.free(l.canon_q);
            self.dev.free(l.canon_k);
            self.dev.free(l.canon_v);
            self.dev.free(l.canon_o);
            self.dev.free(l.canon_m);
        }
        self.allocator.free(self.layers);
        self.allocator.free(self.res_scalars);
        self.dev.free(self.ln_f_w);
        self.dev.free(self.ln_f_b);
        self.dev.free(self.wte);
        self.kv.deinit(self.dev);
        self.k.unload(self.dev);
    }

    pub fn reset(self: *Vektor1Model) !void {
        try self.kv.resetAsync(self.dev);
        @memset(self.kv_seq_pos, 0);
        try self.dev.memsetAsync(self.d_pos, 0, self.d_pos.bytes);
        try self.dev.sync();
    }

    pub fn reconfigureBatch(self: *Vektor1Model, new_batch: u32) !void {
        if (new_batch == 0 or new_batch > MAX_CHUNK_SEQ) return error.InvalidBatchSize;
        try self.dev.sync();
        if (self.decode_graph_exec) |ge| {
            self.dev.destroyGraphExec(ge);
            self.decode_graph_exec = null;
        }
        self.dev.freePinned(self.h_pinned_tok);
        self.allocator.free(self.kv_seq_pos);
        self.dev.free(self.d_logits);
        self.dev.free(self.d_pos);
        self.dev.free(self.d_attn_part_m);
        self.dev.free(self.d_attn_part_l);
        self.dev.free(self.d_attn_part_o);
        self.dev.free(self.d_argmax_val);
        self.dev.free(self.d_argmax_idx);
        const max_seq = self.kv.max_seq;
        self.kv.deinit(self.dev);

        self.batch_size = new_batch;
        self.kv = try kv_mod.KvState.initBatched(self.allocator, self.dev, &self.cfg, max_seq, new_batch);
        self.kv_seq_pos = try self.allocator.alloc(u32, new_batch);
        @memset(self.kv_seq_pos, 0);
        const n_splits: usize = @as(usize, new_batch) * @as(usize, self.cfg.heads) * ATTN_SPLITS;
        const single_arg_parts: usize = (@as(usize, self.cfg.vocab) + 63) / 64;
        const batch_arg_parts: usize = @as(usize, new_batch) * 64;
        const n_arg_parts: usize = @max(single_arg_parts, batch_arg_parts);
        self.h_pinned_tok = try self.dev.allocPinned(@as(usize, new_batch) * 64 * @sizeOf(u32));
        self.d_logits = try self.dev.alloc(@as(usize, new_batch) * @as(usize, self.cfg.vocab) * @sizeOf(f32));
        self.d_pos = try self.dev.alloc(@as(usize, new_batch) * @sizeOf(u32));
        self.d_attn_part_m = try self.dev.alloc(n_splits * @sizeOf(f32));
        self.d_attn_part_l = try self.dev.alloc(n_splits * @sizeOf(f32));
        self.d_attn_part_o = try self.dev.alloc(n_splits * self.cfg.head_dim * @sizeOf(f32));
        self.d_argmax_val = try self.dev.alloc(n_arg_parts * @sizeOf(f32));
        self.d_argmax_idx = try self.dev.alloc(n_arg_parts * @sizeOf(u32));
        try self.dev.memsetAsync(self.d_pos, 0, self.d_pos.bytes);
        try self.dev.sync();
    }

    fn copySlot0To(self: *Vektor1Model, target_slot: u32, seq_len: u32) !void {
        if (target_slot == 0 or target_slot >= self.batch_size) return;
        const b: usize = target_slot;
        const h: usize = self.cfg.heads;
        const d: usize = self.cfg.head_dim;
        for (self.kv.layers) |lk| {
            const active_slots: usize = if (lk.window == 0) @min(@as(usize, seq_len), lk.cap_slots) else @min(@as(usize, seq_len), lk.cap_slots);
            const kv_seq_bytes: usize = h * @as(usize, lk.cap_slots) * d * @sizeOf(f16);
            const head_stride: usize = @as(usize, lk.cap_slots) * d * @sizeOf(f16);
            const active_kv_bytes: usize = active_slots * d * @sizeOf(f16);
            for (0..h) |hi| {
                const off_src = hi * head_stride;
                const off_dst = b * kv_seq_bytes + off_src;
                try self.dev.dtodOffsetAsync(lk.k_cache, off_dst, lk.k_cache, off_src, active_kv_bytes);
                try self.dev.dtodOffsetAsync(lk.v_cache, off_dst, lk.v_cache, off_src, active_kv_bytes);
            }
            const kpos_seq_bytes: usize = @as(usize, lk.cap_slots) * @sizeOf(i32);
            try self.dev.dtodOffsetAsync(lk.kpos, b * kpos_seq_bytes, lk.kpos, 0, kpos_seq_bytes);

            inline for (.{ lk.canon_q, lk.canon_k, lk.canon_v, lk.canon_o, lk.canon_m }) |cb| {
                const per_seq = cb.bytes / self.batch_size;
                try self.dev.dtodOffsetAsync(cb, b * per_seq, cb, 0, per_seq);
            }
        }
    }

    pub fn cloneSeq0ToAll(self: *Vektor1Model, seq_len: u32) !void {
        self.kv_seq_pos[0] = seq_len;
        for (1..self.batch_size) |bi| {
            try self.copySlot0To(@intCast(bi), seq_len);
            self.kv_seq_pos[bi] = seq_len;
        }
        try self.dev.sync();
    }

    pub fn prefillSlot(self: *Vektor1Model, slot: u32, tokens: []const u32) !u32 {
        if (slot >= self.batch_size) return error.InvalidBatchSize;
        // Reset only sequence slot 0 before running chunked prefill into slot 0
        self.kv.pos = 0;
        for (self.kv.layers) |lk| {
            try self.dev.memsetAsync(lk.kpos, 0xFF, @as(usize, lk.cap_slots) * @sizeOf(i32));
            inline for (.{ lk.canon_q, lk.canon_k, lk.canon_v, lk.canon_o, lk.canon_m }) |cb| {
                try self.dev.memsetAsync(cb, 0, cb.bytes / self.batch_size);
            }
        }
        try self.dev.sync();
        const lg = try self.forward(tokens);
        const tok0 = argmaxLogits(lg);
        if (slot != 0) {
            try self.copySlot0To(slot, @intCast(tokens.len));
            try self.dev.sync();
        }
        self.kv_seq_pos[slot] = @intCast(tokens.len);
        return tok0;
    }

    fn launchLinear(
        self: *Vektor1Model,
        x_buf: hal.DeviceBuf,
        w_buf: hal.DeviceBuf,
        y_buf: hal.DeviceBuf,
        s_u32: u32,
        r_u32: u32,
        k_u32: u32,
    ) !void {
        var r_arg = r_u32;
        var k_arg = k_u32;
        if (s_u32 == 1) {
            var add_arg: u32 = 0;
            var x_p = x_buf.ptr;
            var w_p = w_buf.ptr;
            var y_p = y_buf.ptr;
            var p = [_]?*anyopaque{ @ptrCast(&x_p), @ptrCast(&w_p), @ptrCast(&y_p), @ptrCast(&r_arg), @ptrCast(&k_arg), @ptrCast(&add_arg) };
            try self.dev.launch(self.k.gemv_f16, (r_u32 + 7) / 8, 1, 256, &p);
        } else {
            var s_arg = s_u32;
            var x_p = x_buf.ptr;
            var w_p = w_buf.ptr;
            var y_p = y_buf.ptr;
            var p = [_]?*anyopaque{ @ptrCast(&x_p), @ptrCast(&w_p), @ptrCast(&y_p), @ptrCast(&s_arg), @ptrCast(&r_arg), @ptrCast(&k_arg) };
            try self.dev.launch(self.k.gemm_tiled_f16, (r_u32 + 63) / 64, (s_u32 + 63) / 64, 256, &p);
        }
    }

    fn runChunk(self: *Vektor1Model, tokens: []const u32, compute_logits: bool) !void {
        const s_u32: u32 = @intCast(tokens.len);
        const pos = self.kv.pos;
        if (pos + s_u32 > self.kv.max_seq) return error.ContextExceeded;

        try self.dev.htodAsync(self.d_toks, std.mem.sliceAsBytes(tokens));

        var c_u32 = self.cfg.width;
        var s_arg = s_u32;
        var pos_arg = pos;
        const h_u32 = self.cfg.heads;
        const fc_u32 = self.cfg.mlp_fc;
        const hid_u32 = self.cfg.mlp_hidden;
        const L = self.cfg.layers;
        const K_skips = self.cfg.unetSkips();

        // 1. Embedding lookup
        {
            var p = [_]?*anyopaque{ @ptrCast(&self.wte.ptr), @ptrCast(&self.d_toks.ptr), @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_x0.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32) };
            try self.dev.launch(self.k.embed_f16, (c_u32 + 255) / 256, s_u32, 256, &p);
        }

        const n_sc: u32 = s_u32 * c_u32;
        const zero_u32: u32 = 0;
        const one_u32: u32 = 1;
        const qk_scale: f32 = self.cfg.attn_scale * @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));

        for (0..L) |li| {
            const e: u32 = @intCast(li);
            const lw = &self.layers[li];
            const lk = &self.kv.layers[li];

            // Residual mix + U-Net boundary capture
            {
                const a_val: f32 = self.res_scalars[e];
                const b_val: f32 = self.res_scalars[L + e];
                const u_idx = self.cfg.unetInto(e);
                const g_val: f32 = if (u_idx) |uk| self.res_scalars[2 * L + uk] else 0.0;
                const has_skip: u32 = if (u_idx != null) 1 else 0;
                const do_save: u32 = if (e <= K_skips) 1 else 0;
                var skip_ptr: ?*anyopaque = if (u_idx) |uk| self.bounds[uk + 1].ptr else self.d_x.ptr;
                var save_ptr: ?*anyopaque = if (e <= K_skips) self.bounds[e].ptr else self.d_x.ptr;
                var a_arg = a_val;
                var b_arg = b_val;
                var g_arg = g_val;
                var hs_arg = has_skip;
                var ds_arg = do_save;
                var n_arg = n_sc;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_x0.ptr), @ptrCast(&skip_ptr), @ptrCast(&save_ptr), @ptrCast(&a_arg), @ptrCast(&b_arg), @ptrCast(&g_arg), @ptrCast(&hs_arg), @ptrCast(&ds_arg), @ptrCast(&n_arg) };
                try self.dev.launch(self.k.residual_mix, (n_sc + 255) / 256, 1, 256, &p);
            }

            // ln1
            {
                var eps = self.cfg.ln_eps;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&lw.ln1_w.ptr), @ptrCast(&lw.ln1_b.ptr), @ptrCast(&self.d_a.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&eps) };
                try self.dev.launch(self.k.layernorm, s_u32, 1, 64, &p);
            }

            // QKV projection
            const v_rows: u32 = if (self.cfg.has_skipv1 and e >= 1) c_u32 / 2 else c_u32;
            const qkv_rows: u32 = 2 * c_u32 + v_rows;
            try self.launchLinear(self.d_a, lw.qkv_w, self.d_qkv, s_u32, qkv_rows, c_u32);

            // Parallel Canon Q + K + V + qkv bias in a single launch
            {
                var vr_arg = v_rows;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_qkv.ptr), @ptrCast(&lw.canon_q.ptr), @ptrCast(&lw.canon_k.ptr), @ptrCast(&lw.canon_v.ptr), @ptrCast(&lw.qkv_b.ptr),
                    @ptrCast(&lk.canon_q.ptr), @ptrCast(&lk.canon_k.ptr), @ptrCast(&lk.canon_v.ptr),
                    @ptrCast(&self.d_q.ptr), @ptrCast(&self.d_k.ptr), @ptrCast(&self.d_v_own.ptr),
                    @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&vr_arg),
                };
                try self.dev.launch(self.k.canon4_qkv_prefill, (qkv_rows + 255) / 256, 1, 256, &p);
            }

            // QK-norm + RoPE + Value residual + SkipV1 + KV cache write
            {
                var e_arg = e;
                var h_arg = h_u32;
                var cap_arg = lk.cap_slots;
                var win_arg = lk.window;
                var qks_arg = qk_scale;
                var qke_arg = self.cfg.qk_norm_eps;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_q.ptr), @ptrCast(&self.d_k.ptr), @ptrCast(&self.d_v_own.ptr), @ptrCast(&self.d_v1.ptr),
                    @ptrCast(&self.rope_cos.ptr), @ptrCast(&self.rope_sin.ptr), @ptrCast(&lk.k_cache.ptr), @ptrCast(&lk.v_cache.ptr), @ptrCast(&lk.kpos.ptr),
                    @ptrCast(&s_arg), @ptrCast(&pos_arg), @ptrCast(&e_arg), @ptrCast(&h_arg), @ptrCast(&cap_arg), @ptrCast(&win_arg), @ptrCast(&qks_arg), @ptrCast(&qke_arg),
                };
                try self.dev.launch(self.k.qkv_post_kv, h_u32, s_u32, 64, &p);
            }

            // FlashAttention-2 + SWA + AttnGate (FP16 KV)
            {
                const next_pos = pos + s_u32;
                var active_slots: u32 = if (lk.window == 0) next_pos else @min(next_pos, lk.cap_slots);
                var h_arg = h_u32;
                var cap_arg = lk.cap_slots;
                var win_arg = lk.window;
                var inv_arg = inv_sqrt_d;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_q.ptr), @ptrCast(&lk.k_cache.ptr), @ptrCast(&lk.v_cache.ptr), @ptrCast(&lk.kpos.ptr),
                    @ptrCast(&self.d_a.ptr), @ptrCast(&lw.attn_gate_w.ptr), @ptrCast(&self.d_attn_y.ptr),
                    @ptrCast(&s_arg), @ptrCast(&pos_arg), @ptrCast(&h_arg), @ptrCast(&cap_arg), @ptrCast(&active_slots), @ptrCast(&win_arg), @ptrCast(&inv_arg),
                };
                try self.dev.launch(self.k.fa2_prefill_swa_gate, h_u32, (s_u32 + 7) / 8, 256, &p);
            }

            // attn_out GEMM + Canon_o + attn_out.b + residual add
            try self.launchLinear(self.d_attn_y, lw.attn_out_w, self.d_o, s_u32, c_u32, c_u32);
            {
                var str = c_u32;
                var off = zero_u32;
                var hb = one_u32;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_o.ptr), @ptrCast(&lw.canon_o.ptr), @ptrCast(&lw.attn_out_b.ptr), @ptrCast(&lk.canon_o.ptr), @ptrCast(&self.d_a.ptr),
                    @ptrCast(&s_arg), @ptrCast(&str), @ptrCast(&off), @ptrCast(&str), @ptrCast(&off), @ptrCast(&str), @ptrCast(&hb), @ptrCast(&off),
                };
                try self.dev.launch(self.k.canon4_bias, (c_u32 + 255) / 256, 1, 256, &p);
            }
            {
                var hb = zero_u32;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_a.ptr), @ptrCast(&lw.attn_out_b.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&hb) };
                try self.dev.launch(self.k.residual_add, (c_u32 + 255) / 256, s_u32, 256, &p);
            }

            // ln2 + fc GEMM + Canon_m + fc.b + SwiGLU + proj GEMM + residual add
            {
                var eps = self.cfg.ln_eps;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&lw.ln2_w.ptr), @ptrCast(&lw.ln2_b.ptr), @ptrCast(&self.d_a.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&eps) };
                try self.dev.launch(self.k.layernorm, s_u32, 1, 64, &p);
            }
            try self.launchLinear(self.d_a, lw.fc_w, self.d_h, s_u32, fc_u32, c_u32);
            {
                var str = fc_u32;
                var off = zero_u32;
                var hb = one_u32;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_h.ptr), @ptrCast(&lw.canon_m.ptr), @ptrCast(&lw.fc_b.ptr), @ptrCast(&lk.canon_m.ptr), @ptrCast(&self.d_hc.ptr),
                    @ptrCast(&s_arg), @ptrCast(&str), @ptrCast(&off), @ptrCast(&str), @ptrCast(&off), @ptrCast(&str), @ptrCast(&hb), @ptrCast(&off),
                };
                try self.dev.launch(self.k.canon4_bias, (fc_u32 + 255) / 256, 1, 256, &p);
            }
            {
                var h_arg = hid_u32;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_hc.ptr), @ptrCast(&self.d_swiglu.ptr), @ptrCast(&s_arg), @ptrCast(&h_arg) };
                try self.dev.launch(self.k.swiglu, (hid_u32 + 255) / 256, s_u32, 256, &p);
            }
            try self.launchLinear(self.d_swiglu, lw.proj_w, self.d_o, s_u32, c_u32, hid_u32);
            {
                var hb = zero_u32;
                var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_o.ptr), @ptrCast(&lw.fc_b.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&hb) };
                try self.dev.launch(self.k.residual_add, (c_u32 + 255) / 256, s_u32, 256, &p);
            }
        }

        self.kv.pos = pos + s_u32;
        if (!compute_logits) return;

        // Final LayerNorm + softcapped LM head on the last token row
        {
            var eps = self.cfg.ln_eps;
            var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&self.ln_f_w.ptr), @ptrCast(&self.ln_f_b.ptr), @ptrCast(&self.d_a.ptr), @ptrCast(&s_arg), @ptrCast(&c_u32), @ptrCast(&eps) };
            try self.dev.launch(self.k.layernorm, s_u32, 1, 64, &p);
        }
        {
            const last_off_bytes: usize = @as(usize, s_u32 - 1) * c_u32 * @sizeOf(f32);
            var z_last: ?*anyopaque = @ptrFromInt(@intFromPtr(self.d_a.ptr.?) + last_off_bytes);
            var v_u32 = self.cfg.vocab;
            var sc_val = self.cfg.softcap;
            var p = [_]?*anyopaque{ @ptrCast(&z_last), @ptrCast(&self.wte.ptr), @ptrCast(&self.d_logits.ptr), @ptrCast(&v_u32), @ptrCast(&c_u32), @ptrCast(&sc_val) };
            try self.dev.launch(self.k.lm_head_softcap, (v_u32 + 7) / 8, 1, 256, &p);
        }
        try self.dev.dtoh(std.mem.sliceAsBytes(self.h_logits), self.d_logits);
    }

    pub fn forward(self: *Vektor1Model, tokens: []const u32) ![]const f32 {
        if (tokens.len == 0) return error.EmptyTokens;
        var off: usize = 0;
        while (off < tokens.len) {
            const end = @min(tokens.len, off + MAX_CHUNK_SEQ);
            try self.runChunk(tokens[off..end], end == tokens.len);
            off = end;
        }
        return self.h_logits;
    }

    fn launchLinearDecode(
        self: *Vektor1Model,
        x_buf: hal.DeviceBuf,
        w_buf: hal.DeviceBuf,
        y_buf: hal.DeviceBuf,
        r_u32: u32,
        k_u32: u32,
        add_to_y: u32,
    ) !void {
        const B = self.batch_size;
        var b_arg = B;
        var r_arg = r_u32;
        var k_arg = k_u32;
        var add_arg = add_to_y;
        var x_p = x_buf.ptr;
        var w_p = w_buf.ptr;
        var y_p = y_buf.ptr;
        if (B == 1) {
            var p = [_]?*anyopaque{ @ptrCast(&x_p), @ptrCast(&w_p), @ptrCast(&y_p), @ptrCast(&r_arg), @ptrCast(&k_arg), @ptrCast(&add_arg) };
            try self.dev.launch(self.k.gemv_f16, (r_u32 + 7) / 8, 1, 256, &p);
        } else if (B <= 32 or add_to_y != 0) {
            var p = [_]?*anyopaque{ @ptrCast(&x_p), @ptrCast(&w_p), @ptrCast(&y_p), @ptrCast(&b_arg), @ptrCast(&r_arg), @ptrCast(&k_arg), @ptrCast(&add_arg) };
            try self.dev.launch(self.k.gemm_smallm_f16, (r_u32 + 31) / 32, (B + 31) / 32, 256, &p);
        } else {
            var p = [_]?*anyopaque{ @ptrCast(&x_p), @ptrCast(&w_p), @ptrCast(&y_p), @ptrCast(&b_arg), @ptrCast(&r_arg), @ptrCast(&k_arg) };
            try self.dev.launch(self.k.gemm_tiled_f16, (r_u32 + 63) / 64, (B + 63) / 64, 256, &p);
        }
    }

    fn launchDecodeStepFused(self: *Vektor1Model) !void {
        const B = self.batch_size;
        var b_arg = B;
        var c_u32 = self.cfg.width;
        const h_u32 = self.cfg.heads;
        const fc_u32 = self.cfg.mlp_fc;
        const hid_u32 = self.cfg.mlp_hidden;
        const L = self.cfg.layers;
        const K_skips = self.cfg.unetSkips();
        const qk_scale: f32 = self.cfg.attn_scale * @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));

        // 1. Embedding lookup for d_toks[0..B-1]
        {
            var p = [_]?*anyopaque{ @ptrCast(&self.wte.ptr), @ptrCast(&self.d_toks.ptr), @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_x0.ptr), @ptrCast(&b_arg), @ptrCast(&c_u32) };
            try self.dev.launch(self.k.embed_f16, (c_u32 + 255) / 256, B, 256, &p);
        }

        for (0..L) |li| {
            const e: u32 = @intCast(li);
            const lw = &self.layers[li];
            const lk = &self.kv.layers[li];

            // Fused residual_mix + boundary capture + ln1 (B rows)
            {
                const a_val: f32 = self.res_scalars[e];
                const b_val: f32 = self.res_scalars[L + e];
                const u_idx = self.cfg.unetInto(e);
                const g_val: f32 = if (u_idx) |uk| self.res_scalars[2 * L + uk] else 0.0;
                const has_skip: u32 = if (u_idx != null) 1 else 0;
                const do_save: u32 = if (e <= K_skips) 1 else 0;
                var skip_ptr: ?*anyopaque = if (u_idx) |uk| self.bounds[uk + 1].ptr else self.d_x.ptr;
                var save_ptr: ?*anyopaque = if (e <= K_skips) self.bounds[e].ptr else self.d_x.ptr;
                var a_arg = a_val;
                var b_arg2 = b_val;
                var g_arg = g_val;
                var hs_arg = has_skip;
                var ds_arg = do_save;
                var eps = self.cfg.ln_eps;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_x.ptr), @ptrCast(&self.d_x0.ptr), @ptrCast(&skip_ptr), @ptrCast(&save_ptr),
                    @ptrCast(&lw.ln1_w.ptr), @ptrCast(&lw.ln1_b.ptr), @ptrCast(&self.d_a.ptr),
                    @ptrCast(&a_arg), @ptrCast(&b_arg2), @ptrCast(&g_arg), @ptrCast(&hs_arg), @ptrCast(&ds_arg),
                    @ptrCast(&c_u32), @ptrCast(&eps),
                };
                try self.dev.launch(self.k.resmix_ln, B, 1, 64, &p);
            }

            // QKV linear (GEMV @ B=1, tiled GEMM @ B>1)
            const v_rows: u32 = if (self.cfg.has_skipv1 and e >= 1) c_u32 / 2 else c_u32;
            const qkv_rows: u32 = 2 * c_u32 + v_rows;
            try self.launchLinearDecode(self.d_a, lw.qkv_w, self.d_qkv, qkv_rows, c_u32, 0);

            // Fused Canon4(Q,K,V) + QKV bias + QK-Norm + YaRN RoPE + SkipV1 + FP16 KV write
            {
                var e_arg = e;
                var h_arg = h_u32;
                var cap_arg = lk.cap_slots;
                var win_arg = lk.window;
                var qks_arg = qk_scale;
                var qke_arg = self.cfg.qk_norm_eps;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_qkv.ptr), @ptrCast(&lw.canon_q.ptr), @ptrCast(&lw.canon_k.ptr), @ptrCast(&lw.canon_v.ptr), @ptrCast(&lw.qkv_b.ptr),
                    @ptrCast(&lk.canon_q.ptr), @ptrCast(&lk.canon_k.ptr), @ptrCast(&lk.canon_v.ptr), @ptrCast(&self.d_v1.ptr),
                    @ptrCast(&self.rope_cos.ptr), @ptrCast(&self.rope_sin.ptr), @ptrCast(&self.d_q.ptr),
                    @ptrCast(&lk.k_cache.ptr), @ptrCast(&lk.v_cache.ptr), @ptrCast(&lk.kpos.ptr), @ptrCast(&self.d_pos.ptr),
                    @ptrCast(&e_arg), @ptrCast(&h_arg), @ptrCast(&cap_arg), @ptrCast(&win_arg), @ptrCast(&qks_arg), @ptrCast(&qke_arg),
                };
                try self.dev.launch(self.k.canon_qkv_post_kv_decode, h_u32, B, 64, &p);
            }

            // Split-KV FlashDecoding (16 splits/head x B) + Reduce & AttnGate
            {
                var h_arg = h_u32;
                var cap_arg = lk.cap_slots;
                var win_arg = lk.window;
                var inv_arg = inv_sqrt_d;
                var p1 = [_]?*anyopaque{
                    @ptrCast(&self.d_q.ptr), @ptrCast(&lk.k_cache.ptr), @ptrCast(&lk.v_cache.ptr), @ptrCast(&lk.kpos.ptr), @ptrCast(&self.d_pos.ptr),
                    @ptrCast(&self.d_attn_part_m.ptr), @ptrCast(&self.d_attn_part_l.ptr), @ptrCast(&self.d_attn_part_o.ptr),
                    @ptrCast(&h_arg), @ptrCast(&cap_arg), @ptrCast(&win_arg), @ptrCast(&inv_arg),
                };
                try self.dev.launch3D(self.k.attn_decode_splitk, h_u32, ATTN_SPLITS, B, 64, &p1);

                var p2 = [_]?*anyopaque{
                    @ptrCast(&self.d_attn_part_m.ptr), @ptrCast(&self.d_attn_part_l.ptr), @ptrCast(&self.d_attn_part_o.ptr),
                    @ptrCast(&self.d_a.ptr), @ptrCast(&lw.attn_gate_w.ptr), @ptrCast(&self.d_attn_y.ptr), @ptrCast(&h_arg),
                };
                try self.dev.launch(self.k.attn_decode_reduce_gate, h_u32, B, 64, &p2);
            }

            // attn_out linear -> Fused Canon_o + residual_add + ln2
            try self.launchLinearDecode(self.d_attn_y, lw.attn_out_w, self.d_o, c_u32, c_u32, 0);
            {
                var eps = self.cfg.ln_eps;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_o.ptr), @ptrCast(&lw.canon_o.ptr), @ptrCast(&lw.attn_out_b.ptr), @ptrCast(&lk.canon_o.ptr),
                    @ptrCast(&self.d_x.ptr), @ptrCast(&lw.ln2_w.ptr), @ptrCast(&lw.ln2_b.ptr), @ptrCast(&self.d_a.ptr),
                    @ptrCast(&c_u32), @ptrCast(&eps),
                };
                try self.dev.launch(self.k.canon_resadd_ln, B, 1, 64, &p);
            }

            // fc linear -> Fused Canon_m + SwiGLU -> proj linear (accumulated directly into d_x)
            try self.launchLinearDecode(self.d_a, lw.fc_w, self.d_h, fc_u32, c_u32, 0);
            {
                var h_arg = hid_u32;
                var p = [_]?*anyopaque{
                    @ptrCast(&self.d_h.ptr), @ptrCast(&lw.canon_m.ptr), @ptrCast(&lw.fc_b.ptr), @ptrCast(&lk.canon_m.ptr),
                    @ptrCast(&self.d_swiglu.ptr), @ptrCast(&h_arg),
                };
                try self.dev.launch(self.k.canon_swiglu, (hid_u32 + 255) / 256, B, 256, &p);
            }
            try self.launchLinearDecode(self.d_swiglu, lw.proj_w, self.d_x, c_u32, hid_u32, 1);
        }

        // Final LayerNorm + 2-stage GPU Argmax
        {
            var eps = self.cfg.ln_eps;
            var p = [_]?*anyopaque{ @ptrCast(&self.d_x.ptr), @ptrCast(&self.ln_f_w.ptr), @ptrCast(&self.ln_f_b.ptr), @ptrCast(&self.d_a.ptr), @ptrCast(&b_arg), @ptrCast(&c_u32), @ptrCast(&eps) };
            try self.dev.launch(self.k.layernorm, B, 1, 64, &p);
        }
        var v_u32 = self.cfg.vocab;
        if (B == 1) {
            var n_parts: u32 = (v_u32 + 63) / 64;
            var p1 = [_]?*anyopaque{ @ptrCast(&self.d_a.ptr), @ptrCast(&self.wte.ptr), @ptrCast(&self.d_argmax_val.ptr), @ptrCast(&self.d_argmax_idx.ptr), @ptrCast(&v_u32), @ptrCast(&c_u32) };
            try self.dev.launch(self.k.lm_head_argmax_stage1, n_parts, 1, 256, &p1);

            var p2 = [_]?*anyopaque{ @ptrCast(&self.d_argmax_val.ptr), @ptrCast(&self.d_argmax_idx.ptr), @ptrCast(&n_parts), @ptrCast(&self.d_toks.ptr), @ptrCast(&self.d_pos.ptr), @ptrCast(&self.h_pinned_tok.dev_ptr) };
            try self.dev.launch(self.k.argmax_stage2, 1, 1, 256, &p2);
        } else {
            try self.launchLinearDecode(self.d_a, self.wte, self.d_logits, v_u32, c_u32, 0);
            var n_parts: u32 = 64;
            var p1 = [_]?*anyopaque{ @ptrCast(&self.d_logits.ptr), @ptrCast(&self.d_argmax_val.ptr), @ptrCast(&self.d_argmax_idx.ptr), @ptrCast(&v_u32), @ptrCast(&n_parts) };
            try self.dev.launch(self.k.argmax_rows_stage1, n_parts, B, 256, &p1);

            var p2 = [_]?*anyopaque{ @ptrCast(&self.d_argmax_val.ptr), @ptrCast(&self.d_argmax_idx.ptr), @ptrCast(&n_parts), @ptrCast(&self.d_toks.ptr), @ptrCast(&self.d_pos.ptr), @ptrCast(&self.h_pinned_tok.dev_ptr), @ptrCast(&b_arg) };
            try self.dev.launch(self.k.argmax_rows_stage2, B, 1, 64, &p2);
        }
    }

    pub fn forwardNoLogits(self: *Vektor1Model, tokens: []const u32) !void {
        if (tokens.len == 0) return error.EmptyTokens;
        var off: usize = 0;
        while (off < tokens.len) {
            const end = @min(tokens.len, off + MAX_CHUNK_SEQ);
            try self.runChunk(tokens[off..end], false);
            off = end;
        }
    }

    pub fn prepareGreedyDecode(self: *Vektor1Model, first_tok: u32, use_graph: bool) !void {
        var tok_v = first_tok;
        var pos_v = self.kv.pos;
        try self.dev.htodAsync(self.d_toks, std.mem.asBytes(&tok_v));
        try self.dev.htodAsync(self.d_pos, std.mem.asBytes(&pos_v));
        if (use_graph and self.decode_graph_exec == null) {
            try self.dev.sync();
            try self.dev.beginCapture();
            errdefer {
                if (self.dev.endCapture()) |g| self.dev.destroyGraph(g) else |_| {}
            }
            try self.launchDecodeStepFused();
            const g = try self.dev.endCapture();
            defer self.dev.destroyGraph(g);
            self.decode_graph_exec = try self.dev.instantiateGraph(g);
        }
    }

    fn launchOneDecodeStep(self: *Vektor1Model, use_graph: bool) !void {
        if (use_graph and self.decode_graph_exec != null) {
            try self.dev.launchGraph(self.decode_graph_exec.?);
        } else {
            try self.launchDecodeStepFused();
        }
    }

    pub fn decodeNextGreedy(self: *Vektor1Model, use_graph: bool) !u32 {
        if (self.kv.pos + 1 > self.kv.max_seq) return error.ContextExceeded;
        const step_pos = self.kv.pos;
        try self.launchOneDecodeStep(use_graph);
        try self.dev.sync();
        const ring: [*]const u32 = @ptrCast(@alignCast(self.h_pinned_tok.host_ptr.?));
        const nxt_tok = @atomicLoad(u32, &ring[step_pos & 63], .acquire);
        self.kv.pos = step_pos + 1;
        return nxt_tok;
    }

    /// Pipelined 1-step-lookahead greedy decode using double-buffered hipEvents +
    /// 64-slot pinned host ring buffer so GPU step N+1 starts before CPU handles step N.
    /// Note: on early stop token, up to 1 speculative step executes on stream before drain.
    pub fn decodeGreedyPipelined(
        self: *Vektor1Model,
        n_steps: usize,
        stop_eot: u32,
        stop_end: u32,
        use_graph: bool,
        pipeline: bool,
        ctx: anytype,
        comptime on_tok: ?fn (@TypeOf(ctx), u32) anyerror!void,
    ) !void {
        if (n_steps == 0) return;
        if (!pipeline) {
            for (0..n_steps) |_| {
                const tok = try self.decodeNextGreedy(use_graph);
                if (on_tok) |cb| try cb(ctx, tok);
                if (tok == stop_eot or tok == stop_end) break;
            }
            return;
        }

        const ring: [*]const u32 = @ptrCast(@alignCast(self.h_pinned_tok.host_ptr.?));
        if (self.kv.pos + 1 > self.kv.max_seq) return error.ContextExceeded;
        try self.launchOneDecodeStep(use_graph);
        try self.dev.recordEvent(self.decode_ev[0]);

        var step: usize = 0;
        while (step < n_steps) : (step += 1) {
            const step_pos = self.kv.pos;
            var inflight_next = false;
            if (step + 1 < n_steps and step_pos + 2 <= self.kv.max_seq) {
                try self.launchOneDecodeStep(use_graph);
                try self.dev.recordEvent(self.decode_ev[(step + 1) & 1]);
                inflight_next = true;
            }
            try self.dev.syncEvent(self.decode_ev[step & 1]);
            const tok = @atomicLoad(u32, &ring[step_pos & 63], .acquire);
            self.kv.pos = step_pos + 1;
            if (on_tok) |cb| cb(ctx, tok) catch |err| {
                if (inflight_next) self.dev.syncEvent(self.decode_ev[(step + 1) & 1]) catch {};
                return err;
            };
            if (tok == stop_eot or tok == stop_end) {
                if (inflight_next) try self.dev.syncEvent(self.decode_ev[(step + 1) & 1]);
                break;
            }
        }
    }

    pub fn prepareBatchedDecode(
        self: *Vektor1Model,
        first_toks: []const u32,
        start_positions: []const u32,
        use_graph: bool,
    ) !void {
        if (first_toks.len != self.batch_size or start_positions.len != self.batch_size) return error.InvalidBatchSize;
        @memcpy(self.kv_seq_pos, start_positions);
        try self.dev.htodAsync(self.d_toks, std.mem.sliceAsBytes(first_toks));
        try self.dev.htodAsync(self.d_pos, std.mem.sliceAsBytes(start_positions));
        if (use_graph and self.decode_graph_exec == null) {
            try self.dev.sync();
            try self.dev.beginCapture();
            errdefer {
                if (self.dev.endCapture()) |g| self.dev.destroyGraph(g) else |_| {}
            }
            try self.launchDecodeStepFused();
            const g = try self.dev.endCapture();
            defer self.dev.destroyGraph(g);
            self.decode_graph_exec = try self.dev.instantiateGraph(g);
        }
    }

    pub fn decodeBatchedPipelined(
        self: *Vektor1Model,
        n_steps: usize,
        use_graph: bool,
        pipeline: bool,
        out_toks_opt: ?[]u32, // if non-null, must have length == n_steps * batch_size
    ) !void {
        if (n_steps == 0) return;
        const B: usize = self.batch_size;
        const ring: [*]const u32 = @ptrCast(@alignCast(self.h_pinned_tok.host_ptr.?));
        for (self.kv_seq_pos) |p| {
            if (p + n_steps > self.kv.max_seq) return error.ContextExceeded;
        }

        if (!pipeline) {
            for (0..n_steps) |step| {
                try self.launchOneDecodeStep(use_graph);
                try self.dev.sync();
                for (0..B) |b| {
                    const sp = self.kv_seq_pos[b];
                    const tok = @atomicLoad(u32, &ring[(sp & 63) * B + b], .acquire);
                    self.kv_seq_pos[b] = sp + 1;
                    if (out_toks_opt) |out| out[step * B + b] = tok;
                }
            }
            if (B == 1) self.kv.pos = self.kv_seq_pos[0];
            return;
        }

        try self.launchOneDecodeStep(use_graph);
        try self.dev.recordEvent(self.decode_ev[0]);

        var step: usize = 0;
        while (step < n_steps) : (step += 1) {
            if (step + 1 < n_steps) {
                try self.launchOneDecodeStep(use_graph);
                try self.dev.recordEvent(self.decode_ev[(step + 1) & 1]);
            }
            try self.dev.syncEvent(self.decode_ev[step & 1]);
            for (0..B) |b| {
                const sp = self.kv_seq_pos[b];
                const tok = @atomicLoad(u32, &ring[(sp & 63) * B + b], .acquire);
                self.kv_seq_pos[b] = sp + 1;
                if (out_toks_opt) |out| out[step * B + b] = tok;
            }
        }
        if (B == 1) self.kv.pos = self.kv_seq_pos[0];
    }

    pub fn argmaxLogits(logits: []const f32) u32 {
        var best_i: usize = 0;
        var best_v: f32 = logits[0];
        for (logits[1..], 1..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }
};
