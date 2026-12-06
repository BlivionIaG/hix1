const std = @import("std");
const Hip = @import("hal/hip_thin.zig");
const DeviceHal = @import("hal/device.zig");
const TokMod = @import("tokenizer/tokenizer.zig");
const HfTok = @import("loader/hf_tokenizer.zig");
const ModelMod = @import("model/vektor1.zig");
const KvMod = @import("mem/kv_cache.zig");
const PrefixCache = @import("mem/prefix_cache.zig");
const Qwen4Pack = @import("model/qwen4/pack.zig");
const Qwen4Runner = @import("model/qwen4/runner.zig");
const Qwen4Verify = @import("model/qwen4/verify.zig");
const util = @import("util");

const HSACO_BYTES = @embedFile("vektor1_gfx900_hsaco");

const ArchChoice = enum { auto, vektor1, qwen4 };

fn fileExistsAbsOrRel(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = allocator.dupeSentinel(u8, path, 0) catch return false;
    defer allocator.free(z);
    const fd = util.os.openReadOnly(z.ptr) catch return false;
    util.os.close(fd);
    return true;
}

fn resolveHsacoDir(allocator: std.mem.Allocator, io: std.Io, opt: ?[]const u8) ![]const u8 {
    if (opt) |d| return allocator.dupe(u8, d);
    if (std.c.getenv("HIX1_HSACO_DIR")) |env_p| {
        const s = std.mem.span(env_p);
        if (s.len > 0) return allocator.dupe(u8, s);
    }
    if (fileExistsAbsOrRel(allocator, "zig-out/hsaco/hi2_v5_gfx900.hsaco")) {
        return allocator.dupe(u8, "zig-out/hsaco");
    }
    var exe_buf: [4096]u8 = undefined;
    if (std.process.executableDirPath(io, &exe_buf)) |exe_len| {
        const exe_dir = exe_buf[0..exe_len];
        const cand = try std.fmt.allocPrint(allocator, "{s}/../hsaco", .{exe_dir});
        const probe = try std.fmt.allocPrint(allocator, "{s}/hi2_v5_gfx900.hsaco", .{cand});
        defer allocator.free(probe);
        if (fileExistsAbsOrRel(allocator, probe)) return cand;
        allocator.free(cand);
    } else |_| {}
    return allocator.dupe(u8, "zig-out/hsaco");
}

fn detectModelArch(allocator: std.mem.Allocator, choice: ArchChoice, model_path: []const u8) ArchChoice {
    if (choice != .auto) return choice;
    if (std.mem.endsWith(u8, model_path, ".hix2pack")) return .qwen4;
    const cfg_path = std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{model_path}, 0) catch return .vektor1;
    defer allocator.free(cfg_path);
    const fd = util.os.openReadOnly(cfg_path.ptr) catch return .vektor1;
    defer util.os.close(fd);
    var buf: [32768]u8 = undefined;
    const n = util.os.readUpTo(fd, &buf) catch 0;
    const head = buf[0..n];
    if (std.mem.indexOf(u8, head, "qwen4") != null or std.mem.indexOf(u8, head, "Qwen4") != null) {
        return .qwen4;
    }
    return .vektor1;
}

const MoeCalSummary = struct {
    total_toks: usize,
    prof_ms: f64,
    prewarmed: usize,
    cov64_pct: f64,
    cov96_pct: f64,
    w_min: f32,
    w_max: f32,
    slot_min: usize,
    slot_max: usize,
};

fn runMoeCalibration(
    allocator: std.mem.Allocator,
    eng: *Qwen4Runner.Qwen4Engine,
    bpe_tok_opt: ?HfTok.BpeTokenizer,
    fallback_prompt_ids: []const u32,
    profile_file_opt: ?[]const u8,
) !MoeCalSummary {
    const cal_passages = [_][]const u8{
        // Systems & GPU compute
        "Explain how AMD Vega 56 (gfx900) Wave64 kernels avoid private scratch register spilling, how HBM2 bandwidth saturates with 128-bit coalesced loads, and how asynchronous H2D DMA queues hide MoE expert paging latency across transformer layers.",
        // Code & algorithms
        "Write a Zig 0.17.0 lock-free ring buffer and SLRU page cache supporting atomic checkpoint persistence, FNV-1a checksum validation, entropy-weighted knapsack partitioning, and non-blocking prefetch queues over POSIX file descriptors.",
        // Mathematics & formal reasoning
        "Let X be a discrete random variable over 256 MoE experts with Zipf-like routing frequencies. Derive the Shannon entropy H(X), effective support exp(H(X)), and prove why KL distillation against a cold-tier penalty concentrates mass onto GPU-resident experts.",
        // General technical synthesis
        "Compare speculative execution, prefix radix trees, paged KV caches with host swap, and continual EWMA online expert placement in mixed-domain chat, summarization, debugging, and code generation workloads.",
    };
    var owned_file_text: ?[]u8 = null;
    defer if (owned_file_text) |ft| allocator.free(ft);
    if (profile_file_opt) |pf_path| {
        const p_z = try allocator.dupeSentinel(u8, pf_path, 0);
        defer allocator.free(p_z);
        const fd = try util.os.openReadOnly(p_z);
        defer util.os.close(fd);
        const fsz = try util.os.fileSize(fd);
        const read_sz = @min(fsz, @as(usize, 262144));
        const buf = try allocator.alloc(u8, read_sz);
        try util.os.readExactFd(fd, buf);
        owned_file_text = buf;
    }

    const sl_p = &eng.slots[0];
    const t_prof0 = nowNs();
    var total_cal_toks: usize = 0;

    if (owned_file_text) |ft| {
        if (bpe_tok_opt) |t| {
            var t_mut = t;
            const tids = try t_mut.encode(allocator, ft, true);
            defer allocator.free(tids);
            const win = @min(tids.len, @as(usize, eng.cfg.max_seq_len) -| 16);
            try eng.zeroSlotState(sl_p);
            sl_p.history.clearRetainingCapacity();
            try sl_p.history.appendSlice(allocator, tids[0..win]);
            var pos: usize = 0;
            while (pos < win) {
                const take = @min(@as(usize, eng.cfg.max_chunk), win - pos);
                const is_last = (pos + take == win);
                const nt = try eng.forwardChunk(sl_p, tids[pos..][0..take], @intCast(pos), is_last, .{});
                pos += take;
                total_cal_toks += take;
                if (is_last) {
                    try sl_p.history.append(allocator, nt);
                    var dec_pos: u32 = @intCast(win);
                    var cur_t = nt;
                    for (0..16) |_| {
                        if (dec_pos + 1 >= eng.cfg.max_seq_len) break;
                        cur_t = try eng.forwardChunk(sl_p, sl_p.history.items[sl_p.history.items.len - 1 ..], dec_pos, true, .{});
                        try sl_p.history.append(allocator, cur_t);
                        dec_pos += 1;
                        total_cal_toks += 1;
                    }
                }
            }
        }
    } else {
        for (cal_passages) |text| {
            const tids = if (bpe_tok_opt) |t| blk: {
                var t_mut = t;
                break :blk try t_mut.encode(allocator, text, true);
            } else try allocator.dupe(u32, fallback_prompt_ids);
            defer allocator.free(tids);

            const win = @min(tids.len, @as(usize, eng.cfg.max_seq_len) -| 32);
            try eng.zeroSlotState(sl_p);
            sl_p.history.clearRetainingCapacity();
            try sl_p.history.appendSlice(allocator, tids[0..win]);
            var pos: usize = 0;
            var nt: u32 = 0;
            while (pos < win) {
                const take = @min(@as(usize, eng.cfg.max_chunk), win - pos);
                const is_last = (pos + take == win);
                nt = try eng.forwardChunk(sl_p, tids[pos..][0..take], @intCast(pos), is_last, .{});
                pos += take;
                total_cal_toks += take;
            }
            try sl_p.history.append(allocator, nt);
            var dec_pos: u32 = @intCast(win);
            for (0..24) |_| {
                if (dec_pos + 1 >= eng.cfg.max_seq_len) break;
                nt = try eng.forwardChunk(sl_p, sl_p.history.items[sl_p.history.items.len - 1 ..], dec_pos, true, .{});
                try sl_p.history.append(allocator, nt);
                dec_pos += 1;
                total_cal_toks += 1;
            }
        }
    }

    try eng.zeroSlotState(sl_p);
    sl_p.history.clearRetainingCapacity();
    try eng.w.saveMoeProfileNow();
    const prof = eng.w.moe_profile.?;
    const ep = &(eng.w.expert_pager.?);
    const prewarmed = try ep.prewarmFromProfile(prof);
    const prof_ms = @as(f64, @floatFromInt(nowNs() - t_prof0)) / 1e6;

    var cov64_sum: f64 = 0.0;
    var cov96_sum: f64 = 0.0;
    var slot_min: usize = 1000000;
    var slot_max: usize = 0;
    const l_weights = try allocator.alloc(f32, prof.num_layers);
    defer allocator.free(l_weights);
    prof.computeLayerWeights(l_weights);
    var w_min: f32 = 10.0;
    var w_max: f32 = 0.0;
    for (0..prof.num_layers) |l| {
        cov64_sum += prof.coverageTopK(l, 64);
        cov96_sum += prof.coverageTopK(l, 96);
        const s = ep.layerVramSlots(l);
        slot_min = @min(slot_min, s);
        slot_max = @max(slot_max, s);
        w_min = @min(w_min, l_weights[l]);
        w_max = @max(w_max, l_weights[l]);
    }
    const nl_f: f64 = @floatFromInt(prof.num_layers);
    return .{
        .total_toks = total_cal_toks,
        .prof_ms = prof_ms,
        .prewarmed = prewarmed,
        .cov64_pct = (cov64_sum / nl_f) * 100.0,
        .cov96_pct = (cov96_sum / nl_f) * 100.0,
        .w_min = w_min,
        .w_max = w_max,
        .slot_min = slot_min,
        .slot_max = slot_max,
    };
}

const MoeVramMode = enum {
    auto,
    fixed,
    off,
};

fn runQwen4Command(
    allocator: std.mem.Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    device_id: u32,
    backend_choice: DeviceHal.AutoBackendChoice,
    hsaco_dir: []const u8,
    verify_qwen4: bool,
    bench_qwen4: bool,
    bench_prefill: u32,
    bench_decode: u32,
    profile_moe: bool,
    profile_file_opt: ?[]const u8,
    pack_out_opt: ?[]const u8,
    model_opt: ?[]const u8,
    tok_opt_path: ?[]const u8,
    prompt_opt: ?[]const u8,
    prompt_ids_opt: ?[]const u8,
    max_seq: u32,
    max_chunk: u32,
    max_new: u32,
    ple_storage: Qwen4Runner.PleStorageMode,
    kv_offload_ram_mb: usize,
    kv_offload_disk: ?[]const u8,
    moe_vram_mode: MoeVramMode,
    moe_vram_mb_arg: usize,
    moe_ram_mb: usize,
    moe_disk: ?[]const u8,
    moe_lookahead: bool,
    moe_prefetch: bool,
    moe_profile_opt: ?[]const u8,
    no_moe_profile: bool,
) !u8 {
    if (pack_out_opt) |out_pack| {
        const mdir = model_opt orelse {
            try out.print("error: --pack-qwen4 requires --model DIR\n", .{});
            return 1;
        };
        _ = try Qwen4Pack.packQwen4CheckpointAtomicOpts(allocator, mdir, out_pack, false, out);
        try out.print("Packed Qwen4 checkpoint -> {s}\n", .{out_pack});
        if (!verify_qwen4 and !bench_qwen4 and prompt_opt == null and prompt_ids_opt == null) return 0;
    }

    var auto_dev = try DeviceHal.autoInit(allocator, &.{device_id}, backend_choice);
    defer auto_dev.hal_dev.deinit();
    const q = try auto_dev.hal_dev.createQueue(0, .normal);
    defer auto_dev.hal_dev.destroyQueue(q);
    var sig = try auto_dev.hal_dev.allocSignal(0);
    defer auto_dev.hal_dev.freeSignal(0, sig);

    if (verify_qwen4) {
        try Qwen4Verify.runTestQwen4E2E(allocator, io, auto_dev.hal_dev, q, &sig, hsaco_dir, .device_cached, out);
        if (model_opt) |mdir| {
            try Qwen4Verify.runRealQwen4Suite(
                allocator,
                io,
                auto_dev.hal_dev,
                q,
                &sig,
                hsaco_dir,
                .device_cached,
                mdir,
                tok_opt_path,
                max_seq,
                max_chunk,
                ple_storage,
                out,
            );
        }
        return 0;
    }

    const mpath = model_opt orelse {
        try out.print("error: specify --model DIR|FILE.hix2pack or --verify-qwen4\n", .{});
        return 1;
    };

    var owned_pack_path: ?[]u8 = null;
    defer if (owned_pack_path) |p| allocator.free(p);
    const pack_path: []const u8 = if (std.mem.endsWith(u8, mpath, ".hix2pack"))
        mpath
    else blk: {
        const default_pack = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{mpath});
        owned_pack_path = default_pack;
        if (!fileExistsAbsOrRel(allocator, default_pack)) {
            _ = try Qwen4Pack.packQwen4CheckpointAtomicOpts(allocator, mpath, default_pack, false, out);
        }
        break :blk default_pack;
    };

    var owned_tok_path: ?[]u8 = null;
    defer if (owned_tok_path) |p| allocator.free(p);
    const base_dir = if (std.mem.endsWith(u8, mpath, ".hix2pack"))
        std.fs.path.dirname(mpath) orelse "."
    else
        mpath;
    const resolved_tok_path: ?[]const u8 = if (tok_opt_path) |tp| tp else blk: {
        for ([_][]const u8{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) |rel| {
            const cand = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_dir, rel });
            if (fileExistsAbsOrRel(allocator, cand)) {
                owned_tok_path = cand;
                break :blk cand;
            }
            allocator.free(cand);
        }
        break :blk null;
    };

    const cli_max_active_seqs: usize = 1;
    const effective_moe_vram_mb: usize = switch (moe_vram_mode) {
        .off => 0,
        .fixed => moe_vram_mb_arg,
        .auto => blk_auto: {
            const gpu0 = auto_dev.topo.gpus[0];
            const usable_vram: u64 = if (gpu0.vram_free_bytes > 0 and gpu0.vram_bytes > 0)
                @min(gpu0.vram_bytes, gpu0.vram_free_bytes)
            else if (gpu0.vram_bytes > 0)
                gpu0.vram_bytes
            else
                gpu0.vram_free_bytes;
            const plan = try Qwen4Runner.computeVramPlanFromPack(
                allocator,
                pack_path,
                max_seq,
                max_chunk,
                cli_max_active_seqs,
                0,
            );
            const res = Qwen4Runner.resolveAutoMoeVramMb(plan, usable_vram);
            const mib_u64: u64 = 1024 * 1024;
            if (!res.fits) {
                try out.print(
                    "error: requested --max-seq {d} does not fit in {d} MiB GPU VRAM " ++
                        "(non_moe={d} MiB + min_moe={d} MiB + headroom={d} MiB > usable). " ++
                        "Retry with --max-seq {d} or fewer.\n",
                    .{
                        max_seq,
                        res.usable_vram_bytes / mib_u64,
                        res.non_moe_bytes / mib_u64,
                        (plan.min_moe_vram_bytes + mib_u64 - 1) / mib_u64,
                        res.headroom_bytes / mib_u64,
                        res.max_seq_hint,
                    },
                );
                return 1;
            }
            if (res.offload_moe) {
                try out.print(
                    "[hix1] Auto VRAM sizing ({d} MiB GPU, max_seq={d}): non_moe={d} MiB, headroom={d} MiB -> --moe-vram-mb {d}\n",
                    .{
                        res.usable_vram_bytes / mib_u64,
                        max_seq,
                        res.non_moe_bytes / mib_u64,
                        res.headroom_bytes / mib_u64,
                        res.moe_vram_mb,
                    },
                );
            } else if (usable_vram > 0) {
                try out.print(
                    "[hix1] Auto VRAM sizing ({d} MiB GPU, max_seq={d}): full model fits ({d} MiB) -> MoE offload disabled\n",
                    .{
                        res.usable_vram_bytes / mib_u64,
                        max_seq,
                        res.full_bytes / mib_u64,
                    },
                );
            }
            try out.flush();
            break :blk_auto res.moe_vram_mb;
        },
    };

    var owned_prof_path: ?[]u8 = null;
    defer if (owned_prof_path) |p| allocator.free(p);
    const resolved_prof_path: ?[]const u8 = if (no_moe_profile or effective_moe_vram_mb == 0)
        null
    else if (moe_profile_opt) |mp|
        mp
    else blk: {
        const dp = try std.fmt.allocPrint(allocator, "{s}/moe_profile.bin", .{base_dir});
        owned_prof_path = dp;
        break :blk dp;
    };

    var bpe_tok_opt: ?HfTok.BpeTokenizer = if (resolved_tok_path) |tp|
        try HfTok.BpeTokenizer.loadFromFile(allocator, tp)
    else
        null;
    defer if (bpe_tok_opt) |*t| t.deinit();

    var prompt_ids_owned: ?[]u32 = null;
    defer if (prompt_ids_owned) |p| allocator.free(p);
    const prompt_ids: []const u32 = if (prompt_ids_opt) |s| blk: {
        prompt_ids_owned = try parseIdList(allocator, s);
        break :blk prompt_ids_owned.?;
    } else if (bpe_tok_opt) |*t| blk: {
        prompt_ids_owned = try t.encode(allocator, prompt_opt orelse "Hello", true);
        break :blk prompt_ids_owned.?;
    } else &[_]u32{ 1, 2, 3 };

    const cfg: Qwen4Runner.Qwen4EngineConfig = .{
        .max_seq_len = max_seq,
        .max_chunk = max_chunk,
        .max_active_seqs = cli_max_active_seqs,
        .ple_storage = ple_storage,
        .kv_offload_ram_mb = kv_offload_ram_mb,
        .kv_offload_disk_path = kv_offload_disk,
        .moe_offload_vram_mb = effective_moe_vram_mb,
        .moe_offload_ram_mb = moe_ram_mb,
        .moe_offload_disk_path = moe_disk,
        .moe_lookahead = moe_lookahead,
        .moe_prefetch = moe_prefetch,
        .moe_profile_path = resolved_prof_path,
        .moe_profile_autosave = !no_moe_profile,
    };

    const t_load0 = nowNs();
    var eng = try Qwen4Runner.Qwen4Engine.initFromPack(
        allocator,
        io,
        auto_dev.hal_dev,
        q,
        &sig,
        hsaco_dir,
        .device_cached,
        pack_path,
        cfg,
    );
    defer eng.deinit();
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;

    if (profile_moe) {
        if (eng.w.moe_profile == null or resolved_prof_path == null) {
            try out.print("error: --profile-moe requires MoE offloading active (omit --no-moe-offload) and profile enabled (omit --no-moe-profile)\n", .{});
            return 1;
        }
        try out.print("[hix1] Tuning MoE expert placement -> {s}...\n", .{resolved_prof_path.?});
        try out.flush();
        const cal = try runMoeCalibration(allocator, eng, bpe_tok_opt, prompt_ids, profile_file_opt);
        try out.print(
            "[profile-moe] calibrated {d} tok (profile total={d}) in {d:.1} ms -> {s}\n" ++
                "  avg top-64 coverage={d:.1}% | avg top-96 coverage={d:.1}% | layer entropy weight range={d:.2}..{d:.2} (cur slots={d}..{d}, prewarmed={d})\n",
            .{
                cal.total_toks,
                eng.w.moe_profile.?.total_tokens,
                cal.prof_ms,
                resolved_prof_path.?,
                cal.cov64_pct,
                cal.cov96_pct,
                cal.w_min,
                cal.w_max,
                cal.slot_min,
                cal.slot_max,
                cal.prewarmed,
            },
        );
        return 0;
    }

    if (effective_moe_vram_mb > 0 and !no_moe_profile and resolved_prof_path != null) {
        if (eng.w.moe_profile) |prof| {
            if (prof.total_tokens == 0) {
                try out.print("[hix1] No MoE profile found at {s} -- tuning hot expert placement first...\n", .{resolved_prof_path.?});
                try out.flush();
                const cal = try runMoeCalibration(allocator, eng, bpe_tok_opt, prompt_ids, profile_file_opt);
                try out.print(
                    "[hix1] MoE tuning complete ({d} tok, top-96={d:.1}%, prewarmed={d} -> {s}). Continuing...\n",
                    .{ cal.total_toks, cal.cov96_pct, cal.prewarmed, resolved_prof_path.? },
                );
                try out.flush();
            }
        }
    }

    if (bench_qwen4) {
        const moe_slots: usize = if (eng.w.expert_pager) |*ep| ep.layerVramSlots(0) else 0;
        const prewarmed: u64 = if (eng.w.expert_pager) |*ep| ep.prewarmed_experts else 0;
        const prof_toks: u64 = if (eng.w.moe_profile) |p| p.total_tokens else 0;
        const ple_name = switch (eng.w.ple_storage) {
            .ram => "ram",
            .disk => "disk",
            .auto => "auto",
        };
        const snap_init = eng.snapshotMetrics();
        try out.print("Loaded Qwen4 in {d:.1} ms | ple={s} | moe_vram_slots={d}/layer | prewarmed={d} (prof_tok={d}) | KV blocks={d}\n", .{
            load_ms, ple_name, moe_slots, prewarmed, prof_toks, snap_init.kv_blocks_total,
        });

        // Warmup 8 tokens
        const sl_w = &eng.slots[0];
        try eng.zeroSlotState(sl_w);
        sl_w.history.clearRetainingCapacity();
        const warm_n = @min(prompt_ids.len, 8);
        try sl_w.history.appendSlice(allocator, prompt_ids[0..warm_n]);
        const wt = try eng.forwardChunk(sl_w, prompt_ids[0..warm_n], 0, true, .{});
        try sl_w.history.append(allocator, wt);
        _ = try eng.forwardChunk(sl_w, sl_w.history.items[sl_w.history.items.len - 1 ..], @intCast(warm_n), true, .{});
        try eng.zeroSlotState(sl_w);
        sl_w.history.clearRetainingCapacity();

        // Build benchmark prompt of exact bench_prefill length
        const n_pf: usize = @intCast(@max(@as(u32, 1), bench_prefill));
        const pf_toks = try allocator.alloc(u32, n_pf);
        defer allocator.free(pf_toks);
        for (0..n_pf) |k| pf_toks[k] = prompt_ids[k % prompt_ids.len];

        eng.resetProfile();
        const moe_stats_pre0 = if (eng.w.expert_pager) |*ep| ep.snapshotStats() else null;
        try sl_w.history.appendSlice(allocator, pf_toks);
        const t_pf0 = nowNs();
        var pos: usize = 0;
        var next_tok: u32 = 0;
        while (pos < n_pf) {
            const take = @min(@as(usize, eng.cfg.max_chunk), n_pf - pos);
            const is_last = (pos + take == n_pf);
            next_tok = try eng.forwardChunk(sl_w, pf_toks[pos..][0..take], @intCast(pos), is_last, .{});
            pos += take;
        }
        const pf_ns = nowNs() - t_pf0;
        const prof_pf = eng.profileSnapshot();
        const moe_stats_pre1 = if (eng.w.expert_pager) |*ep| ep.snapshotStats() else null;

        eng.resetProfile();
        const n_dec: usize = @intCast(@max(@as(u32, 1), bench_decode));
        var dec_ids = try allocator.alloc(u32, n_dec);
        defer allocator.free(dec_ids);
        const t_dec0 = nowNs();
        var cur_pos: u32 = @intCast(n_pf);
        dec_ids[0] = next_tok;
        for (1..n_dec) |si| {
            try sl_w.history.append(allocator, next_tok);
            next_tok = try eng.forwardChunk(sl_w, sl_w.history.items[sl_w.history.items.len - 1 ..], cur_pos, true, .{});
            dec_ids[si] = next_tok;
            cur_pos += 1;
        }
        const dec_ns = nowNs() - t_dec0;
        const prof_dec = eng.profileSnapshot();
        const moe_stats_dec1 = if (eng.w.expert_pager) |*ep| ep.snapshotStats() else null;

        const pf_ms = @as(f64, @floatFromInt(pf_ns)) / 1e6;
        const pf_tps = @as(f64, @floatFromInt(n_pf)) / (@as(f64, @floatFromInt(pf_ns)) / 1e9);
        const dec_ms = @as(f64, @floatFromInt(dec_ns)) / 1e6;
        const dec_steps_meas: f64 = @floatFromInt(@max(@as(usize, 1), n_dec - 1));
        const dec_tps = if (n_dec > 1) dec_steps_meas / (@as(f64, @floatFromInt(dec_ns)) / 1e9) else 0.0;
        const dec_ms_tok = if (n_dec > 1) dec_ms / dec_steps_meas else 0.0;

        try out.print("[bench-qwen4] prefill {d} tok: {d:.1} ms ({d:.2} tok/s)\n", .{ n_pf, pf_ms, pf_tps });
        try out.print("  pf profile (ms): kv={d:.2} ple={d:.2} r_wait={d:.2} d2h={d:.2} moe_prep={d:.2} prefetch={d:.2} tail={d:.2}\n", .{
            @as(f64, @floatFromInt(prof_pf.kv_sync_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.ple_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.router_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.rids_d2h_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.moe_prepare_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.moe_prefetch_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_pf.tail_wait_ns)) / 1e6,
        });
        try out.print("[bench-qwen4] decode {d} steps: {d:.1} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
            @max(@as(usize, 1), n_dec - 1), dec_ms, dec_tps, dec_ms_tok,
        });
        try out.print("  dec profile (ms): kv={d:.2} ple={d:.2} r_wait={d:.2} d2h={d:.2} moe_prep={d:.2} prefetch={d:.2} tail={d:.2}\n", .{
            @as(f64, @floatFromInt(prof_dec.kv_sync_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.ple_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.router_wait_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.rids_d2h_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.moe_prepare_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.moe_prefetch_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_dec.tail_wait_ns)) / 1e6,
        });
        if (moe_stats_pre1 != null and moe_stats_dec1 != null) {
            const p0 = moe_stats_pre0.?;
            const p1 = moe_stats_pre1.?;
            const d1 = moe_stats_dec1.?;
            const pf_hits = p1.hits_vram - p0.hits_vram;
            const pf_miss = p1.misses_h2d - p0.misses_h2d;
            const dec_hits = d1.hits_vram - p1.hits_vram;
            const dec_miss = d1.misses_h2d - p1.misses_h2d;
            const dec_la = d1.lookahead_hits - p1.lookahead_hits;
            const dec_ev = d1.evictions_clean - p1.evictions_clean;
            const dec_h2d_mb = @as(f64, @floatFromInt(d1.bytes_h2d - p1.bytes_h2d)) / (1024.0 * 1024.0);
            const dec_tot = dec_hits + dec_miss;
            const dec_hit_pct = if (dec_tot > 0) @as(f64, @floatFromInt(dec_hits)) * 100.0 / @as(f64, @floatFromInt(dec_tot)) else 100.0;
            try out.print("  moe stats: pf hits={d} miss={d} | dec hits={d}/{d} ({d:.1}%) miss={d} lookahead_hits={d} evict={d} h2d={d:.1} MiB\n", .{
                pf_hits, pf_miss, dec_hits, dec_tot, dec_hit_pct, dec_miss, dec_la, dec_ev, dec_h2d_mb,
            });
        }
        if (bpe_tok_opt) |*t| {
            const show_n = @min(dec_ids.len, 32);
            const decoded = try t.decode(allocator, dec_ids[0..show_n], false);
            defer allocator.free(decoded);
            try out.print("sample: {s}\n", .{decoded});
        }
        return 0;
    }

    const eos_id: ?u32 = if (bpe_tok_opt) |*t| t.eos_id else null;
    const t_run0 = nowNs();
    _ = try eng.enqueue(prompt_ids, &.{}, .{ .max_tokens = max_new, .temperature = 0.0 }, eos_id);
    var gen_ids = std.ArrayList(u32).empty;
    defer gen_ids.deinit(allocator);
    while (eng.hasActiveWork()) {
        _ = try eng.step();
        const deltas = try eng.takeDeltas(allocator);
        defer allocator.free(deltas);
        for (deltas) |d| {
            if (d.token_id != 0 or !d.finished) {
                if (d.completion_tokens > gen_ids.items.len) {
                    try gen_ids.append(allocator, d.token_id);
                }
            }
        }
    }
    const run_ms = @as(f64, @floatFromInt(nowNs() - t_run0)) / 1e6;
    const snap = eng.snapshotMetrics();

    try out.print("Loaded Qwen4 in {d:.1} ms | KV blocks {d}/{d} | ids:", .{
        load_ms, snap.kv_blocks_free, snap.kv_blocks_total,
    });
    for (gen_ids.items, 0..) |gid, idx| {
        if (idx > 0) try out.print(",", .{});
        try out.print("{d}", .{gid});
    }
    try out.print("\n", .{});
    if (bpe_tok_opt) |*t| {
        const decoded = try t.decode(allocator, gen_ids.items, false);
        defer allocator.free(decoded);
        try out.print("text: {s}\n", .{decoded});
    }
    try out.print("stats: total={d:.2} ms | prompt={d} tok | decode_steps={d} | preemptions={d} | radix_hits={d}\n", .{
        run_ms, prompt_ids.len, snap.total_decode_steps, snap.total_preemptions, snap.total_radix_hits,
    });
    if (eng.w.expert_pager) |*ep| {
        const st = ep.snapshotStats();
        const tot = st.hits_vram + st.misses_h2d;
        const pct = if (tot > 0) @as(f64, @floatFromInt(st.hits_vram)) * 100.0 / @as(f64, @floatFromInt(tot)) else 100.0;
        try out.print("moe: hits={d}/{d} ({d:.1}%) miss={d} prewarmed={d} lookahead_hits={d} evict={d} h2d={d:.1} MiB\n", .{
            st.hits_vram,
            tot,
            pct,
            st.misses_h2d,
            st.prewarmed_experts,
            st.lookahead_hits,
            st.evictions_clean,
            @as(f64, @floatFromInt(st.bytes_h2d)) / (1024.0 * 1024.0),
        });
    }
    return 0;
}

fn parseIdList(allocator: std.mem.Allocator, s: []const u8) ![]u32 {
    var list: std.ArrayListUnmanaged(u32) = .empty;
    defer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, s, ',');
    while (it.next()) |tok| {
        const tr = std.mem.trim(u8, tok, " \t\r\n");
        if (tr.len == 0) continue;
        try list.append(allocator, try std.fmt.parseInt(u32, tr, 10));
    }
    return list.toOwnedSlice(allocator);
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn runSmoke(allocator: std.mem.Allocator, out: *std.Io.Writer, device_id: u32, backend_choice: DeviceHal.AutoBackendChoice) !void {
    var auto_dev = try DeviceHal.autoInit(allocator, &.{device_id}, backend_choice);
    defer auto_dev.hal_dev.deinit();
    const dev = auto_dev.hal_dev;

    const q_compute = try dev.createQueue(0, .normal);
    defer dev.destroyQueue(q_compute);
    const q_copy = try dev.createCopyQueue(0);
    defer dev.destroyQueue(q_copy);

    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const mod = try dev.loadHsaco(0, HSACO_BYTES);
    const ping_k = try dev.getKernel(mod, "hix1_ping");

    const dbuf = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(dbuf);
    const magic: u32 = 0xCAFEBABE;
    var ka: [12]u8 = undefined;
    std.mem.writeInt(u64, ka[0..8], dbuf.va, .little);
    std.mem.writeInt(u32, ka[8..12], magic, .little);
    try dev.submitKernel(q_compute, ping_k, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &ka, &sig);
    try dev.waitSignal(q_compute, &sig, 5_000_000_000);

    var host_out: u32 = 0;
    try dev.copyD2H(std.mem.asBytes(&host_out), dbuf, 0);
    if (host_out != magic) return error.PingMismatch;

    const copy_bytes: usize = 4096;
    const src_pin = try dev.allocMem(0, copy_bytes, .host_pinned);
    defer dev.freeMem(src_pin);
    const dst_pin = try dev.allocMem(0, copy_bytes, .host_pinned);
    defer dev.freeMem(dst_pin);
    const dev_tmp = try dev.allocMem(0, copy_bytes, .device_cached);
    defer dev.freeMem(dev_tmp);

    const src_bytes = src_pin.host_ptr.?[0..copy_bytes];
    const dst_bytes = dst_pin.host_ptr.?[0..copy_bytes];
    for (src_bytes, 0..) |*b, idx| b.* = @truncate((idx * 131 + 17) & 0xff);
    @memset(dst_bytes, 0);

    try dev.submitCopyAsync(q_copy, dev_tmp.va, src_pin.va, copy_bytes, null);
    try dev.submitCopyAsync(q_copy, dst_pin.va, dev_tmp.va, copy_bytes, null);
    try dev.submitBarrier(q_copy, &.{}, &sig);
    try dev.waitSignal(q_copy, &sig, 5_000_000_000);
    if (!std.mem.eql(u8, src_bytes, dst_bytes)) return error.CopyMismatch;

    try out.print("hix1 --smoke OK: gfx900 Wave64 ping=0x{x:0>8} backend={s} copy_ok=true\n", .{
        host_out,
        @tagName(auto_dev.topo.backend),
    });
}

pub fn main(init: std.process.Init) !u8 {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var out_buf: [65536]u8 = undefined;
    var ow = std.Io.File.stdout().writer(init.io, &out_buf);
    const out = &ow.interface;
    defer ow.interface.flush() catch {};

    var smoke = false;
    var bench = false;
    var bench_scale = false;
    var skip_ctx = false;
    var verify_batch = false;
    var verify_qwen4 = false;
    var bench_qwen4 = false;
    var bench_prefill: u32 = 128;
    var bench_decode: u32 = 64;
    var use_graph = true;
    var use_cache = true;
    var use_pipeline = true;
    var arch_choice: ArchChoice = .auto;
    var backend_choice: DeviceHal.AutoBackendChoice = .auto;
    var ple_storage: Qwen4Runner.PleStorageMode = .disk;
    var hsaco_dir_opt: ?[]const u8 = null;
    var pack_qwen4_opt: ?[]const u8 = null;
    var kv_offload_ram_mb: usize = 0;
    var kv_offload_disk: ?[]const u8 = null;
    var moe_vram_mode: MoeVramMode = .auto;
    var moe_vram_mb: usize = 0;
    var moe_ram_mb: usize = 0;
    var moe_disk: ?[]const u8 = null;
    var moe_lookahead: bool = false;
    var moe_prefetch: bool = true;
    var moe_profile_opt: ?[]const u8 = null;
    var no_moe_profile: bool = false;
    var profile_moe: bool = false;
    var profile_file_opt: ?[]const u8 = null;
    var device_id: u32 = 0;
    var max_seq: u32 = 32768;
    var max_seq_set: bool = false;
    var max_chunk: u32 = 256;
    var max_new: u32 = 64;
    var model_dir_opt: ?[]const u8 = null;
    var tok_path_opt: ?[]const u8 = null;
    var cache_dir_opt: ?[]const u8 = null;
    var prompt_opt: ?[]const u8 = null;
    var system_opt: []const u8 = "You are Vektor, a helpful assistant.";
    var prompt_ids_opt: ?[]const u8 = null;
    var dump_logits_opt: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--smoke")) {
            smoke = true;
        } else if (std.mem.eql(u8, a, "--bench")) {
            bench = true;
        } else if (std.mem.eql(u8, a, "--bench-scale")) {
            bench_scale = true;
        } else if (std.mem.eql(u8, a, "--skip-ctx")) {
            skip_ctx = true;
        } else if (std.mem.eql(u8, a, "--verify-batch")) {
            verify_batch = true;
        } else if (std.mem.eql(u8, a, "--verify-qwen4")) {
            verify_qwen4 = true;
        } else if (std.mem.eql(u8, a, "--bench-qwen4")) {
            bench_qwen4 = true;
        } else if (std.mem.eql(u8, a, "--bench-prefill") and i + 1 < args.len) {
            i += 1;
            bench_prefill = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--bench-decode") and i + 1 < args.len) {
            i += 1;
            bench_decode = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--no-graph")) {
            use_graph = false;
        } else if (std.mem.eql(u8, a, "--no-pipeline")) {
            use_pipeline = false;
        } else if (std.mem.eql(u8, a, "--no-cache")) {
            use_cache = false;
        } else if (std.mem.eql(u8, a, "--moe-lookahead")) {
            moe_lookahead = true;
        } else if (std.mem.eql(u8, a, "--moe-no-lookahead")) {
            moe_lookahead = false;
        } else if (std.mem.eql(u8, a, "--moe-prefetch")) {
            moe_prefetch = true;
        } else if (std.mem.eql(u8, a, "--moe-no-prefetch")) {
            moe_prefetch = false;
        } else if (std.mem.eql(u8, a, "--profile-moe")) {
            profile_moe = true;
        } else if (std.mem.eql(u8, a, "--no-moe-profile")) {
            no_moe_profile = true;
        } else if (std.mem.eql(u8, a, "--moe-profile") and i + 1 < args.len) {
            i += 1;
            moe_profile_opt = args[i];
        } else if (std.mem.eql(u8, a, "--profile-file") and i + 1 < args.len) {
            i += 1;
            profile_file_opt = args[i];
        } else if (std.mem.eql(u8, a, "--arch") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "vektor1")) arch_choice = .vektor1
            else if (std.mem.eql(u8, args[i], "qwen4")) arch_choice = .qwen4
            else if (std.mem.eql(u8, args[i], "auto")) arch_choice = .auto
            else return error.InvalidArch;
        } else if (std.mem.eql(u8, a, "--backend") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) backend_choice = .auto
            else if (std.mem.eql(u8, args[i], "hip")) backend_choice = .hip
            else if (std.mem.eql(u8, args[i], "kfd")) backend_choice = .kfd
            else return error.InvalidBackend;
        } else if (std.mem.eql(u8, a, "--ple-storage") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) ple_storage = .auto
            else if (std.mem.eql(u8, args[i], "ram")) ple_storage = .ram
            else if (std.mem.eql(u8, args[i], "disk")) ple_storage = .disk
            else return error.InvalidPleStorage;
        } else if (std.mem.eql(u8, a, "--hsaco-dir") and i + 1 < args.len) {
            i += 1;
            hsaco_dir_opt = args[i];
        } else if (std.mem.eql(u8, a, "--pack-qwen4") and i + 1 < args.len) {
            i += 1;
            pack_qwen4_opt = args[i];
        } else if (std.mem.eql(u8, a, "--kv-offload-ram-mb") and i + 1 < args.len) {
            i += 1;
            kv_offload_ram_mb = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--kv-offload-disk") and i + 1 < args.len) {
            i += 1;
            kv_offload_disk = args[i];
        } else if (std.mem.eql(u8, a, "--moe-vram-mb") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "auto")) {
                moe_vram_mode = .auto;
                moe_vram_mb = 0;
            } else {
                const parsed_mb = try std.fmt.parseInt(usize, args[i], 10);
                if (parsed_mb == 0) {
                    moe_vram_mode = .off;
                    moe_vram_mb = 0;
                } else {
                    moe_vram_mode = .fixed;
                    moe_vram_mb = parsed_mb;
                }
            }
        } else if (std.mem.eql(u8, a, "--no-moe-offload")) {
            moe_vram_mode = .off;
            moe_vram_mb = 0;
        } else if (std.mem.eql(u8, a, "--moe-ram-mb") and i + 1 < args.len) {
            i += 1;
            moe_ram_mb = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--moe-disk") and i + 1 < args.len) {
            i += 1;
            moe_disk = args[i];
        } else if (std.mem.eql(u8, a, "--cache-dir") and i + 1 < args.len) {
            i += 1;
            cache_dir_opt = args[i];
        } else if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_dir_opt = args[i];
        } else if (std.mem.eql(u8, a, "--tokenizer") and i + 1 < args.len) {
            i += 1;
            tok_path_opt = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt_opt = args[i];
        } else if (std.mem.eql(u8, a, "--system") and i + 1 < args.len) {
            i += 1;
            system_opt = args[i];
        } else if (std.mem.eql(u8, a, "--prompt-ids") and i + 1 < args.len) {
            i += 1;
            prompt_ids_opt = args[i];
        } else if (std.mem.eql(u8, a, "--dump-logits") and i + 1 < args.len) {
            i += 1;
            dump_logits_opt = args[i];
        } else if (std.mem.eql(u8, a, "--max-new") and i + 1 < args.len) {
            i += 1;
            max_new = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--max-seq") and i + 1 < args.len) {
            i += 1;
            max_seq = try std.fmt.parseInt(u32, args[i], 10);
            max_seq_set = true;
        } else if (std.mem.eql(u8, a, "--max-chunk") and i + 1 < args.len) {
            i += 1;
            max_chunk = @max(@as(u32, 1), @min(@as(u32, 1024), try std.fmt.parseInt(u32, args[i], 10)));
        } else if (std.mem.eql(u8, a, "--gpu") and i + 1 < args.len) {
            i += 1;
            device_id = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            try out.print(
                "hix1: bare-metal Zig 0.17.0 Vega 56 (gfx900) Wave64 inference engine\n" ++
                    "  --smoke\n" ++
                    "  --model DIR|FILE.hix2pack [--arch auto|vektor1|qwen4] [--backend auto|hip|kfd]\n" ++
                    "  [--tokenizer FILE] [--prompt TEXT | --prompt-ids 1,2,3] [--max-new 64]\n" ++
                    "  [--verify-batch] [--verify-qwen4] [--pack-qwen4 OUT.hix2pack] [--hsaco-dir DIR]\n" ++
                    "  [--dump-logits FILE] [--bench] [--bench-scale [--skip-ctx]]\n" ++
                    "  [--no-graph] [--no-pipeline] [--no-cache] [--cache-dir DIR]\n" ++
                    "  [--kv-offload-ram-mb N] [--kv-offload-disk PATH] [--ple-storage disk|ram|auto]\n" ++
                    "  [--moe-vram-mb auto|N|0] [--no-moe-offload] [--moe-ram-mb N] [--moe-disk PATH]\n" ++
                    "  [--moe-lookahead | --moe-no-lookahead] [--moe-profile PATH | --no-moe-profile]\n" ++
                    "  [--profile-moe [--profile-file FILE]] [--moe-prefetch | --moe-no-prefetch]\n" ++
                    "  [--max-seq 131072] [--max-chunk 256] [--gpu 0]\n",
                .{},
            );
            return 0;
        }
    }

    if (smoke) {
        try runSmoke(allocator, out, device_id, backend_choice);
        return 0;
    }

    const effective_arch: ArchChoice = if (verify_qwen4 or profile_moe or pack_qwen4_opt != null)
        .qwen4
    else if (model_dir_opt) |md|
        detectModelArch(allocator, arch_choice, md)
    else
        arch_choice;

    if (effective_arch == .qwen4) {
        const hsaco_dir = try resolveHsacoDir(allocator, init.io, hsaco_dir_opt);
        defer allocator.free(hsaco_dir);
        return runQwen4Command(
            allocator,
            init.io,
            out,
            device_id,
            backend_choice,
            hsaco_dir,
            verify_qwen4,
            bench_qwen4,
            bench_prefill,
            bench_decode,
            profile_moe,
            profile_file_opt,
            pack_qwen4_opt,
            model_dir_opt,
            tok_path_opt,
            prompt_opt,
            prompt_ids_opt,
            if (max_seq_set) max_seq else 131072,
            max_chunk,
            max_new,
            ple_storage,
            kv_offload_ram_mb,
            kv_offload_disk,
            moe_vram_mode,
            moe_vram_mb,
            moe_ram_mb,
            moe_disk,
            moe_lookahead,
            moe_prefetch,
            moe_profile_opt,
            no_moe_profile,
        );
    }

    const model_dir = model_dir_opt orelse {
        try out.print("error: specify --smoke, --verify-qwen4, or --model DIR\n", .{});
        return 1;
    };

    const TokLoadTask = struct {
        allocator: std.mem.Allocator,
        path: []const u8,
        res: ?TokMod.Tokenizer = null,
        err: ?anyerror = null,

        fn run(st: *@This()) void {
            st.res = TokMod.Tokenizer.open(st.allocator, st.path) catch |e| {
                st.err = e;
                return;
            };
        }
    };

    var tok_task: TokLoadTask = .{ .allocator = allocator, .path = tok_path_opt orelse "" };
    const tok_thread: ?std.Thread = if (!bench and !bench_scale and tok_path_opt != null)
        try std.Thread.spawn(.{}, TokLoadTask.run, .{&tok_task})
    else
        null;
    var tok_joined = false;
    errdefer {
        if (tok_thread) |th| {
            if (!tok_joined) th.join();
        }
        if (tok_task.res) |*t| t.deinit();
    }

    var dev = try Hip.Device.init(allocator, device_id);
    defer dev.deinit();

    const t_load0 = nowNs();
    var model = try ModelMod.Vektor1Model.load(allocator, &dev, model_dir, max_seq);
    defer model.deinit();
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;

    if (bench) {
        try out.print("Loaded Vektor-1 on Vega 56 in {d:.1} ms | VRAM={d:.1} MiB (KV={d:.1} MiB @ {d} ctx) | graph={s} | pipeline={s} | cache={s}\n", .{
            load_ms,
            @as(f64, @floatFromInt(dev.vram_allocated)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(model.kv.totalBytes())) / (1024.0 * 1024.0),
            max_seq,
            if (use_graph) "hipGraph" else "direct",
            if (use_pipeline) "1-lookahead" else "sync",
            if (use_cache) "prefix-kv" else "off",
        });

        const n_prefill: usize = 512;
        const p_ids = try allocator.alloc(u32, n_prefill);
        defer allocator.free(p_ids);
        for (0..n_prefill) |k| p_ids[k] = @intCast((k * 131 + 100) % 50000);

        // Warmup prefill + graph capture
        const w_lg = try model.forward(p_ids[0..16]);
        const w_tok = ModelMod.Vektor1Model.argmaxLogits(w_lg);
        try model.prepareGreedyDecode(w_tok, use_graph);
        _ = try model.decodeNextGreedy(use_graph);
        try model.reset();

        // Short-context decode benchmark (ctx 16..144)
        const n_dec: usize = 128;
        const no_stop: u32 = 0xffffffff;
        const lg_short = try model.forward(p_ids[0..16]);
        try model.prepareGreedyDecode(ModelMod.Vektor1Model.argmaxLogits(lg_short), use_graph);
        const t_sdec0 = nowNs();
        try model.decodeGreedyPipelined(n_dec, no_stop, no_stop, use_graph, use_pipeline, {}, null);
        const sdec_s = @as(f64, @floatFromInt(nowNs() - t_sdec0)) / 1e9;
        try model.reset();

        // 512-tok FA2 prefill + decode @ ctx 512..640
        const t_pf0 = nowNs();
        const lg0 = try model.forward(p_ids);
        const pf_s = @as(f64, @floatFromInt(nowNs() - t_pf0)) / 1e9;
        try model.prepareGreedyDecode(ModelMod.Vektor1Model.argmaxLogits(lg0), use_graph);

        const t_dec0 = nowNs();
        try model.decodeGreedyPipelined(n_dec, no_stop, no_stop, use_graph, use_pipeline, {}, null);
        const dec_s = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e9;

        // Prefix-cache restore + 16-tok turn benchmark (96-tok cached system prefix)
        var pfx_restore_ms: f64 = 0.0;
        var pfx_turn_ms: f64 = 0.0;
        if (use_cache) {
            try model.reset();
            try model.forwardNoLogits(p_ids[0..96]);
            const tmp_cache = "/tmp/hix1_bench_pfx.hix1kv";
            try PrefixCache.save(allocator, &model, tmp_cache, 96);
            defer _ = std.c.unlink(tmp_cache);

            const t_rc0 = nowNs();
            const ok = try PrefixCache.tryLoad(allocator, &model, tmp_cache, 96);
            const t_rc1 = nowNs();
            if (ok) {
                _ = try model.forward(p_ids[96..112]);
                const t_rc2 = nowNs();
                pfx_restore_ms = @as(f64, @floatFromInt(t_rc1 - t_rc0)) / 1e6;
                pfx_turn_ms = @as(f64, @floatFromInt(t_rc2 - t_rc0)) / 1e6;
            }
        }

        try out.print(
            "Bench: prefill {d} tok in {d:.2} ms ({d:.1} tok/s) | decode@16..144 {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok) | decode@512..640 {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok)\n",
            .{
                n_prefill, pf_s * 1000.0, @as(f64, n_prefill) / pf_s,
                n_dec, sdec_s * 1000.0, @as(f64, n_dec) / sdec_s, (sdec_s * 1000.0) / @as(f64, n_dec),
                n_dec, dec_s * 1000.0, @as(f64, n_dec) / dec_s, (dec_s * 1000.0) / @as(f64, n_dec),
            },
        );
        if (use_cache) {
            try out.print("  Prefix cache (96-tok snapshot): restore={d:.2} ms, cached+16tok TTFT={d:.2} ms\n", .{ pfx_restore_ms, pfx_turn_ms });
        }
        if (dev.metrics()) |m| {
            try out.print("  Vega56 telemetry: sclk={}MHz mclk={}MHz power={}W/{}W edge={}C hotspot={}C hbm={}C\n", .{
                m.sclk_mhz, m.mclk_mhz, m.power_w, m.power_limit_w, m.temp_edge_c, m.temp_hotspot_c, m.temp_hbm_c,
            });
        }
        return 0;
    }

    if (bench_scale) {
        const mi_init = try dev.memInfo();
        try out.print(
            "Scale bench on Vega 56: load={d:.1} ms | max_seq={d} | VRAM_free={d:.1}/{d:.1} MiB | graph={s} | pipeline={s}\n",
            .{
                load_ms,
                max_seq,
                @as(f64, @floatFromInt(mi_init.free)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(mi_init.total)) / (1024.0 * 1024.0),
                if (use_graph) "hipGraph" else "direct",
                if (use_pipeline) "1-lookahead" else "sync",
            },
        );

        const synth_len: usize = max_seq;
        const synth = try allocator.alloc(u32, synth_len);
        defer allocator.free(synth);
        for (0..synth_len) |k| synth[k] = @intCast((k * 131 + 100) % 50000);

        // Warmup graph capture at B=1
        const w_lg = try model.forward(synth[0..16]);
        try model.prepareGreedyDecode(ModelMod.Vektor1Model.argmaxLogits(w_lg), use_graph);
        _ = try model.decodeNextGreedy(use_graph);
        try model.reset();

        if (!skip_ctx) {
            try out.print("\n--- Part A: Full Context Scaling (B=1, up to {d} ctx) ---\n", .{max_seq});
            const raw_cps = [_]u32{ 512, 1024, 2048, 4096, 8192, 16384 };
            var cps: [8]u32 = undefined;
            var n_cps: usize = 0;
            for (raw_cps) |cp| {
                if (cp + 64 <= max_seq) {
                    cps[n_cps] = cp;
                    n_cps += 1;
                }
            }
            if (max_seq >= 256) {
                const last_cp: u32 = if (max_seq > 128) max_seq - 128 else max_seq - 64;
                if (n_cps == 0 or cps[n_cps - 1] < last_cp) {
                    cps[n_cps] = last_cp;
                    n_cps += 1;
                }
            }

            const no_stop: u32 = 0xffffffff;
            var cur_pos: u32 = 0;
            for (cps[0..n_cps], 0..) |cp, ci| {
                const need_pf: usize = cp - cur_pos;
                const t_pf0 = nowNs();
                var nxt: u32 = 0;
                if (need_pf > ModelMod.MAX_CHUNK_SEQ) {
                    const tail_len = ((need_pf - 1) % ModelMod.MAX_CHUNK_SEQ) + 1;
                    const bulk_end = cur_pos + (need_pf - tail_len);
                    try model.forwardNoLogits(synth[cur_pos..bulk_end]);
                    const lg = try model.forward(synth[bulk_end .. cur_pos + need_pf]);
                    nxt = ModelMod.Vektor1Model.argmaxLogits(lg);
                } else {
                    const lg = try model.forward(synth[cur_pos .. cur_pos + need_pf]);
                    nxt = ModelMod.Vektor1Model.argmaxLogits(lg);
                }
                const pf_s = @as(f64, @floatFromInt(nowNs() - t_pf0)) / 1e9;
                cur_pos += @intCast(need_pf);

                const n_dec: u32 = if (ci + 1 == n_cps and max_seq > cp and max_seq - cp >= 128) 128 else 64;
                try model.prepareGreedyDecode(nxt, use_graph);
                const t_d0 = nowNs();
                try model.decodeGreedyPipelined(n_dec, no_stop, no_stop, use_graph, use_pipeline, {}, null);
                const dec_s = @as(f64, @floatFromInt(nowNs() - t_d0)) / 1e9;
                cur_pos += n_dec;

                const m_opt = dev.metrics();
                const sclk: u32 = if (m_opt) |m| m.sclk_mhz else 0;
                const pwr: u32 = if (m_opt) |m| m.power_w else 0;
                const edge: i32 = if (m_opt) |m| m.temp_edge_c else 0;
                try out.print(
                    "  ctx={d:>5}->{d:<5} (+{d:<5} pf): prefill={d:>6.1} tok/s ({d:>6.2} ms) | decode={d:>5.1} tok/s ({d:>5.2} ms/tok) | sclk={d}MHz pwr={d}W temp={d}C\n",
                    .{
                        cp, cur_pos, need_pf,
                        @as(f64, @floatFromInt(need_pf)) / pf_s, pf_s * 1000.0,
                        @as(f64, @floatFromInt(n_dec)) / dec_s, (dec_s * 1000.0) / @as(f64, @floatFromInt(n_dec)),
                        sclk, pwr, edge,
                    },
                );
            }
            try model.reset();
        }

        try out.print("\n--- Part B: Concurrency Scaling (512->640 ctx per seq, max_seq={d}) ---\n", .{max_seq});
        const mi = try dev.memInfo();
        const per_kv = KvMod.kvBytesPerSeq(&model.cfg, max_seq);
        const per_scratch: usize = @as(usize, model.cfg.vocab) * @sizeOf(f32) +
            @as(usize, model.cfg.heads) * ModelMod.ATTN_SPLITS * (model.cfg.head_dim + 2) * @sizeOf(f32) +
            64 * 128;
        const per_seq_total = per_kv + per_scratch;
        const headroom: usize = 512 * 1024 * 1024;
        const avail: usize = mi.free + per_kv;
        const raw_max: usize = if (avail > headroom) (avail - headroom) / per_seq_total else 1;
        const max_batch: u32 = @intCast(std.math.clamp(raw_max, 1, 256));
        try out.print("  VRAM budget: free={d:.1} MiB, per_seq={d:.1} MiB -> safe max_batch={d}\n", .{
            @as(f64, @floatFromInt(mi.free)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(per_seq_total)) / (1024.0 * 1024.0),
            max_batch,
        });

        const base_bs = [_]u32{ 1, 2, 4, 8, 16, 32, 64, 128 };
        var sweep: [10]u32 = undefined;
        var n_sw: usize = 0;
        for (base_bs) |b| {
            if (b <= max_batch) {
                sweep[n_sw] = b;
                n_sw += 1;
            }
        }
        if (n_sw == 0 or sweep[n_sw - 1] != max_batch) {
            sweep[n_sw] = max_batch;
            n_sw += 1;
        }

        const pf_toks = synth[0..512];
        for (sweep[0..n_sw]) |B| {
            try model.reconfigureBatch(B);
            const first_tok = try model.prefillSlot(0, pf_toks);
            if (B > 1) try model.cloneSeq0ToAll(512);

            const toks_in = try allocator.alloc(u32, B);
            defer allocator.free(toks_in);
            const pos_in = try allocator.alloc(u32, B);
            defer allocator.free(pos_in);
            @memset(toks_in, first_tok);
            @memset(pos_in, 512);

            // Warmup + graph capture (1 step -> advances seqs to 513)
            try model.prepareBatchedDecode(toks_in, pos_in, use_graph);
            try model.decodeBatchedPipelined(1, use_graph, use_pipeline, null);

            const n_dec: usize = 128;
            const t_b0 = nowNs();
            try model.decodeBatchedPipelined(n_dec, use_graph, use_pipeline, null);
            const b_s = @as(f64, @floatFromInt(nowNs() - t_b0)) / 1e9;

            const total_toks: f64 = @floatFromInt(n_dec * B);
            const per_user_tps: f64 = @as(f64, @floatFromInt(n_dec)) / b_s;
            const agg_tps: f64 = total_toks / b_s;
            const m_opt = dev.metrics();
            const sclk: u32 = if (m_opt) |m| m.sclk_mhz else 0;
            const pwr: u32 = if (m_opt) |m| m.power_w else 0;
            const edge: i32 = if (m_opt) |m| m.temp_edge_c else 0;
            const hs: i32 = if (m_opt) |m| m.temp_hotspot_c else 0;

            try out.print(
                "  B={d:>3}: VRAM={d:>6.1} MiB | {d:>6.2} ms/step | {d:>5.1} tok/s/user | total={d:>7.1} tok/s | sclk={d}MHz pwr={d}W temp={d}/{d}C\n",
                .{
                    B,
                    @as(f64, @floatFromInt(dev.vram_allocated)) / (1024.0 * 1024.0),
                    (b_s * 1000.0) / @as(f64, @floatFromInt(n_dec)),
                    per_user_tps,
                    agg_tps,
                    sclk, pwr, edge, hs,
                },
            );
        }
        return 0;
    }

    if (tok_thread) |th| {
        th.join();
        tok_joined = true;
    }
    if (tok_task.err) |e| return e;
    var tok_opt: ?TokMod.Tokenizer = tok_task.res;
    tok_task.res = null;
    defer if (tok_opt) |*t| t.deinit();

    if (verify_batch) {
        const t = &(tok_opt orelse return error.MissingTokenizer);
        try model.reconfigureBatch(2);
        const sys_tool =
            "You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to assist with the user query.\n" ++
            "<tools>\n[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}]\n</tools>";
        const s_tool = try std.fmt.allocPrint(allocator, "<|system|>{s}<|end|><|user|>Please read /etc/hosts for me.<|end|><|assistant|>", .{sys_tool});
        defer allocator.free(s_tool);
        const s_rope = "<|system|>You are Vektor, a helpful assistant.<|end|><|user|>Explain why rotary position embeddings preserve relative distances.<|end|><|assistant|>";

        const ids_tool = try t.encode(allocator, s_tool);
        defer allocator.free(ids_tool);
        const ids_rope = try t.encode(allocator, s_rope);
        defer allocator.free(ids_rope);

        // Slot 1: Tool (99 tok), Slot 0: RoPE (22 tok) — heterogeneous lengths & positions!
        const t0_tool = try model.prefillSlot(1, ids_tool);
        const t0_rope = try model.prefillSlot(0, ids_rope);
        try model.prepareBatchedDecode(
            &.{ t0_rope, t0_tool },
            &.{ @intCast(ids_rope.len), @intCast(ids_tool.len) },
            use_graph,
        );
        const n_steps: usize = 47;
        const out_toks = try allocator.alloc(u32, n_steps * 2);
        defer allocator.free(out_toks);
        try model.decodeBatchedPipelined(n_steps, use_graph, use_pipeline, out_toks);

        for (0..2) |slot| {
            var ids_seq: [48]u32 = undefined;
            ids_seq[0] = if (slot == 0) t0_rope else t0_tool;
            var len: usize = 1;
            if (ids_seq[0] != t.ctrl.eot and ids_seq[0] != t.ctrl.end) {
                for (0..n_steps) |st| {
                    const g = out_toks[st * 2 + slot];
                    ids_seq[len] = g;
                    len += 1;
                    if (g == t.ctrl.eot or g == t.ctrl.end) break;
                }
            }
            const txt = try t.decode(allocator, ids_seq[0..len]);
            defer allocator.free(txt);
            try out.print("batch_slot[{d}] (pos0={d}, gen={d}): ids:", .{
                slot,
                if (slot == 0) ids_rope.len else ids_tool.len,
                len,
            });
            for (ids_seq[0..len], 0..) |gid, idx| {
                if (idx > 0) try out.print(",", .{});
                try out.print("{d}", .{gid});
            }
            try out.print("\n  text: {s}\n", .{txt});
        }
        return 0;
    }

    var owned_ids: ?[]u32 = null;
    defer if (owned_ids) |p| allocator.free(p);
    var total_prompt_toks: usize = 0;
    var cache_status: []const u8 = "off";

    const t_pf0 = nowNs();
    var logits: []const f32 = undefined;
    if (prompt_ids_opt) |pids_s| {
        const pids = try parseIdList(allocator, pids_s);
        owned_ids = pids;
        total_prompt_toks = pids.len;
        logits = try model.forward(pids);
    } else if (prompt_opt) |ptxt| {
        const t = &(tok_opt orelse return error.MissingTokenizer);
        const sys_str = try std.fmt.allocPrint(allocator, "<|system|>{s}<|end|>", .{system_opt});
        defer allocator.free(sys_str);
        const usr_str = try std.fmt.allocPrint(allocator, "<|user|>{s}<|end|><|assistant|>", .{ptxt});
        defer allocator.free(usr_str);

        const sys_ids = try t.encode(allocator, sys_str);
        defer allocator.free(sys_ids);
        const usr_ids = try t.encode(allocator, usr_str);
        defer allocator.free(usr_ids);
        total_prompt_toks = sys_ids.len + usr_ids.len;

        const min_cap: usize = if (model.cfg.swa > 0) @min(max_seq, model.cfg.swa) else max_seq;
        var cache_dir_owned: ?[]u8 = null;
        defer if (cache_dir_owned) |d| allocator.free(d);
        const resolved_cache_dir: ?[]const u8 = if (!use_cache)
            null
        else if (cache_dir_opt) |cd|
            cd
        else blk: {
            cache_dir_owned = try PrefixCache.defaultCacheDir(allocator);
            break :blk cache_dir_owned;
        };

        var cached_hit = false;
        var cache_path_opt: ?[]u8 = null;
        defer if (cache_path_opt) |cp| allocator.free(cp);

        if (resolved_cache_dir) |cdir| {
            if (sys_ids.len >= 8 and sys_ids.len <= min_cap) {
                const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{model_dir});
                defer allocator.free(st_path);
                if (PrefixCache.statFile(allocator, st_path)) |stamp| {
                    const key = PrefixCache.computeCacheKey(stamp.size, stamp.mtime, &model.cfg, sys_ids);
                    PrefixCache.ensureDir(allocator, cdir);
                    const cpath = try std.fmt.allocPrint(allocator, "{s}/pfx_{s}.hix1kv", .{ cdir, key });
                    cache_path_opt = cpath;
                    cached_hit = try PrefixCache.tryLoad(allocator, &model, cpath, @intCast(sys_ids.len));
                } else |_| {}
            }
        }

        if (cached_hit) {
            cache_status = "hit";
            logits = try model.forward(usr_ids);
        } else if (cache_path_opt) |cpath| {
            try model.forwardNoLogits(sys_ids);
            PrefixCache.save(allocator, &model, cpath, @intCast(sys_ids.len)) catch {};
            cache_status = "miss(saved)";
            logits = try model.forward(usr_ids);
        } else {
            const full_ids = try allocator.alloc(u32, total_prompt_toks);
            defer allocator.free(full_ids);
            @memcpy(full_ids[0..sys_ids.len], sys_ids);
            @memcpy(full_ids[sys_ids.len..], usr_ids);
            logits = try model.forward(full_ids);
        }
    } else {
        try out.print("error: provide --prompt or --prompt-ids or --bench\n", .{});
        return 1;
    }
    const pf_ms = @as(f64, @floatFromInt(nowNs() - t_pf0)) / 1e6;

    if (dump_logits_opt) |dpath| {
        const z = try allocator.dupeSentinel(u8, dpath, 0);
        defer allocator.free(z);
        const f = std.c.fopen(z.ptr, "wb") orelse return error.FileOpenFailed;
        defer _ = std.c.fclose(f);
        const bytes = std.mem.sliceAsBytes(logits);
        _ = std.c.fwrite(bytes.ptr, 1, bytes.len, f);
        try out.print("Dumped {d} f32 logits ({d:.2} ms prefill) -> {s}\n", .{ logits.len, pf_ms, dpath });
        return 0;
    }

    var gen_list: std.ArrayListUnmanaged(u32) = .empty;
    defer gen_list.deinit(allocator);
    var text_list: std.ArrayListUnmanaged(u8) = .empty;
    defer text_list.deinit(allocator);
    const stop_eot: u32 = if (tok_opt) |t| t.ctrl.eot else 65280;
    const stop_end: u32 = if (tok_opt) |t| t.ctrl.end else 65284;

    const DecodeSink = struct {
        allocator: std.mem.Allocator,
        ids: *std.ArrayListUnmanaged(u32),
        text: *std.ArrayListUnmanaged(u8),
        tok: ?*const TokMod.Tokenizer,

        fn onToken(ctx: *@This(), id: u32) anyerror!void {
            try ctx.ids.append(ctx.allocator, id);
            if (ctx.tok) |t| {
                const piece = t.decodePiece(id);
                if (piece.len > 0) try ctx.text.appendSlice(ctx.allocator, piece);
            }
        }
    };
    var sink: DecodeSink = .{
        .allocator = allocator,
        .ids = &gen_list,
        .text = &text_list,
        .tok = if (tok_opt) |*t| t else null,
    };

    const t_dec0 = nowNs();
    if (max_new > 0) {
        const first_tok = ModelMod.Vektor1Model.argmaxLogits(logits);
        try sink.onToken(first_tok);
        if (first_tok != stop_eot and first_tok != stop_end and max_new > 1) {
            try model.prepareGreedyDecode(first_tok, use_graph);
            try model.decodeGreedyPipelined(max_new - 1, stop_eot, stop_end, use_graph, use_pipeline, &sink, DecodeSink.onToken);
        }
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec0)) / 1e6;

    try out.print("ids:", .{});
    for (gen_list.items, 0..) |gid, idx| {
        if (idx > 0) try out.print(",", .{});
        try out.print("{d}", .{gid});
    }
    try out.print("\n", .{});
    if (tok_opt != null) {
        try out.print("text: {s}\n", .{text_list.items});
    }
    const dtoks: f64 = @floatFromInt(gen_list.items.len);
    const dec_tps = if (dec_ms > 0.0) dtoks / (dec_ms / 1000.0) else 0.0;
    try out.print("stats: prefill={d} tok ({d:.2} ms), decode={d} tok ({d:.2} ms, {d:.1} tok/s), graph={s}, pipe={s}, cache={s}\n", .{
        total_prompt_toks, pf_ms, gen_list.items.len, dec_ms, dec_tps,
        if (use_graph) "hipGraph" else "direct",
        if (use_pipeline) "on" else "off",
        cache_status,
    });
    return 0;
}
