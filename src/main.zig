const std = @import("std");
const Hip = @import("hal/hip_thin.zig");
const TokMod = @import("tokenizer/tokenizer.zig");
const ModelMod = @import("model/vektor1.zig");
const KvMod = @import("mem/kv_cache.zig");
const PrefixCache = @import("mem/prefix_cache.zig");

const HSACO_BYTES = @embedFile("vektor1_gfx900_hsaco");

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

fn runSmoke(allocator: std.mem.Allocator, out: *std.Io.Writer, device_id: u32) !void {
    var dev = try Hip.Device.init(allocator, device_id);
    defer dev.deinit();

    const mod = try dev.loadModuleData(HSACO_BYTES);
    defer dev.unloadModule(mod);
    const ping_fn = try dev.getFunction(mod, "hix1_ping");

    var dbuf = try dev.alloc(64);
    defer dev.free(dbuf);
    var magic: u32 = 0xCAFEBABE;
    var p = [_]?*anyopaque{ @ptrCast(&dbuf.ptr), @ptrCast(&magic) };
    try dev.launch(ping_fn, 1, 1, 64, &p);
    try dev.sync();

    var host_out: u32 = 0;
    try dev.dtoh(std.mem.asBytes(&host_out), dbuf);
    if (host_out != magic) return error.PingMismatch;

    try out.print("hix1 --smoke OK: gfx900 Wave64 ping=0x{x:0>8}\n", .{host_out});
    if (dev.metrics()) |m| {
        try out.print("  Vega56 telemetry: sclk={}MHz mclk={}MHz power={}W/{}W edge={}C hotspot={}C hbm={}C fan={}rpm\n", .{
            m.sclk_mhz, m.mclk_mhz, m.power_w, m.power_limit_w, m.temp_edge_c, m.temp_hotspot_c, m.temp_hbm_c, m.fan_rpm,
        });
    }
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
    var use_graph = true;
    var use_cache = true;
    var use_pipeline = true;
    var device_id: u32 = 0;
    var max_seq: u32 = 32768;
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
        } else if (std.mem.eql(u8, a, "--no-graph")) {
            use_graph = false;
        } else if (std.mem.eql(u8, a, "--no-pipeline")) {
            use_pipeline = false;
        } else if (std.mem.eql(u8, a, "--no-cache")) {
            use_cache = false;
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
        } else if (std.mem.eql(u8, a, "--gpu") and i + 1 < args.len) {
            i += 1;
            device_id = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            try out.print(
                "hix1: bare-metal Zig 0.17.0 Vega 56 (gfx900) Wave64 inference engine\n" ++
                    "  --smoke\n" ++
                    "  --model DIR [--tokenizer BLOB] [--prompt TEXT | --prompt-ids 1,2,3] [--max-new 64]\n" ++
                    "  --dump-logits FILE [--bench] [--bench-scale [--skip-ctx]] [--verify-batch]\n" ++
                    "  [--no-graph] [--no-pipeline] [--no-cache] [--cache-dir DIR]\n" ++
                    "  [--max-seq 32768] [--gpu 0]\n",
                .{},
            );
            return 0;
        }
    }

    if (smoke) {
        try runSmoke(allocator, out, device_id);
        return 0;
    }

    const model_dir = model_dir_opt orelse {
        try out.print("error: specify --smoke or --model DIR\n", .{});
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
