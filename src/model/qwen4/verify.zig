const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/device.zig");
const pack_qwen4 = @import("pack.zig");
const pack_qwen4_test = @import("pack_test.zig");
const tokenizer_mod = @import("../../loader/hf_tokenizer.zig");
const runner = @import("runner.zig");

const Qwen4Engine = runner.Qwen4Engine;
const PleStorageMode = runner.PleStorageMode;

fn drainQwen4DeltasForPair(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    id0: u64,
    out0: *std.ArrayList(u32),
    done0: *bool,
    id1: ?u64,
    out1: ?*std.ArrayList(u32),
    done1: ?*bool,
) !void {
    const ds = try eng.takeDeltas(allocator);
    defer allocator.free(ds);
    for (ds) |d| {
        if (d.req_id == id0) {
            if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > out0.items.len) {
                try out0.append(allocator, d.token_id);
            }
            if (d.finished) done0.* = true;
        } else if (id1 != null and d.req_id == id1.?) {
            if (out1) |o1| {
                if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > o1.items.len) {
                    try o1.append(allocator, d.token_id);
                }
            }
            if (done1) |dn1| {
                if (d.finished) dn1.* = true;
            }
        }
    }
}

fn runQwen4PromptAndCollect(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(allocator);
    const id = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var done = false;
    var guard: usize = 0;
    while (!done) {
        if (guard > 4096) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id, &out, &done, null, null, null);
    }
    return try out.toOwnedSlice(allocator);
}

fn runQwen4TwoStaggeredAndCollect(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    p0: []const u32,
    p1: []const u32,
    max_tokens: u32,
    stagger_decode_steps: usize,
) !struct { tok0: []u32, tok1: []u32 } {
    var o0 = std.ArrayList(u32).empty;
    errdefer o0.deinit(allocator);
    var o1 = std.ArrayList(u32).empty;
    errdefer o1.deinit(allocator);

    const id0 = try eng.enqueue(p0, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var d0 = false;
    while (o0.items.len < stagger_decode_steps and !d0) {
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id0, &o0, &d0, null, null, null);
    }
    const id1 = try eng.enqueue(p1, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var d1 = false;
    var guard: usize = 0;
    while (!d0 or !d1) {
        if (guard > 8192) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id0, &o0, &d0, id1, &o1, &d1);
    }
    return .{
        .tok0 = try o0.toOwnedSlice(allocator),
        .tok1 = try o1.toOwnedSlice(allocator),
    };
}

pub fn runTestQwen4E2E(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_e2e");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack", "qwen4_kv_spill.bin" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                util.os.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, tmp_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, tmp_dir);
            util.os.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(tmp_dir);
    }
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);

    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99 };
    var single_gen: [3]u32 = undefined;
    const logits_ram = blk: {
        var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .ram,
        });
        defer eng.deinit();
        if (eng.w.ple_storage != .ram) return error.VerificationFailed;

        const vocab: usize = eng.w.mc.vocab_size;

        // 1. Single-shot prefill on slot 0 -> read FP32 logits + 3 greedy decode steps
        const sl0 = &eng.slots[0];
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        const single_tok0 = try eng.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_single = try allocator.alloc(f32, vocab);
        errdefer allocator.free(logits_single);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_single), eng.scratch.logits);

        single_gen[0] = single_tok0;
        try sl0.history.append(allocator, single_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            single_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }

        // 2. Chunked prefill (chunks [0..3] then [3..5]) on slot 1 -> compare logits + 3 decode steps
        const sl1 = &eng.slots[1];
        try eng.zeroSlotState(sl1);
        sl1.history.clearRetainingCapacity();
        try sl1.history.appendSlice(allocator, &prompt);
        _ = try eng.forwardChunk(sl1, prompt[0..3], 0, false, .{});
        const chunk_tok0 = try eng.forwardChunk(sl1, prompt[3..5], 3, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_chunked = try allocator.alloc(f32, vocab);
        defer allocator.free(logits_chunked);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_chunked), eng.scratch.logits);

        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (logits_single, logits_chunked) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                try out.print("[FAIL] qwen4_e2e_logits: non-finite logit observed\n", .{});
                return error.VerificationFailed;
            }
            const da = @as(f64, a) - @as(f64, b);
            num += da * da;
            den += @as(f64, a) * @as(f64, a);
        }
        const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
        if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0)) {
            try out.print("[FAIL] qwen4_e2e_chunked_vs_single: rel_l2={e:.3} den={e:.3}\n", .{ rel_l2, den });
            return error.VerificationFailed;
        }

        var chunk_gen: [3]u32 = undefined;
        chunk_gen[0] = chunk_tok0;
        try sl1.history.append(allocator, chunk_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl1, sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len], @intCast(5 + step_i - 1), true, .{});
            chunk_gen[step_i] = t;
            try sl1.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();
        sl1.history.clearRetainingCapacity();

        // 3. EngineBackend enqueue/step/takeDeltas check
        const req_id = try eng.backend().enqueue(&prompt, &.{}, .{ .max_tokens = 3, .temperature = 0.0 }, null);
        var sched_gen = std.ArrayList(u32).empty;
        defer sched_gen.deinit(allocator);
        var loops: usize = 0;
        while (eng.backend().hasActiveWork() and loops < 32) : (loops += 1) {
            _ = try eng.backend().step();
            const ds = try eng.backend().takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == req_id) try sched_gen.append(allocator, d.token_id);
            }
        }
        if (sched_gen.items.len == 0 or sched_gen.items[0] != single_gen[0]) {
            try out.print("[FAIL] qwen4_e2e_backend: unexpected generated tokens\n", .{});
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] qwen4_e2e_forward (4L synth, chunk3+2 vs single5 rel_l2={e:.3}, single={d},{d},{d}, chunk={d},{d},{d})\n",
            .{ rel_l2, single_gen[0], single_gen[1], single_gen[2], chunk_gen[0], chunk_gen[1], chunk_gen[2] },
        );

        break :blk logits_single;
    };
    defer allocator.free(logits_ram);

    // 5. Verify disk PLE mode matches RAM PLE mode identically on synthetic 4L pack
    {
        var eng_disk = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .disk,
        });
        defer eng_disk.deinit();
        if (eng_disk.w.ple_storage != .disk) return error.VerificationFailed;

        const sl0 = &eng_disk.slots[0];
        try eng_disk.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);

        var disk_gen: [3]u32 = undefined;
        disk_gen[0] = try eng_disk.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_disk = try allocator.alloc(f32, eng_disk.w.mc.vocab_size);
        defer allocator.free(logits_disk);
        try eng_disk.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_disk), eng_disk.scratch.logits);

        try sl0.history.append(allocator, disk_gen[0]);
        for (1..3) |step_i| {
            const t = try eng_disk.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            disk_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();

        var num_d: f64 = 0.0;
        var den_d: f64 = 0.0;
        for (logits_ram, logits_disk) |a, b| {
            const da = @as(f64, a) - @as(f64, b);
            num_d += da * da;
            den_d += @as(f64, a) * @as(f64, a);
        }
        const disk_rel_l2: f64 = if (den_d > 0.0) @sqrt(num_d / den_d) else @sqrt(num_d);
        if (!(disk_rel_l2 <= 1e-6) or !std.mem.eql(u32, &single_gen, &disk_gen)) {
            try out.print("[FAIL] qwen4_e2e_ple_ram_vs_disk: rel_l2={e:.3} ram={any} disk={any}\n", .{ disk_rel_l2, single_gen, disk_gen });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_e2e_ple_ram_vs_disk (rel_l2={e:.3}, 3/3 tok exact)\n", .{disk_rel_l2});
    }

    // 6. Qwen4 3-tier Radix KV offload (VRAM -> Host RAM -> Disk -> RAM -> VRAM) parity
    {
        const spill_path = try std.fmt.allocPrint(allocator, "{s}/qwen4_kv_spill.bin", .{tmp_dir});
        defer allocator.free(spill_path);

        var p_a: [80]u32 = undefined;
        var p_b: [80]u32 = undefined;
        var p_c: [80]u32 = undefined;
        for (0..80) |i| {
            p_a[i] = @intCast(1 + (i * 17 + 13) % 120);
            p_b[i] = @intCast(1 + (i * 29 + 47) % 120);
            p_c[i] = @intCast(1 + (i * 43 + 89) % 120);
        }

        var eng_kv = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-kv3tier",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 10,
            .kv_offload_ram_slots = 4,
            .kv_offload_disk_path = spill_path,
        });
        defer eng_kv.deinit();

        const tok_a_cold = try runQwen4PromptAndCollect(allocator, eng_kv, &p_a, 4);
        defer allocator.free(tok_a_cold);

        const tok_b = try runQwen4PromptAndCollect(allocator, eng_kv, &p_b, 4);
        defer allocator.free(tok_b);
        const tok_c = try runQwen4PromptAndCollect(allocator, eng_kv, &p_c, 4);
        defer allocator.free(tok_c);

        if (eng_kv.total_kv_offload_demotions == 0 or eng_kv.kv_offload.?.stats.spills_to_disk == 0) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: demotions={d} spills={d}\n", .{
                eng_kv.total_kv_offload_demotions,
                eng_kv.kv_offload.?.stats.spills_to_disk,
            });
            return error.VerificationFailed;
        }

        const hits_before = eng_kv.total_radix_hits;
        const prom_before = eng_kv.total_kv_offload_promotions;
        const saved_before = eng_kv.total_prefill_tokens_saved;
        const tok_a_hot = try runQwen4PromptAndCollect(allocator, eng_kv, &p_a, 4);
        defer allocator.free(tok_a_hot);

        if (eng_kv.total_radix_hits <= hits_before or eng_kv.total_kv_offload_promotions <= prom_before or eng_kv.total_prefill_tokens_saved <= saved_before) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: no hot reload hit (hits={d}->{d}, prom={d}->{d}, saved={d}->{d})\n", .{
                hits_before,
                eng_kv.total_radix_hits,
                prom_before,
                eng_kv.total_kv_offload_promotions,
                saved_before,
                eng_kv.total_prefill_tokens_saved,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, tok_a_cold, tok_a_hot)) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: parity mismatch cold={any} hot={any}\n", .{ tok_a_cold, tok_a_hot });
            return error.VerificationFailed;
        }
        eng_kv.clearRadixCache();
        const kvo = &eng_kv.kv_offload.?;
        if (eng_kv.kv_pager.?.freeBlocksRemaining(0) != 10 or kvo.freeRamSlots() != 4 or kvo.freeDiskSlots() != kvo.max_disk_slots) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: leak vram={d}/10 ram={d}/4 disk={d}/{d}\n", .{
                eng_kv.kv_pager.?.freeBlocksRemaining(0),
                kvo.freeRamSlots(),
                kvo.freeDiskSlots(),
                kvo.max_disk_slots,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_kv_radix_offload_3tier (demotions={d} spills={d} promotions={d} hits={d} saved_tok={d}): exact=true\n", .{
            eng_kv.total_kv_offload_demotions,
            kvo.stats.spills_to_disk,
            eng_kv.total_kv_offload_promotions,
            eng_kv.total_radix_hits,
            eng_kv.total_prefill_tokens_saved,
        });
    }

    // 7. Qwen4 Live Preemption Swap-Out / Swap-In E2E Parity
    {
        var p0: [80]u32 = undefined;
        var p1: [80]u32 = undefined;
        for (0..80) |i| {
            p0[i] = @intCast(1 + (i * 19 + 23) % 120);
            p1[i] = @intCast(1 + (i * 37 + 61) % 120);
        }

        const base = blk: {
            var eng_base = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-e2e-base",
                .ple_storage = .ram,
                .kv_blocks_per_layer = 48,
            });
            defer eng_base.deinit();

            const res = try runQwen4TwoStaggeredAndCollect(allocator, eng_base, &p0, &p1, 20, 5);
            if (eng_base.total_preemptions != 0) {
                allocator.free(res.tok0);
                allocator.free(res.tok1);
                return error.VerificationFailed;
            }
            break :blk res;
        };
        defer allocator.free(base.tok0);
        defer allocator.free(base.tok1);

        var eng_swap = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-swap",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 12,
            .kv_offload_ram_slots = 32,
        });
        defer eng_swap.deinit();

        const swapped = try runQwen4TwoStaggeredAndCollect(allocator, eng_swap, &p0, &p1, 20, 5);
        defer allocator.free(swapped.tok0);
        defer allocator.free(swapped.tok1);

        if (eng_swap.total_preemptions == 0 or eng_swap.total_seq_swaps_out == 0 or eng_swap.total_seq_swaps_in == 0) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: preempts={d} swap_out={d} swap_in={d}\n", .{
                eng_swap.total_preemptions,
                eng_swap.total_seq_swaps_out,
                eng_swap.total_seq_swaps_in,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, base.tok0, swapped.tok0) or !std.mem.eql(u32, base.tok1, swapped.tok1)) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: token mismatch vs unpreempted baseline\n", .{});
            return error.VerificationFailed;
        }
        eng_swap.clearRadixCache();
        const kvo_sw = &eng_swap.kv_offload.?;
        if (eng_swap.kv_pager.?.freeBlocksRemaining(0) != 12 or kvo_sw.freeRamSlots() != 32) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: leak vram={d}/12 ram={d}/32\n", .{
                eng_swap.kv_pager.?.freeBlocksRemaining(0),
                kvo_sw.freeRamSlots(),
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_kv_live_preempt_swap (preempts={d} swaps_out={d} swaps_in={d} ram_free={d}/32): exact=true\n", .{
            eng_swap.total_preemptions,
            eng_swap.total_seq_swaps_out,
            eng_swap.total_seq_swaps_in,
            kvo_sw.freeRamSlots(),
        });
    }

    // 8. Combined MoE Expert Offload + KV Offload sharing async q_copy queue
    {
        var p_a: [80]u32 = undefined;
        var p_b: [80]u32 = undefined;
        for (0..80) |i| {
            p_a[i] = @intCast(1 + (i * 11 + 5) % 120);
            p_b[i] = @intCast(1 + (i * 31 + 71) % 120);
        }

        const cold_a = blk: {
            var eng_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .served_model_name = "qwen4-e2e-comb-ref",
                .ple_storage = .ram,
                .kv_blocks_per_layer = 24,
            });
            defer eng_ref.deinit();
            break :blk try runQwen4PromptAndCollect(allocator, eng_ref, &p_a, 4);
        };
        defer allocator.free(cold_a);

        var eng_comb = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-comb",
            .ple_storage = .ram,
            .moe_offload_vram_slots_per_layer = 6,
            .moe_offload_ram_slots_per_layer = 16,
            .moe_lookahead = true,
            .kv_blocks_per_layer = 8,
            .kv_offload_ram_slots = 16,
        });
        defer eng_comb.deinit();

        const tok_a1 = try runQwen4PromptAndCollect(allocator, eng_comb, &p_a, 4);
        defer allocator.free(tok_a1);
        const tok_b = try runQwen4PromptAndCollect(allocator, eng_comb, &p_b, 4);
        defer allocator.free(tok_b);
        var p_c: [80]u32 = undefined;
        for (0..80) |i| p_c[i] = @intCast(1 + (i * 53 + 97) % 120);
        const tok_c = try runQwen4PromptAndCollect(allocator, eng_comb, &p_c, 4);
        defer allocator.free(tok_c);
        const tok_a2 = try runQwen4PromptAndCollect(allocator, eng_comb, &p_a, 4);
        defer allocator.free(tok_a2);

        const ep_stats = eng_comb.w.expert_pager.?.snapshotStats();
        if (ep_stats.misses_h2d == 0 or ep_stats.evictions_clean == 0 or
            eng_comb.total_kv_offload_demotions == 0 or eng_comb.total_kv_offload_promotions == 0)
        {
            try out.print("[FAIL] qwen4_combined_moe_and_kv_offload: moe_miss={d} moe_evict={d} kv_demote={d} kv_prom={d}\n", .{
                ep_stats.misses_h2d,
                ep_stats.evictions_clean,
                eng_comb.total_kv_offload_demotions,
                eng_comb.total_kv_offload_promotions,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, cold_a, tok_a1) or !std.mem.eql(u32, cold_a, tok_a2)) {
            try out.print("[FAIL] qwen4_combined_moe_and_kv_offload: parity mismatch ref={any} a1={any} a2={any}\n", .{ cold_a, tok_a1, tok_a2 });
            return error.VerificationFailed;
        }
        eng_comb.clearRadixCache();
        if (eng_comb.kv_pager.?.freeBlocksRemaining(0) != 8 or eng_comb.kv_offload.?.freeRamSlots() != 16) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_combined_moe_and_kv_offload (moe_miss={d} moe_evict={d} kv_demote={d} kv_prom={d}): exact=true\n", .{
            ep_stats.misses_h2d,
            ep_stats.evictions_clean,
            eng_comb.total_kv_offload_demotions,
            eng_comb.total_kv_offload_promotions,
        });
    }

    // 9. Prefill m >= 8 + MoE expert waves vs chunked m=4 baseline (catches GEMM / fast-GDN / router / wave drift)
    {
        const prompt16 = [_]u32{ 5, 19, 42, 7, 99, 13, 64, 28, 3, 111, 55, 81, 12, 47, 90, 23 };
        const logits_base = blk_ref: {
            var eng_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 64,
                .max_chunk = 4,
                .max_active_seqs = 1,
                .served_model_name = "qwen4-e2e-m4-ref",
                .ple_storage = .ram,
            });
            defer eng_ref.deinit();

            const sl = &eng_ref.slots[0];
            try eng_ref.zeroSlotState(sl);
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(allocator, &prompt16);

            _ = try eng_ref.forwardChunk(sl, prompt16[0..4], 0, false, .{});
            _ = try eng_ref.forwardChunk(sl, prompt16[4..8], 4, false, .{});
            _ = try eng_ref.forwardChunk(sl, prompt16[8..12], 8, false, .{});
            const tok0 = try eng_ref.forwardChunk(sl, prompt16[12..16], 12, true, .{ .max_tokens = 3, .temperature = 0.0 });
            const lref = try allocator.alloc(f32, eng_ref.w.mc.vocab_size);
            errdefer allocator.free(lref);
            try eng_ref.scratch_arena.copyOut(device, std.mem.sliceAsBytes(lref), eng_ref.scratch.logits);

            var gen_ref: [3]u32 = undefined;
            gen_ref[0] = tok0;
            try sl.history.append(allocator, tok0);
            for (1..3) |si| {
                const cur = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
                const t = try eng_ref.forwardChunk(sl, cur, @intCast(16 + si - 1), true, .{});
                gen_ref[si] = t;
                try sl.history.append(allocator, t);
            }
            sl.history.clearRetainingCapacity();
            break :blk_ref .{ .logits = lref, .gen = gen_ref };
        };
        defer allocator.free(logits_base.logits);

        var eng_m16 = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 32,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-m16-waves",
            .ple_storage = .ram,
            .moe_offload_vram_slots_per_layer = 4,
            .moe_offload_ram_slots_per_layer = 16,
        });
        defer eng_m16.deinit();

        // Direct kernel parity check: dense_gemm vs dense_gemv on M=32, N=640, K=2048 (multi-block N)
        {
            const M: u32 = 32;
            const N: u32 = 640;
            const K: u32 = eng_m16.w.mc.hidden_size;
            const x_host = try allocator.alloc(u16, @as(usize, M) * K);
            defer allocator.free(x_host);
            for (x_host, 0..) |*v, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 37)) - 18)) * 0.05;
                v.* = @bitCast(@as(f16, @floatCast(f)));
            }
            try eng_m16.scratch_arena.copyIn(device, eng_m16.scratch.blk_in, std.mem.sliceAsBytes(x_host));
            const w_va = eng_m16.w.final_hc_up.va;
            const gv_args = abi.Hix2DenseGemvArgs{
                .x_va = eng_m16.scratch.blk_in.va,
                .w_va = w_va,
                .out_f16_va = eng_m16.scratch.ple_key.va,
                .out_f32_va = 0,
                .m_tokens = M,
                .n_rows = N,
                .k_cols = K,
                .use_slc = 0,
            };
            const gm_args = abi.Hix2DenseGemmF16Args{
                .x_va = eng_m16.scratch.blk_in.va,
                .w_va = w_va,
                .out_f16_va = eng_m16.scratch.r_out.va,
                .out_f32_va = 0,
                .m_tokens = M,
                .n_rows = N,
                .k_cols = K,
                .pad = 0,
            };
            try device.submitKernel(q, eng_m16.k.dense_gemv, .{ (N + 1) / 2, M, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv_args), null);
            try device.submitKernel(q, eng_m16.k.dense_gemm, .{ (N + 63) / 64, (M + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gm_args), null);
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const o_v = try allocator.alloc(u16, @as(usize, M) * N);
            defer allocator.free(o_v);
            const o_m = try allocator.alloc(u16, @as(usize, M) * N);
            defer allocator.free(o_m);
            try eng_m16.scratch_arena.copyOut(device, std.mem.sliceAsBytes(o_v), eng_m16.scratch.ple_key);
            try eng_m16.scratch_arena.copyOut(device, std.mem.sliceAsBytes(o_m), eng_m16.scratch.r_out);
            var max_diff: f32 = 0.0;
            for (o_v[0 .. @as(usize, M) * N], o_m[0 .. @as(usize, M) * N]) |a, b| {
                const fa: f32 = @floatCast(@as(f16, @bitCast(a)));
                const fb: f32 = @floatCast(@as(f16, @bitCast(b)));
                const df = @abs(fa - fb);
                if (!std.math.isFinite(df)) {
                    try out.print("[FAIL] qwen4_dense_gemm_vs_gemv: non-finite diff\n", .{});
                    return error.VerificationFailed;
                }
                if (df > max_diff) max_diff = df;
            }
            if (max_diff > 2.0e-3) {
                try out.print("[FAIL] qwen4_dense_gemm_vs_gemv(M={d}, N={d}, K={d}): max_diff={e:.3}\n", .{ M, N, K, max_diff });
                return error.VerificationFailed;
            }
            try out.print("[PASS] qwen4_dense_gemm_vs_gemv (M={d}, N={d}, K={d}, max_diff={e:.3})\n", .{ M, N, K, max_diff });
        }

        // Direct kernel parity check: hix2_v5_gemv_a8_k4 vs hix2_v5_gemv_a8 on 4bpw weight (N=512, K=2048, m=1)
        {
            const lw0 = eng_m16.w.layers[0];
            const sh_w = lw0.moe.sh_gate;
            const K: u32 = sh_w.desc0.k_cols;
            const N: u32 = sh_w.desc0.r_total;
            const g_r: u32 = (N + 63) / 64;
            const x_host = try allocator.alloc(u16, K);
            defer allocator.free(x_host);
            for (x_host, 0..) |*v, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 41)) - 20)) * 0.03;
                v.* = @bitCast(@as(f16, @floatCast(f)));
            }
            try eng_m16.scratch_arena.copyIn(device, eng_m16.scratch.blk_in, std.mem.sliceAsBytes(x_host));

            const fq = abi.Hix2FwhtQuantI8Args{
                .x_va = eng_m16.scratch.blk_in.va,
                .inv_col_scale_va = sh_w.desc0.inv_col_scale_va,
                .experts_desc_va = 0,
                .router_ids_va = 0,
                .out_i8_va = eng_m16.scratch.x_i8.va,
                .out_sc_va = eng_m16.scratch.x_sc.va,
                .n_rows = 1,
                .x_src_div = 1,
                .expert_mod = 1,
                .k_cols = K,
                .rot_in = sh_w.desc0.rot_in,
                .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                .gate_cap = 0.0,
                .up_cap = 0.0,
                .col_off = sh_w.desc0.col_off,
                .seed = abi.HIX2_SEED_COL,
            };
            const v_ref = abi.Hix2V5GemvA8Args{
                .x_i8_va = eng_m16.scratch.x_i8.va,
                .x_sc_va = eng_m16.scratch.x_sc.va,
                .desc_va = sh_w.descs.va,
                .router_ids_va = 0,
                .out_va = eng_m16.scratch.r_out.va,
                .m_tokens = 1,
                .out_stride = N,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 1,
            };
            const v_k4 = abi.Hix2V5GemvA8Args{
                .x_i8_va = eng_m16.scratch.x_i8.va,
                .x_sc_va = eng_m16.scratch.x_sc.va,
                .desc_va = sh_w.descs.va,
                .router_ids_va = 0,
                .out_va = eng_m16.scratch.sh_out.va,
                .m_tokens = 1,
                .out_stride = N,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 1,
            };
            try device.submitKernel(q, eng_m16.k.v5_fwht_quant, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq), null);
            try device.submitKernel(q, eng_m16.k.v5_gemv_a8, .{ g_r, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&v_ref), null);
            try device.submitKernel(q, eng_m16.k.v5_gemv_a8_k4, .{ g_r, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&v_k4), null);
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            const o_ref = try allocator.alloc(u16, N);
            defer allocator.free(o_ref);
            const o_k4 = try allocator.alloc(u16, N);
            defer allocator.free(o_k4);
            try eng_m16.scratch_arena.copyOut(device, std.mem.sliceAsBytes(o_ref), .{ .va = eng_m16.scratch.r_out.va, .offset = eng_m16.scratch.r_out.offset, .size = N * 2 });
            try eng_m16.scratch_arena.copyOut(device, std.mem.sliceAsBytes(o_k4), .{ .va = eng_m16.scratch.sh_out.va, .offset = eng_m16.scratch.sh_out.offset, .size = N * 2 });
            var max_diff_k4: f32 = 0.0;
            for (o_ref, o_k4) |a, b| {
                const fa: f32 = @floatCast(@as(f16, @bitCast(a)));
                const fb: f32 = @floatCast(@as(f16, @bitCast(b)));
                const df = @abs(fa - fb);
                if (df > max_diff_k4) max_diff_k4 = df;
            }
            if (max_diff_k4 != 0.0) {
                try out.print("[FAIL] qwen4_v5_gemv_k4_exact(N={d}, K={d}): max_diff={e:.3}\n", .{ N, K, max_diff_k4 });
                return error.VerificationFailed;
            }
            try out.print("[PASS] qwen4_v5_gemv_k4_exact (N={d}, K={d}, max_diff={e:.3})\n", .{ N, K, max_diff_k4 });
        }

        // Direct kernel parity check: hix2_qwen4_hc_down_silu_inj_k4_f16 vs hix2_qwen4_hc_down_silu_inj_f16 (R_hc=256, HC=4, K=2048, m=1)
        {
            const R_hc: u32 = 256;
            const HC: u32 = 4;
            const K: u32 = 2048;
            const x_h = try allocator.alloc(u16, K);
            defer allocator.free(x_h);
            const dw_h = try allocator.alloc(u16, @as(usize, R_hc) * K);
            defer allocator.free(dw_h);
            const iw_h = try allocator.alloc(u16, @as(usize, HC) * K);
            defer allocator.free(iw_h);
            for (x_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 31)) - 15)) * 0.03)));
            for (dw_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 23)) - 11)) * 0.01)));
            for (iw_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 19)) - 9)) * 0.02)));

            const b_x = try device.allocMem(0, K * 2, mem_kind);
            defer device.freeMem(b_x);
            const b_dw = try device.allocMem(0, @as(usize, R_hc) * K * 2, mem_kind);
            defer device.freeMem(b_dw);
            const b_iw = try device.allocMem(0, @as(usize, HC) * K * 2, mem_kind);
            defer device.freeMem(b_iw);
            const b_u_ref = try device.allocMem(0, R_hc * 2, mem_kind);
            defer device.freeMem(b_u_ref);
            const b_i_ref = try device.allocMem(0, HC * 2, mem_kind);
            defer device.freeMem(b_i_ref);
            const b_u_k4 = try device.allocMem(0, R_hc * 2, mem_kind);
            defer device.freeMem(b_u_k4);
            const b_i_k4 = try device.allocMem(0, HC * 2, mem_kind);
            defer device.freeMem(b_i_k4);

            try device.copyH2D(b_x, 0, std.mem.sliceAsBytes(x_h));
            try device.copyH2D(b_dw, 0, std.mem.sliceAsBytes(dw_h));
            try device.copyH2D(b_iw, 0, std.mem.sliceAsBytes(iw_h));

            const dsi_ref = abi.Hix2Qwen4HcDownSiluInjArgs{
                .s_hat_va = b_x.va,
                .down_w_va = b_dw.va,
                .inj_w_va = b_iw.va,
                .hc_u_out_va = b_u_ref.va,
                .hc_inj_out_va = b_i_ref.va,
                .m_tokens = 1,
                .r_hc = R_hc,
                .hc_count = HC,
                .hch_cols = K,
                .inv_hc = 0.25,
                .pad = 0,
            };
            var dsi_k4 = dsi_ref;
            dsi_k4.hc_u_out_va = b_u_k4.va;
            dsi_k4.hc_inj_out_va = b_i_k4.va;

            try device.submitKernel(q, eng_m16.k.hc_down_silu_inj, .{ (R_hc + HC + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dsi_ref), null);
            try device.submitKernel(q, eng_m16.k.hc_down_silu_inj_k4, .{ R_hc + HC, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dsi_k4), null);
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            var u_ref: [R_hc]u16 = undefined;
            var u_k4: [R_hc]u16 = undefined;
            var i_ref: [HC]u16 = undefined;
            var i_k4: [HC]u16 = undefined;
            try device.copyD2H(std.mem.sliceAsBytes(&u_ref), b_u_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&u_k4), b_u_k4, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&i_ref), b_i_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&i_k4), b_i_k4, 0);

            var max_diff_hc: f32 = 0.0;
            for (u_ref, u_k4) |a, b| {
                const df = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
                if (df > max_diff_hc) max_diff_hc = df;
            }
            for (i_ref, i_k4) |a, b| {
                const df = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
                if (df > max_diff_hc) max_diff_hc = df;
            }
            if (!std.math.isFinite(max_diff_hc) or max_diff_hc > 2.0e-3) {
                try out.print("[FAIL] qwen4_hc_down_k4_exact: max_diff={e:.3}\n", .{max_diff_hc});
                return error.VerificationFailed;
            }
            try out.print("[PASS] qwen4_hc_down_k4_exact (R={d}, HC={d}, K={d}, max_diff={e:.3})\n", .{ R_hc, HC, K, max_diff_hc });
        }

        // Direct kernel parity check: hix2_qwen4_router_logits_w64_f32 + topk8_from_logits vs hix2_qwen4_router_topk8_f32 (H=2048, n_exp=256, top_k=8, m=1)
        {
            const H_r: u32 = 2048;
            const n_exp: u32 = 256;
            const top_k: u32 = 8;
            const x_h = try allocator.alloc(u16, H_r);
            defer allocator.free(x_h);
            const w_h = try allocator.alloc(u16, @as(usize, n_exp) * H_r);
            defer allocator.free(w_h);
            for (x_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 29)) - 14)) * 0.04)));
            for (w_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast((idx * 7 + idx / H_r) % 37)) - 18)) * 0.02)));

            const b_x = try device.allocMem(0, H_r * 2, mem_kind);
            defer device.freeMem(b_x);
            const b_w = try device.allocMem(0, @as(usize, n_exp) * H_r * 2, mem_kind);
            defer device.freeMem(b_w);
            const b_log = try device.allocMem(0, n_exp * 4, mem_kind);
            defer device.freeMem(b_log);
            const b_ids_ref = try device.allocMem(0, top_k * 4, mem_kind);
            defer device.freeMem(b_ids_ref);
            const b_wts_ref = try device.allocMem(0, top_k * 4, mem_kind);
            defer device.freeMem(b_wts_ref);
            const b_ids_w64 = try device.allocMem(0, top_k * 4, mem_kind);
            defer device.freeMem(b_ids_w64);
            const b_wts_w64 = try device.allocMem(0, top_k * 4, mem_kind);
            defer device.freeMem(b_wts_w64);

            try device.copyH2D(b_x, 0, std.mem.sliceAsBytes(x_h));
            try device.copyH2D(b_w, 0, std.mem.sliceAsBytes(w_h));

            const ra_ref = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = b_x.va,
                .gate_w_va = b_w.va,
                .out_ids_va = b_ids_ref.va,
                .out_weights_va = b_wts_ref.va,
                .out_ids_mirror_va = 0,
                .m_tokens = 1,
                .hidden_size = H_r,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = 1,
                .pad = 0,
            };
            const rw64 = abi.Hix2Qwen4RouterLogitsW64Args{
                .x_va = b_x.va,
                .gate_w_va = b_w.va,
                .out_logits_va = b_log.va,
                .m_tokens = 1,
                .hidden_size = H_r,
                .num_experts = n_exp,
                .use_slc = 1,
            };
            const rfl = abi.Hix2Qwen4RouterFromLogitsArgs{
                .logits_va = b_log.va,
                .out_ids_va = b_ids_w64.va,
                .out_weights_va = b_wts_w64.va,
                .out_ids_mirror_va = 0,
                .m_tokens = 1,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = 1,
            };
            try device.submitKernel(q, eng_m16.k.router_topk8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra_ref), null);
            try device.submitKernel(q, eng_m16.k.router_logits_w64, .{ (n_exp + 3) / 4, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rw64), null);
            try device.submitBarrier(q, &.{}, null);
            try device.submitKernel(q, eng_m16.k.router_from_logits, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&rfl), null);
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            var ids_ref: [top_k]u32 = undefined;
            var ids_w64: [top_k]u32 = undefined;
            var wts_ref: [top_k]f32 = undefined;
            var wts_w64: [top_k]f32 = undefined;
            try device.copyD2H(std.mem.sliceAsBytes(&ids_ref), b_ids_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&ids_w64), b_ids_w64, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&wts_ref), b_wts_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(&wts_w64), b_wts_w64, 0);

            var max_diff_wt: f32 = 0.0;
            for (0..top_k) |ki| {
                if (ids_ref[ki] != ids_w64[ki]) {
                    try out.print("[FAIL] qwen4_router_w64_exact: id mismatch at k={d}: ref={d} vs w64={d}\n", .{ ki, ids_ref[ki], ids_w64[ki] });
                    return error.VerificationFailed;
                }
                const df = @abs(wts_ref[ki] - wts_w64[ki]);
                if (df > max_diff_wt) max_diff_wt = df;
            }
            if (max_diff_wt != 0.0) {
                try out.print("[FAIL] qwen4_router_w64_exact: max_diff_wt={e:.3}\n", .{max_diff_wt});
                return error.VerificationFailed;
            }
            try out.print("[PASS] qwen4_router_w64_exact (H={d}, n_exp={d}, top_k={d}, max_diff_wt={e:.3})\n", .{ H_r, n_exp, top_k, max_diff_wt });
        }

        // Direct kernel parity check: hix2_qwen4_gdn_recurrence_m1_f32 vs hix2_qwen4_gdn_recurrence_f32 (h_k=4, h_v=8, d=128, m=1)
        {
            const h_k: u32 = 4;
            const h_v: u32 = 8;
            const d: u32 = 128;
            const qkv_len: usize = @as(usize, 2 * h_k + h_v) * d;
            const st_len: usize = @as(usize, h_v) * d * d;
            const qkv_h = try allocator.alloc(u16, qkv_len);
            defer allocator.free(qkv_h);
            const ab_h = try allocator.alloc(u16, h_v);
            defer allocator.free(ab_h);
            const alog_h = try allocator.alloc(f32, h_v);
            defer allocator.free(alog_h);
            const st_h = try allocator.alloc(f32, st_len);
            defer allocator.free(st_h);

            for (qkv_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 33)) - 16)) * 0.04)));
            for (ab_h, 0..) |*v, idx| v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 3)) * 0.15)));
            for (alog_h, 0..) |*v, idx| v.* = -0.25 + @as(f32, @floatFromInt(idx)) * 0.05;
            for (st_h, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 27)) - 13)) * 0.02;

            const b_qkv = try device.allocMem(0, qkv_len * 2, mem_kind);
            defer device.freeMem(b_qkv);
            const b_a = try device.allocMem(0, h_v * 2, mem_kind);
            defer device.freeMem(b_a);
            const b_alog = try device.allocMem(0, h_v * 4, mem_kind);
            defer device.freeMem(b_alog);
            const b_st_ref = try device.allocMem(0, st_len * 4, mem_kind);
            defer device.freeMem(b_st_ref);
            const b_st_m1 = try device.allocMem(0, st_len * 4, mem_kind);
            defer device.freeMem(b_st_m1);
            const b_y_ref = try device.allocMem(0, @as(usize, h_v) * d * 4, mem_kind);
            defer device.freeMem(b_y_ref);
            const b_y_m1 = try device.allocMem(0, @as(usize, h_v) * d * 4, mem_kind);
            defer device.freeMem(b_y_m1);

            try device.copyH2D(b_qkv, 0, std.mem.sliceAsBytes(qkv_h));
            try device.copyH2D(b_a, 0, std.mem.sliceAsBytes(ab_h));
            try device.copyH2D(b_alog, 0, std.mem.sliceAsBytes(alog_h));
            try device.copyH2D(b_st_ref, 0, std.mem.sliceAsBytes(st_h));
            try device.copyH2D(b_st_m1, 0, std.mem.sliceAsBytes(st_h));

            const gra_ref = abi.Hix2Qwen4GdnRecurrenceArgs{
                .qkv_va = b_qkv.va,
                .a_va = b_a.va,
                .b_va = b_a.va,
                .a_log_va = b_alog.va,
                .dt_bias_va = b_a.va,
                .state_io_va = b_st_ref.va,
                .y_raw_va = b_y_ref.va,
                .m_tokens = 1,
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d,
                .update_state = 1,
                .eps = 1.0e-6,
                .q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d))),
                .pad = 0,
            };
            var gra_m1 = gra_ref;
            gra_m1.state_io_va = b_st_m1.va;
            gra_m1.y_raw_va = b_y_m1.va;

            try device.submitKernel(q, eng_m16.k.gdn_recurrence, .{ h_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_ref), null);
            try device.submitKernel(q, eng_m16.k.gdn_recurrence_m1, .{ h_v, 16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_m1), null);
            try device.submitBarrier(q, &.{}, sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            const y_ref = try allocator.alloc(f32, @as(usize, h_v) * d);
            defer allocator.free(y_ref);
            const y_m1 = try allocator.alloc(f32, @as(usize, h_v) * d);
            defer allocator.free(y_m1);
            const st_ref = try allocator.alloc(f32, st_len);
            defer allocator.free(st_ref);
            const st_m1 = try allocator.alloc(f32, st_len);
            defer allocator.free(st_m1);

            try device.copyD2H(std.mem.sliceAsBytes(y_ref), b_y_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(y_m1), b_y_m1, 0);
            try device.copyD2H(std.mem.sliceAsBytes(st_ref), b_st_ref, 0);
            try device.copyD2H(std.mem.sliceAsBytes(st_m1), b_st_m1, 0);

            var max_diff_gdn: f32 = 0.0;
            for (y_ref, y_m1) |a, b| {
                const df = @abs(a - b);
                if (df > max_diff_gdn) max_diff_gdn = df;
            }
            for (st_ref, st_m1) |a, b| {
                const df = @abs(a - b);
                if (df > max_diff_gdn) max_diff_gdn = df;
            }
            if (max_diff_gdn != 0.0) {
                try out.print("[FAIL] qwen4_gdn_m1_exact: max_diff={e:.3}\n", .{max_diff_gdn});
                return error.VerificationFailed;
            }
            try out.print("[PASS] qwen4_gdn_m1_exact (hv={d}, d={d}, max_diff={e:.3})\n", .{ h_v, d, max_diff_gdn });
        }

        const sl = &eng_m16.slots[0];
        try eng_m16.zeroSlotState(sl);
        sl.history.clearRetainingCapacity();
        try sl.history.appendSlice(allocator, &prompt16);

        var gen16: [3]u32 = undefined;
        gen16[0] = try eng_m16.forwardChunk(sl, &prompt16, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits16 = try allocator.alloc(f32, eng_m16.w.mc.vocab_size);
        defer allocator.free(logits16);
        try eng_m16.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits16), eng_m16.scratch.logits);

        try sl.history.append(allocator, gen16[0]);
        for (1..3) |si| {
            const cur = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            const t = try eng_m16.forwardChunk(sl, cur, @intCast(16 + si - 1), true, .{});
            gen16[si] = t;
            try sl.history.append(allocator, t);
        }
        sl.history.clearRetainingCapacity();

        var num16: f64 = 0.0;
        var den16: f64 = 0.0;
        for (logits_base.logits, logits16) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                try out.print("[FAIL] qwen4_prefill_m16_waves: non-finite logit observed\n", .{});
                return error.VerificationFailed;
            }
            const da = @as(f64, a) - @as(f64, b);
            num16 += da * da;
            den16 += @as(f64, a) * @as(f64, a);
        }
        const rel16: f64 = if (den16 > 0.0) @sqrt(num16 / den16) else @sqrt(num16);
        if (!(rel16 <= 5e-3) or !std.math.isFinite(rel16) or !(den16 > 0.0) or !std.mem.eql(u32, &logits_base.gen, &gen16)) {
            try out.print(
                "[FAIL] qwen4_prefill_m16_waves: rel_l2={e:.3} den={e:.3} m4={any} m16={any}\n",
                .{ rel16, den16, logits_base.gen, gen16 },
            );
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_prefill_m16_waves (m16 waves vs 4x4 rel_l2={e:.3}, 3/3 tok exact)\n", .{rel16});
    }
    try out.flush();
}

pub fn runRealQwen4Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    out: anytype,
) !void {
    var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = max_seq_len,
        .max_chunk = max_chunk,
        .max_active_seqs = 2,
        .ple_storage = ple_storage,
    });
    defer eng.deinit();

    const total_vram_mb = (eng.w.weights_arena.offset + eng.state_arena.offset + eng.scratch_arena.offset) / (1024 * 1024);
    const ple_shards: usize = if (eng.w.num_ple_layers > 0) @intCast(eng.w.mc.split_ngram_parts) else 0;
    const ple_mib: u64 = eng.w.ple_total_bytes / (1024 * 1024);
    try out.print("[REAL] Qwen4-35B-A3B loaded: layers={d} vocab={d} experts={d} ple_shards={d} ple_storage={s} ple_mib={d} total_vram={d} MiB\n", .{
        eng.w.layers.len,
        eng.w.mc.vocab_size,
        eng.w.mc.n_routed_experts,
        ple_shards,
        @tagName(eng.w.ple_storage),
        ple_mib,
        total_vram_mb,
    });
    try out.flush();

    var opt_tok: ?tokenizer_mod.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();

    const fallback_p1 = [_]u32{ 760, 6511, 314, 9338, 369 }; // "The capital of France is"
    var owned_p1: ?[]u32 = null;
    defer if (owned_p1) |p| allocator.free(p);
    var p1_ids: []const u32 = &fallback_p1;

    const p1_text = "The capital of France is";
    const chat_text = "<|im_start|>user\nWhat is 15 * 17? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n";
    if (opt_tok) |*tok| {
        const enc1 = try tok.encode(allocator, p1_text, false);
        owned_p1 = enc1;
        p1_ids = enc1;
        const dec1 = try tok.decode(allocator, enc1, false);
        defer allocator.free(dec1);
        if (!std.mem.eql(u8, dec1, p1_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (p1): got '{s}'\n", .{dec1});
            return error.VerificationFailed;
        }
        const enc_c = try tok.encode(allocator, chat_text, false);
        defer allocator.free(enc_c);
        const dec_c = try tok.decode(allocator, enc_c, false);
        defer allocator.free(dec_c);
        if (!std.mem.eql(u8, dec_c, chat_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (chat): got '{s}'\n", .{dec_c});
            return error.VerificationFailed;
        }
        try out.print("[REAL_TOK] prompt=\"{s}\" ids=[", .{p1_text});
        for (enc1, 0..) |tid, i| {
            if (i > 0) try out.print(",", .{});
            try out.print("{d}", .{tid});
        }
        try out.print("]\n", .{});
        try out.flush();
    }

    const vocab: usize = eng.w.mc.vocab_size;
    const gen_n: usize = 16;
    var gen1: [16]u32 = undefined;

    // 1. Single-pass prefill + 16 greedy decode steps on slot 0
    const sl0 = &eng.slots[0];
    try eng.zeroSlotState(sl0);
    sl0.history.clearRetainingCapacity();
    try sl0.history.appendSlice(allocator, p1_ids);

    const t_pf0 = util.common.nowNs();
    gen1[0] = try eng.forwardChunk(sl0, p1_ids, 0, true, .{});
    const t_pf1 = util.common.nowNs();
    const pf_ms: f64 = @as(f64, @floatFromInt(t_pf1 - t_pf0)) / 1.0e6;

    const logits_single = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_single);
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_single), eng.scratch.logits);

    try sl0.history.append(allocator, gen1[0]);
    const t_dc0 = util.common.nowNs();
    for (1..gen_n) |step_i| {
        const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
        const t = try eng.forwardChunk(sl0, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        gen1[step_i] = t;
        try sl0.history.append(allocator, t);
    }
    const t_dc1 = util.common.nowNs();
    const dc_ms: f64 = @as(f64, @floatFromInt(t_dc1 - t_dc0)) / 1.0e6;
    const ms_per_tok: f64 = dc_ms / @as(f64, @floatFromInt(gen_n - 1));
    const tok_s: f64 = 1000.0 / ms_per_tok;

    const dec_gen1: ?[]u8 = if (opt_tok) |*tok| try tok.decode(allocator, &gen1, false) else null;
    defer if (dec_gen1) |d| allocator.free(d);
    try out.print("[PASS] real_qwen4_gen (16 tok, prefill={d:.2} ms, decode={d:.2} ms/tok {d:.2} tok/s): ids=[", .{
        pf_ms, ms_per_tok, tok_s,
    });
    for (gen1, 0..) |tid, i| {
        if (i > 0) try out.print(",", .{});
        try out.print("{d}", .{tid});
    }
    try out.print("] text=\"{s}\"\n", .{dec_gen1 orelse "<no-tokenizer>"});
    try out.flush();

    // 2. Chunked prefill parity ([0..split], [split..]) on slot 1
    const split: usize = @min(@as(usize, 3), p1_ids.len - 1);
    const sl1 = &eng.slots[1];
    try eng.zeroSlotState(sl1);
    sl1.history.clearRetainingCapacity();
    try sl1.history.appendSlice(allocator, p1_ids);
    _ = try eng.forwardChunk(sl1, p1_ids[0..split], 0, false, .{});
    var chunk_gen: [4]u32 = undefined;
    chunk_gen[0] = try eng.forwardChunk(sl1, p1_ids[split..], @intCast(split), true, .{});
    const logits_chunked = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_chunked);
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_chunked), eng.scratch.logits);

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (logits_single, logits_chunked) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] real_qwen4_logits: non-finite logit observed\n", .{});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        num += da * da;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    try sl1.history.append(allocator, chunk_gen[0]);
    for (1..chunk_gen.len) |step_i| {
        const cur = sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len];
        const t = try eng.forwardChunk(sl1, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        chunk_gen[step_i] = t;
        try sl1.history.append(allocator, t);
    }
    if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0) or !std.mem.eql(u32, gen1[0..4], &chunk_gen)) {
        try out.print(
            "[FAIL] real_qwen4_chunk_parity: rel_l2={e:.3} den={e:.3} single={d},{d},{d},{d} chunk={d},{d},{d},{d}\n",
            .{ rel_l2, den, gen1[0], gen1[1], gen1[2], gen1[3], chunk_gen[0], chunk_gen[1], chunk_gen[2], chunk_gen[3] },
        );
        return error.VerificationFailed;
    }
    try out.print("[PASS] real_qwen4_chunk_parity (chunk{d}+{d} vs single{d} rel_l2={e:.3}, 4/4 tok exact)\n", .{
        split, p1_ids.len - split, p1_ids.len, rel_l2,
    });
    try out.flush();

    // 3. Optional ChatML arithmetic sanity check (if tokenizer is present)
    if (opt_tok) |*tok| {
        const c_ids = try tok.encode(allocator, chat_text, false);
        defer allocator.free(c_ids);
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, c_ids);

        var chat_gen = std.ArrayList(u32).empty;
        defer chat_gen.deinit(allocator);
        const first_c = try eng.forwardChunk(sl0, c_ids, 0, true, .{});
        if (!tok.isEos(first_c) and !eng.w.mc.isEosToken(first_c)) {
            try chat_gen.append(allocator, first_c);
            try sl0.history.append(allocator, first_c);
            for (1..24) |step_i| {
                const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
                const t = try eng.forwardChunk(sl0, cur, @intCast(c_ids.len + step_i - 1), true, .{});
                if (tok.isEos(t) or eng.w.mc.isEosToken(t)) break;
                try chat_gen.append(allocator, t);
                try sl0.history.append(allocator, t);
            }
        }
        const chat_out = try tok.decode(allocator, chat_gen.items, true);
        defer allocator.free(chat_out);
        if (std.mem.indexOf(u8, chat_out, "255") == null) {
            try out.print("[FAIL] real_qwen4_chat (in_tok={d}, out_tok={d}): expected '255' in \"{s}\"\n", .{
                c_ids.len, chat_gen.items.len, chat_out,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_qwen4_chat (in_tok={d}, out_tok={d}): \"{s}\"\n", .{
            c_ids.len, chat_gen.items.len, chat_out,
        });
        try out.flush();
    }

    sl0.history.clearRetainingCapacity();
    sl1.history.clearRetainingCapacity();
}
