const std = @import("std");
const cfg_mod = @import("loader/config.zig");
const model_mod = @import("model/vektor1.zig");
const kv_mod = @import("mem/kv_cache.zig");
const prefix_mod = @import("mem/prefix_cache.zig");

comptime {
    _ = @import("util");
    _ = @import("hal/device.zig");
    _ = @import("hal/elf_hsaco.zig");
    _ = @import("hal/hip_backend.zig");
    _ = @import("hal/kfd_aql.zig");
    _ = @import("mem/vpage.zig");
    _ = @import("mem/vpage_test.zig");
    _ = @import("mem/expert_profile.zig");
    _ = @import("mem/expert_pager.zig");
    _ = @import("mem/radix_tree.zig");
    _ = @import("mem/kv_offload.zig");
    _ = @import("loader/hi2_v5.zig");
    _ = @import("loader/hix2_safetensors.zig");
    _ = @import("loader/hix2pack.zig");
    _ = @import("model/qwen4/ngram.zig");
    _ = @import("model/qwen4/pack_test.zig");
    _ = @import("model/qwen4/runner.zig");
}

test "unet skip mapping for 12-layer Vektor-1" {
    const cfg = cfg_mod.ModelConfig{
        .layers = 12,
        .heads = 12,
        .kv_heads = 12,
        .width = 768,
        .head_dim = 64,
        .vocab = 65536,
        .context = 1024,
        .mlp_fc = 4096,
        .mlp_hidden = 2048,
        .softcap = 15.0,
        .attn_scale = 0.125,
        .ln_eps = 1e-5,
        .qk_norm_eps = 1e-6,
        .rope_theta = 10000.0,
        .rope_scale = 32.0,
        .rope_pairs = 32,
        .rope_orig_context = 1024,
        .swa = 1024,
        .swa_global_every = 4,
        .has_x0_mix = true,
        .has_unet = true,
        .has_skipv1 = true,
        .has_swiglu = true,
        .has_attn_gate = true,
        .canon = .{ true, true, true, true, true },
    };

    try std.testing.expectEqual(@as(u32, 5), cfg.unetSkips());
    try std.testing.expectEqual(@as(?u32, null), cfg.unetInto(5));
    try std.testing.expectEqual(@as(?u32, null), cfg.unetInto(6));
    try std.testing.expectEqual(@as(?u32, 4), cfg.unetInto(7));
    try std.testing.expectEqual(@as(?u32, 0), cfg.unetInto(11));
    try std.testing.expect(!cfg.isGlobalLayer(0));
    try std.testing.expect(cfg.isGlobalLayer(3));
    try std.testing.expect(cfg.isGlobalLayer(7));
    try std.testing.expect(cfg.isGlobalLayer(11));

    const rt = try model_mod.computeRopeTables(std.testing.allocator, &cfg, 16);
    defer {
        std.testing.allocator.free(rt.cos);
        std.testing.allocator.free(rt.sin);
    }
    const temp: f32 = @floatCast(0.1 * @log(@as(f64, 32.0)) + 1.0);
    try std.testing.expectApproxEqAbs(temp, rt.cos[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rt.sin[0], 1e-6);

    const k1 = prefix_mod.computeCacheKey(265859572, 1733438100, &cfg, &.{ 65281, 260, 65284 });
    const k2 = prefix_mod.computeCacheKey(265859572, 1733438100, &cfg, &.{ 65281, 260, 65284 });
    const k3 = prefix_mod.computeCacheKey(265859572, 1733438100, &cfg, &.{ 65281, 261, 65284 });
    const k4 = prefix_mod.computeCacheKey(265859573, 1733438100, &cfg, &.{ 65281, 260, 65284 });
    try std.testing.expectEqualSlices(u8, &k1, &k2);
    try std.testing.expect(!std.mem.eql(u8, &k1, &k3));
    try std.testing.expect(!std.mem.eql(u8, &k1, &k4));

    const bytes_1k = kv_mod.kvBytesPerSeq(&cfg, 1024);
    const bytes_32k = kv_mod.kvBytesPerSeq(&cfg, 32768);
    try std.testing.expect(bytes_1k > 0 and bytes_32k > bytes_1k * 8);
}
