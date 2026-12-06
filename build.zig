const std = @import("std");
const builtin = @import("builtin");

const HsacoArtifact = struct {
    hsaco: std.Build.LazyPath,
    audit_step: *std.Build.Step,
};

fn buildGfx900Hsaco(
    b: *std.Build,
    hipcc: []const u8,
    llvm_objdump: []const u8,
    llvm_readobj: []const u8,
    gpu_arch: []const u8,
    src_rel: []const u8,
    out_name: []const u8,
    isa_audit_step: *std.Build.Step,
    max_vgprs: []const u8,
    required_kernels: []const []const u8,
) HsacoArtifact {
    const hip_cmd = b.addSystemCommand(&.{
        hipcc,
        "--genco",
        "--no-gpu-bundle-output",
        "-mcode-object-version=5",
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        "-O3",
        "-I",
    });
    hip_cmd.addDirectoryArg(b.path("abi"));
    hip_cmd.addArg("-I");
    hip_cmd.addDirectoryArg(b.path("kernels/hip"));
    hip_cmd.addFileArg(b.path(src_rel));
    hip_cmd.addArg("-o");
    const hsaco_file = hip_cmd.addOutputFileArg(out_name);

    const audit_cmd = b.addSystemCommand(&.{"python3"});
    audit_cmd.addFileArg(b.path("kernels/check_isa.py"));
    audit_cmd.addArgs(&.{
        "--mcpu",
        gpu_arch,
        "--max-vgprs",
        max_vgprs,
        "--llvm-objdump",
        llvm_objdump,
        "--llvm-readobj",
        llvm_readobj,
        "--forbid-insn",
        "v_dot2",
        "--forbid-insn",
        "v_dot4",
        "--forbid-insn",
        "v_wmma",
    });
    for (required_kernels) |k| {
        audit_cmd.addArgs(&.{ "--require-kernel", k });
    }
    audit_cmd.addArg("--hsaco");
    audit_cmd.addFileArg(hsaco_file);

    isa_audit_step.dependOn(&audit_cmd.step);

    const install_hsaco = b.addInstallFileWithDir(hsaco_file, .{ .custom = "hsaco" }, out_name);
    install_hsaco.step.dependOn(&audit_cmd.step);
    b.getInstallStep().dependOn(&install_hsaco.step);

    return .{ .hsaco = hsaco_file, .audit_step = &audit_cmd.step };
}

pub fn build(b: *std.Build) void {
    const default_target: std.Target.Query = if (builtin.os.tag == .macos)
        .{
            .os_tag = .macos,
            .os_version_min = .{ .semver = .{ .major = 26, .minor = 4, .patch = 0 } },
        }
    else
        .{};
    const target = b.standardTargetOptions(.{
        .default_target = default_target,
    });
    const optimize = b.standardOptimizeOption(.{});

    const hipmac_root = b.option([]const u8, "hipmac-root", "Path to hipmac checkout (macOS)") orelse
        b.graph.environ_map.get("HIPMAC_ROOT") orelse
        (b.root.joinString(b.allocator, "../ut4g-video-unified/hipmac") catch @panic("OOM"));

    const default_hipcc = if (builtin.os.tag == .macos)
        (if (b.graph.environ_map.get("HOME")) |home|
            b.fmt("{s}/.cache/tensorfold-vega/rocm-10.1.0a20260822/bin/hipcc", .{home})
        else
            "hipcc")
    else
        (if (b.graph.environ_map.get("ROCM_PATH")) |rocm|
            b.fmt("{s}/bin/hipcc", .{rocm})
        else
            "hipcc");
    const hipcc = b.option([]const u8, "hipcc", "Path to hipcc compiler wrapper") orelse
        b.graph.environ_map.get("HIPCC") orelse
        default_hipcc;

    const default_objdump = if (builtin.os.tag == .macos)
        "/opt/homebrew/opt/llvm/bin/llvm-objdump"
    else if (b.graph.environ_map.get("ROCM_PATH")) |rocm|
        b.fmt("{s}/llvm/bin/llvm-objdump", .{rocm})
    else
        "llvm-objdump";
    const llvm_objdump = b.option([]const u8, "llvm-objdump", "Path to llvm-objdump") orelse
        default_objdump;

    const default_readobj = if (builtin.os.tag == .macos)
        "/opt/homebrew/opt/llvm/bin/llvm-readobj"
    else if (b.graph.environ_map.get("ROCM_PATH")) |rocm|
        b.fmt("{s}/llvm/bin/llvm-readobj", .{rocm})
    else
        "llvm-readobj";
    const llvm_readobj = b.option([]const u8, "llvm-readobj", "Path to llvm-readobj") orelse
        default_readobj;

    const gpu_arch = b.option([]const u8, "gpu-arch", "Target AMD GPU arch (default: gfx900)") orelse "gfx900";
    if (!std.mem.eql(u8, gpu_arch, "gfx900")) {
        std.debug.panic("Unsupported -Dgpu-arch={s} (hix1 targets gfx900 / Vega 56)", .{gpu_arch});
    }

    const hipmac_lib_dir = b.fmt("{s}/zig-out/lib", .{hipmac_root});
    const options = b.addOptions();
    options.addOption([]const u8, "gpu_arch", gpu_arch);
    options.addOption([]const u8, "hipmac_lib_dir", hipmac_lib_dir);
    const build_options_mod = options.createModule();

    // 1 & 2. Offline Wave64 HIP kernel compilation -> .hsaco + ISA audit gate
    const isa_audit_step = b.step("isa-audit", "Verify Wave64 / 0B scratch / VGPR limits on gfx900 .hsaco modules");

    const vektor1_art = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/vektor1_gfx900.hip",
        "vektor1_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix1_ping",
            "hix1_gemm_tiled_f16_f32",
            "hix1_gemm_smallm_f16_f32",
            "hix1_gemv_f16_f32",
            "hix1_fa2_prefill_swa_gate_f16kv",
            "hix1_attn_decode_splitk_f16kv",
            "hix1_attn_decode_reduce_gate_f32",
            "hix1_canon_qkv_post_kv_f16_decode",
            "hix1_canon4_qkv_prefill_f32",
            "hix1_lm_head_softcap_f16_f32",
            "hix1_lm_head_argmax_stage1_f16_f32",
            "hix1_argmax_stage2_f32",
            "hix1_argmax_rows_stage1_f32",
            "hix1_argmax_rows_stage2_f32",
        },
    );

    const blit_art = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/blit_copy_gfx900.hip",
        "blit_copy_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{"hix2_blit_copy"},
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/common_ops_gfx900.hip",
        "common_ops_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_rms_norm_f32_to_f16",
            "hix2_dense_gemv_f16",
            "hix2_dense_gemm_f16",
            "hix2_batched_dense_multi",
            "hix2_moe_weighted_accum_f32",
            "hix2_moe_weighted_sum_f32",
            "hix2_copy_bytes_u32",
            "hix2_batch_copy_u32",
            "hix2_softcap_argmax_part_f32",
            "hix2_softcap_argmax_final_f32",
            "hix2_sample_logits_f32",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/hi2_v5_gfx900.hip",
        "hi2_v5_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_v5_fwht_quant_i8",
            "hix2_v5_unrot_out_128",
            "hix2_v5_gemv_a8",
            "hix2_v5_gemv_a8_k4",
            "hix2_v5_gemm_a8",
            "hix2_v5_gemm_a8_splitk",
            "hix2_v5_splitk_reduce",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/qwen4_hc_gfx900.hip",
        "qwen4_hc_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_qwen4_hc_expand_f16",
            "hix2_qwen4_hc_norm_f16",
            "hix2_qwen4_hc_silu_div_f16",
            "hix2_qwen4_hc_gate_mix_f16",
            "hix2_qwen4_hc_combine_f16",
            "hix2_qwen4_hc_combine_norm_f16",
            "hix2_qwen4_hc_down_silu_inj_f16",
            "hix2_qwen4_hc_down_silu_inj_k4_f16",
            "hix2_qwen4_hc_up_gate_mix_f16",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/qwen4_ple_gfx900.hip",
        "qwen4_ple_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_qwen4_ple_gate_f16",
            "hix2_qwen4_ple_conv_add_f16",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/qwen4_gdn_gfx900.hip",
        "qwen4_gdn_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_qwen4_gdn_conv_silu_f16",
            "hix2_qwen4_gdn_step_f32",
            "hix2_qwen4_gdn_recurrence_f32",
            "hix2_qwen4_gdn_recurrence_m1_f32",
            "hix2_qwen4_gdn_prep_f32",
            "hix2_qwen4_gdn_recurrence_fast_f32",
            "hix2_qwen4_gdn_norm_gate_f16",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/qwen4_qsa_gfx900.hip",
        "qwen4_qsa_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_qwen4_qsa_prep_f16",
            "hix2_qwen4_qsa_idx_prep_f16",
            "hix2_qwen4_qsa_idx_ring_commit_f16",
            "hix2_qwen4_qsa_idx_topk",
            "hix2_qwen4_qsa_attn_f16",
            "hix2_qwen4_qsa_attn_split_f16",
            "hix2_qwen4_qsa_attn_reduce_f16",
        },
    );

    _ = buildGfx900Hsaco(
        b,
        hipcc,
        llvm_objdump,
        llvm_readobj,
        gpu_arch,
        "kernels/hip/qwen4_moe_gfx900.hip",
        "qwen4_moe_gfx900.hsaco",
        isa_audit_step,
        "64",
        &.{
            "hix2_qwen4_router_topk8_f32",
            "hix2_qwen4_router_topk8_from_logits_f32",
            "hix2_qwen4_router_logits_w64_f32",
            "hix2_qwen4_moe_combine_f16",
            "hix2_qwen4_moe_hc_combine_f16",
            "hix2_qwen4_embed_int8_f16",
            "hix2_moe_sort_tiles_prefill",
        },
    );

    // 3. Shared ABI + Util modules
    const abi_tc = b.addTranslateC(.{
        .root_source_file = b.path("abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    abi_tc.addIncludePath(b.path("abi"));
    const abi_mod = abi_tc.createModule();

    const util_mod = b.createModule(.{
        .root_source_file = b.path("src/util/util.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    // 4. Zig host executable (links tok.c in-process; loads libamdhip64 / /dev/kfd dynamically)
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "util", .module = util_mod },
        },
    });
    exe_mod.addAnonymousImport("vektor1_gfx900_hsaco", .{ .root_source_file = vektor1_art.hsaco });
    exe_mod.addAnonymousImport("blit_copy_hsaco", .{ .root_source_file = blit_art.hsaco });
    exe_mod.addCSourceFile(.{
        .file = b.path("src/tokenizer/tok.c"),
        .flags = &.{ "-std=c11", "-O3", "-DTOK_LIB", "-pthread" },
    });
    if (target.result.os.tag == .macos) {
        exe_mod.addRPath(.{ .cwd_relative = hipmac_lib_dir });
    }

    const exe = b.addExecutable(.{
        .name = "hix1",
        .root_module = exe_mod,
    });
    exe.step.dependOn(isa_audit_step);
    b.installArtifact(exe);

    // 5. Offline unit tests (no card required)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "util", .module = util_mod },
        },
    });
    test_mod.addAnonymousImport("blit_copy_hsaco", .{ .root_source_file = blit_art.hsaco });
    test_mod.addCSourceFile(.{
        .file = b.path("src/tokenizer/tok.c"),
        .flags = &.{ "-std=c11", "-O3", "-DTOK_LIB", "-pthread" },
    });
    const tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run offline host unit tests (no GPU needed)");
    test_step.dependOn(&run_tests.step);
}
