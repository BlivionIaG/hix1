const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{
        .default_target = .{
            .os_tag = .macos,
            .os_version_min = .{ .semver = .{ .major = 26, .minor = 4, .patch = 0 } },
        },
    });
    const optimize = b.standardOptimizeOption(.{});

    const hipmac_root = b.option([]const u8, "hipmac-root", "Path to hipmac checkout") orelse
        b.graph.environ_map.get("HIPMAC_ROOT") orelse
        (b.root.joinString(b.allocator, "../ut4g-video-unified/hipmac") catch @panic("OOM"));
    const hipcc = b.option([]const u8, "hipcc", "Path to hipcc compiler wrapper") orelse
        b.graph.environ_map.get("HIPCC") orelse
        (if (b.graph.environ_map.get("HOME")) |home|
            b.fmt("{s}/.cache/tensorfold-vega/rocm-10.1.0a20260822/bin/hipcc", .{home})
        else
            "hipcc");
    const llvm_objdump = b.option([]const u8, "llvm-objdump", "Path to llvm-objdump") orelse
        "/opt/homebrew/opt/llvm/bin/llvm-objdump";
    const llvm_readobj = b.option([]const u8, "llvm-readobj", "Path to llvm-readobj") orelse
        "/opt/homebrew/opt/llvm/bin/llvm-readobj";
    const gpu_arch = b.option([]const u8, "gpu-arch", "Target AMD GPU arch (default: gfx900)") orelse "gfx900";
    if (!std.mem.eql(u8, gpu_arch, "gfx900")) {
        std.debug.panic("Unsupported -Dgpu-arch={s} (hix1 targets gfx900 / Vega 56)", .{gpu_arch});
    }

    const hipmac_lib_dir = b.fmt("{s}/zig-out/lib", .{hipmac_root});
    const options = b.addOptions();
    options.addOption([]const u8, "gpu_arch", gpu_arch);
    options.addOption([]const u8, "hipmac_lib_dir", hipmac_lib_dir);
    const build_options_mod = options.createModule();

    // 1. Offline Wave64 HIP kernel compilation -> .hsaco
    const hip_cmd = b.addSystemCommand(&.{
        hipcc,
        "--genco",
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        "-O3",
        "-I",
    });
    hip_cmd.addDirectoryArg(b.path("abi"));
    hip_cmd.addFileArg(b.path("kernels/hip/vektor1_gfx900.hip"));
    hip_cmd.addArg("-o");
    const hsaco_file = hip_cmd.addOutputFileArg("vektor1_gfx900.hsaco");

    // 2. Mandatory Wave64 / 0B-scratch / VGPR ISA audit gate
    const audit_cmd = b.addSystemCommand(&.{"python3"});
    audit_cmd.addFileArg(b.path("kernels/check_isa.py"));
    audit_cmd.addArgs(&.{
        "--mcpu",
        gpu_arch,
        "--max-vgprs",
        "64",
        "--llvm-objdump",
        llvm_objdump,
        "--llvm-readobj",
        llvm_readobj,
        "--require-kernel",
        "hix1_ping",
        "--require-kernel",
        "hix1_gemm_tiled_f16_f32",
        "--require-kernel",
        "hix1_gemm_smallm_f16_f32",
        "--require-kernel",
        "hix1_gemv_f16_f32",
        "--require-kernel",
        "hix1_fa2_prefill_swa_gate_f16kv",
        "--require-kernel",
        "hix1_attn_decode_splitk_f16kv",
        "--require-kernel",
        "hix1_attn_decode_reduce_gate_f32",
        "--require-kernel",
        "hix1_canon_qkv_post_kv_f16_decode",
        "--require-kernel",
        "hix1_canon4_qkv_prefill_f32",
        "--require-kernel",
        "hix1_lm_head_softcap_f16_f32",
        "--require-kernel",
        "hix1_lm_head_argmax_stage1_f16_f32",
        "--require-kernel",
        "hix1_argmax_stage2_f32",
        "--require-kernel",
        "hix1_argmax_rows_stage1_f32",
        "--require-kernel",
        "hix1_argmax_rows_stage2_f32",
        "--hsaco",
    });
    audit_cmd.addFileArg(hsaco_file);

    const isa_audit_step = b.step("isa-audit", "Verify Wave64 / 0B scratch / VGPR limits on gfx900 .hsaco");
    isa_audit_step.dependOn(&audit_cmd.step);

    const install_hsaco = b.addInstallFileWithDir(hsaco_file, .{ .custom = "hsaco" }, "vektor1_gfx900.hsaco");
    install_hsaco.step.dependOn(&audit_cmd.step);
    b.getInstallStep().dependOn(&install_hsaco.step);

    // 3. Zig host executable (links tok.c in-process; loads libamdhip64 dynamically)
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    exe_mod.addAnonymousImport("vektor1_gfx900_hsaco", .{ .root_source_file = hsaco_file });
    exe_mod.addCSourceFile(.{
        .file = b.path("src/tokenizer/tok.c"),
        .flags = &.{ "-std=c11", "-O3", "-DTOK_LIB", "-pthread" },
    });
    exe_mod.addRPath(.{ .cwd_relative = hipmac_lib_dir });

    const exe = b.addExecutable(.{
        .name = "hix1",
        .root_module = exe_mod,
    });
    exe.step.dependOn(&audit_cmd.step);
    b.installArtifact(exe);

    // 4. Offline unit tests (no card required)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    test_mod.addCSourceFile(.{
        .file = b.path("src/tokenizer/tok.c"),
        .flags = &.{ "-std=c11", "-O3", "-DTOK_LIB", "-pthread" },
    });
    const tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run offline host unit tests (no GPU needed)");
    test_step.dependOn(&run_tests.step);
}
