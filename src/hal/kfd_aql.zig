const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const hal = @import("device.zig");
const elf_hsaco = @import("elf_hsaco.zig");

const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;
const HSA_PACKET_HEADER_BARRIER_SHIFT: u4 = 8;
const HSA_PACKET_HEADER_SCACQUIRE_SHIFT: u4 = 9;
const HSA_PACKET_HEADER_SCRELEASE_SHIFT: u4 = 11;
const HSA_FENCE_SCOPE_AGENT: u16 = 1;
const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

fn buildDispatchHeader(opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    var header: u16 = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    if (opts.barrier) header |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
    header |= @as(u16, @intFromEnum(acq)) << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
    header |= @as(u16, @intFromEnum(rel)) << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
    return header;
}

const KfdMemBankInfo = struct {
    heap_type: ?u32 = null,
    size_bytes: u64 = 0,
    used_bytes: ?u64 = null,
};

const KfdVramSummary = struct {
    total_bytes: u64 = 0,
    free_bytes: u64 = 0,
};

fn parseKfdPropU64(props: []const u8, key: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, props, "\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u64, v, 10) catch null;
        }
    }
    return null;
}

fn sumKfdVramBanks(banks: []const KfdMemBankInfo) KfdVramSummary {
    // KFD heap_type: 1 = FB_PUBLIC (PCIe/BAR aperture), 2 = FB_PRIVATE (unmapped HBM2).
    // Non-ReBAR Linux Vega exposes 256 MiB in bank 0 (FB_PUBLIC) and the rest in bank 1 (FB_PRIVATE).
    var fb_total: u64 = 0;
    var fb_used: u64 = 0;
    var fb_count: usize = 0;
    var all_have_used = true;
    for (banks) |b| {
        const ht = b.heap_type orelse continue;
        if (ht != 1 and ht != 2) continue;
        fb_total += b.size_bytes;
        fb_count += 1;
        if (b.used_bytes) |u| {
            fb_used += u;
        } else {
            all_have_used = false;
        }
    }
    if (fb_count > 0) {
        return .{
            .total_bytes = fb_total,
            .free_bytes = if (all_have_used) (fb_total -| fb_used) else 0,
        };
    }
    if (banks.len > 0 and banks[0].size_bytes > 0) {
        return .{
            .total_bytes = banks[0].size_bytes,
            .free_bytes = if (banks[0].used_bytes) |u| (banks[0].size_bytes -| u) else 0,
        };
    }
    return .{};
}

var host_fence_word: u32 = 0;

inline fn hostFence() void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("mfence" ::: .{ .memory = true });
    } else {
        @atomicStore(u32, &host_fence_word, 1, .seq_cst);
    }
}

/// Hardware SDMA v4.0 (`gfx900` / Vega 10) ring packet encoders.
pub const sdma_v4 = struct {
    pub const OP_NOP: u32 = 0;
    pub const OP_COPY: u32 = 1;
    pub const SUBOP_COPY_LINEAR: u32 = 0;
    pub const OP_FENCE: u32 = 5;
    pub const OP_POLL_REGMEM: u32 = 8;

    pub const COPY_MAX_BYTES: usize = 0x3f_ffe0;
    pub const COPY_DWORDS: u32 = 7;
    pub const FENCE_DWORDS: u32 = 4;
    pub const POLL_DWORDS: u32 = 6;

    pub const POLL_MEM_BIT: u32 = 1 << 31;
    pub const POLL_FUNC_EQ: u32 = 3;
    pub const POLL_INTERVAL_DEFAULT: u32 = 4;
    pub const POLL_RETRY_DEFAULT: u32 = 0xfff;

    pub fn encodeCopyLinear(dst_va: u64, src_va: u64, nbytes: u32) [COPY_DWORDS]u32 {
        std.debug.assert(nbytes > 0 and nbytes <= COPY_MAX_BYTES);
        return .{
            OP_COPY | (SUBOP_COPY_LINEAR << 8),
            nbytes - 1,
            0,
            @truncate(src_va),
            @truncate(src_va >> 32),
            @truncate(dst_va),
            @truncate(dst_va >> 32),
        };
    }

    pub fn encodeFence32(addr: u64, value: u32) [FENCE_DWORDS]u32 {
        return .{
            OP_FENCE,
            @truncate(addr),
            @truncate(addr >> 32),
            value,
        };
    }

    pub fn encodePollMemEq32(addr: u64, value: u32, mask: u32, interval: u32, retry: u32) [POLL_DWORDS]u32 {
        return .{
            OP_POLL_REGMEM | POLL_MEM_BIT | (POLL_FUNC_EQ << 28),
            @truncate(addr),
            @truncate(addr >> 32),
            value,
            mask,
            (interval & 0xffff) | ((retry & 0xfff) << 16),
        };
    }

    pub fn encodeNop(out: []u32) void {
        if (out.len == 0) return;
        out[0] = OP_NOP | (@as(u32, @intCast(out.len - 1)) << 16);
        if (out.len > 1) @memset(out[1..], OP_NOP);
    }

    pub fn ringWrapPadBytes(write_bytes: u64, pkt_bytes: u32, ring_bytes: u32) u32 {
        const tail: u32 = @as(u32, @truncate(write_bytes)) & (ring_bytes - 1);
        if (tail + pkt_bytes > ring_bytes) return ring_bytes - tail;
        return 0;
    }
};

const KfdAqlStub = struct {
    pub fn create(_: std.mem.Allocator) hal.Error!*KfdAqlStub {
        return error.Unsupported;
    }
    pub fn asDevice(_: *KfdAqlStub) hal.DeviceHAL {
        unreachable;
    }
};

const KfdAqlLinux = struct {
    const linux = std.os.linux;
    const BLIT_COPY_HSACO: []const u8 = @embedFile("blit_copy_hsaco");
    const BLIT_STAGE_BYTES: usize = 16 * 1024 * 1024;
    const BlitCopyArgs = extern struct {
        dst_va: u64,
        src_va: u64,
        nbytes: u64,
    };

    const QUEUE_PACKETS: u32 = 65536;
    const RING_BYTES: usize = @as(usize, QUEUE_PACKETS) * 64;
    const SDMA_RING_BYTES: usize = 256 * 1024;
    const SDMA_CTRL_WPTR_OFF: usize = 0x00;
    const SDMA_CTRL_RPTR_OFF: usize = 0x40;
    const SDMA_CTRL_SELFTEST_OFF: usize = 0x80;
    const KERNARG_RING_BYTES: usize = 64 * 1024 * 1024;
    const DEFAULT_CWSR_SIZE: u32 = 0x17ef000;
    const DEFAULT_CTL_STACK_SIZE: u32 = 0x7000;

    const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
    const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
    const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;

    const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
    const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
    const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;
    const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
    const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
    const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
    const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
    const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
    const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;

    fn kfdIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
        return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'K') << 8) | nr;
    }
    fn kfdIor(comptime nr: u8, comptime T: type) u32 {
        return kfdIoc(2, nr, T);
    }
    fn kfdIow(comptime nr: u8, comptime T: type) u32 {
        return kfdIoc(1, nr, T);
    }
    fn kfdIowr(comptime nr: u8, comptime T: type) u32 {
        return kfdIoc(3, nr, T);
    }
    fn drmIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
        return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'd') << 8) | nr;
    }
    fn drmIow(comptime nr: u8, comptime T: type) u32 {
        return drmIoc(1, nr, T);
    }
    fn drmIowr(comptime nr: u8, comptime T: type) u32 {
        return drmIoc(3, nr, T);
    }

    const KfdGetVersionArgs = extern struct {
        major_version: u32 = 0,
        minor_version: u32 = 0,
    };

    const KfdCreateQueueArgs = extern struct {
        ring_base_address: u64,
        write_pointer_address: u64,
        read_pointer_address: u64,
        doorbell_offset: u64 = 0,
        ring_size: u32,
        gpu_id: u32,
        queue_type: u32,
        queue_percentage: u32,
        queue_priority: u32,
        queue_id: u32 = 0,
        eop_buffer_address: u64,
        eop_buffer_size: u64,
        ctx_save_restore_address: u64,
        ctx_save_restore_size: u32,
        ctl_stack_size: u32,
        sdma_engine_id: u32 = 0,
        metadata_ring_size: u32 = 0,
    };

    const KfdDestroyQueueArgs = extern struct {
        queue_id: u32,
        pad: u32 = 0,
    };

    const KfdSetMemoryPolicyArgs = extern struct {
        alternate_aperture_base: u64,
        alternate_aperture_size: u64,
        gpu_id: u32,
        default_policy: u32,
        alternate_policy: u32,
        misc_process_flag: u32 = 0,
    };

    const KfdProcessDeviceApertures = extern struct {
        lds_base: u64 = 0,
        lds_limit: u64 = 0,
        scratch_base: u64 = 0,
        scratch_limit: u64 = 0,
        gpuvm_base: u64 = 0,
        gpuvm_limit: u64 = 0,
        gpu_id: u32 = 0,
        pad: u32 = 0,
    };

    const KfdGetProcessAperturesNewArgs = extern struct {
        kfd_process_device_apertures_ptr: u64,
        num_of_nodes: u32,
        pad: u32 = 0,
    };

    const KfdAcquireVmArgs = extern struct {
        drm_fd: u32,
        gpu_id: u32,
    };

    const KfdAllocMemoryOfGpuArgs = extern struct {
        va_addr: u64,
        size: u64,
        handle: u64 = 0,
        mmap_offset: u64 = 0,
        gpu_id: u32,
        flags: u32,
    };

    const KfdFreeMemoryOfGpuArgs = extern struct {
        handle: u64,
    };

    const KfdMapMemoryToGpuArgs = extern struct {
        handle: u64,
        device_ids_array_ptr: u64,
        n_devices: u32,
        n_success: u32 = 0,
    };

    const KfdImportDmabufArgs = extern struct {
        va_addr: u64,
        handle: u64 = 0,
        gpu_id: u32,
        dmabuf_fd: u32,
    };

    const KfdSvmAttr = extern struct {
        type: u32,
        value: u32,
    };

    const KfdSvmArgs6 = extern struct {
        start_addr: u64,
        size: u64,
        op: u32,
        nattr: u32,
        attrs: [6]KfdSvmAttr,
    };

    const KfdSetScratchBackingVaArgs = extern struct {
        va_addr: u64,
        gpu_id: u32,
        pad: u32 = 0,
    };

    const KfdSetTrapHandlerArgs = extern struct {
        tba_addr: u64,
        tma_addr: u64,
        gpu_id: u32,
        pad: u32 = 0,
    };

    const DrmAmdgpuGemCreateIn = extern struct {
        bo_size: u64,
        alignment: u64,
        domains: u64,
        domain_flags: u64,
    };

    const DrmAmdgpuGemCreateOut = extern struct {
        handle: u32,
        pad: u32 = 0,
    };

    const DrmAmdgpuGemCreate = extern union {
        in: DrmAmdgpuGemCreateIn,
        out: DrmAmdgpuGemCreateOut,
    };

    const DrmAmdgpuGemWaitIdle = extern struct {
        handle: u32,
        flags: u32,
        timeout: u64,
    };

    const DrmGemClose = extern struct {
        handle: u32,
        pad: u32 = 0,
    };

    const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
    const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 0x8;
    const DRM_IOCTL_AMDGPU_GEM_CREATE = drmIowr(0x40 + 0x00, DrmAmdgpuGemCreate);
    const DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE = drmIowr(0x40 + 0x07, DrmAmdgpuGemWaitIdle);
    const DRM_IOCTL_GEM_CLOSE = drmIow(0x09, DrmGemClose);

    const IOC_GET_VERSION = kfdIor(0x01, KfdGetVersionArgs);
    const IOC_CREATE_QUEUE = kfdIowr(0x02, KfdCreateQueueArgs);
    const IOC_DESTROY_QUEUE = kfdIowr(0x03, KfdDestroyQueueArgs);
    const IOC_SET_MEMORY_POLICY = kfdIow(0x04, KfdSetMemoryPolicyArgs);
    const IOC_SET_SCRATCH_BACKING_VA = kfdIowr(0x11, KfdSetScratchBackingVaArgs);
    const IOC_SET_TRAP_HANDLER = kfdIow(0x13, KfdSetTrapHandlerArgs);
    const IOC_GET_PROCESS_APERTURES_NEW = kfdIowr(0x14, KfdGetProcessAperturesNewArgs);
    const IOC_ACQUIRE_VM = kfdIow(0x15, KfdAcquireVmArgs);
    const IOC_ALLOC_MEMORY_OF_GPU = kfdIowr(0x16, KfdAllocMemoryOfGpuArgs);
    const IOC_FREE_MEMORY_OF_GPU = kfdIow(0x17, KfdFreeMemoryOfGpuArgs);
    const IOC_MAP_MEMORY_TO_GPU = kfdIowr(0x18, KfdMapMemoryToGpuArgs);
    const IOC_UNMAP_MEMORY_FROM_GPU = kfdIowr(0x19, KfdMapMemoryToGpuArgs);
    const IOC_IMPORT_DMABUF = kfdIowr(0x1D, KfdImportDmabufArgs);
    const IOC_SVM_6 = kfdIowr(0x20, KfdSvmArgs6); // 0xc048_4b20

    pub const AqlDispatchPacket = extern struct {
        header: u16,
        setup: u16,
        workgroup_size_x: u16,
        workgroup_size_y: u16,
        workgroup_size_z: u16,
        reserved0: u16,
        grid_size_x: u32,
        grid_size_y: u32,
        grid_size_z: u32,
        private_segment_size: u32,
        group_segment_size: u32,
        kernel_object: u64,
        kernarg_address: u64,
        reserved2: u64,
        completion_signal: u64,
    };

    pub const AqlBarrierPacket = extern struct {
        header: u16,
        reserved0: u16,
        reserved1: u32,
        dep_signal: [5]u64,
        reserved2: u64,
        completion_signal: u64,
    };

    pub const AmdSignal = extern struct {
        kind: i64,
        value: i64,
        event_mailbox_ptr: u64,
        event_id: u32,
        reserved1: u32,
        start_ts: u64,
        end_ts: u64,
        queue_ptr: u64,
        reserved3: [2]u32,
    };

    comptime {
        if (@sizeOf(AqlDispatchPacket) != 64) @compileError("AqlDispatchPacket must be 64 bytes");
        if (@sizeOf(AqlBarrierPacket) != 64) @compileError("AqlBarrierPacket must be 64 bytes");
        if (@sizeOf(AmdSignal) != 64) @compileError("AmdSignal must be 64 bytes");
        if (@offsetOf(AmdSignal, "value") != 8) @compileError("AmdSignal.value must be at offset 8");
        if (@sizeOf(KfdSvmArgs6) != 72) @compileError("KfdSvmArgs6 must be 72 bytes");
        if (@sizeOf(KfdSetScratchBackingVaArgs) != 16) @compileError("KfdSetScratchBackingVaArgs must be 16 bytes");
        if (@sizeOf(KfdSetTrapHandlerArgs) != 24) @compileError("KfdSetTrapHandlerArgs must be 24 bytes");
        if (@sizeOf(KfdImportDmabufArgs) != 24) @compileError("KfdImportDmabufArgs must be 24 bytes");
        if (@sizeOf(DrmAmdgpuGemCreate) != 32) @compileError("DrmAmdgpuGemCreate must be 32 bytes");
        if (@sizeOf(DrmAmdgpuGemWaitIdle) != 16) @compileError("DrmAmdgpuGemWaitIdle must be 16 bytes");
        if (@sizeOf(DrmGemClose) != 8) @compileError("DrmGemClose must be 8 bytes");
    }

    fn drainVmInitSdma(drm_fd: i32) void {
        var gc = DrmAmdgpuGemCreate{
            .in = .{
                .bo_size = 4096,
                .alignment = 4096,
                .domains = AMDGPU_GEM_DOMAIN_VRAM,
                .domain_flags = AMDGPU_GEM_CREATE_VRAM_CLEARED,
            },
        };
        if (kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc)) |_| {
            const handle = gc.out.handle;
            var wi = DrmAmdgpuGemWaitIdle{
                .handle = handle,
                .flags = 0,
                .timeout = 5_000_000_000,
            };
            kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE, &wi) catch {};
            var cl = DrmGemClose{ .handle = handle };
            kfdIoctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &cl) catch {};
        } else |_| {}

        // Drain any in-flight VM root/PD SDMA clear jobs across Navi21 SDMA rings
        // before AMDKFD_IOC_ACQUIRE_VM switches the VM to CPU updates and maps CWSR TBA.
        const req = linux.timespec{ .sec = 0, .nsec = 5_000_000 };
        _ = linux.nanosleep(&req, null);
    }

    fn kfdIoctl(fd: i32, req: u32, arg: anytype) hal.Error!void {
        while (true) {
            const rc = linux.ioctl(fd, req, @intFromPtr(arg));
            switch (linux.errno(rc)) {
                .SUCCESS => return,
                .INTR, .AGAIN => continue,
                else => return error.IoctlFailed,
            }
        }
    }

    fn kfdIoctlNamed(fd: i32, req: u32, arg: anytype, name: []const u8) hal.Error!void {
        while (true) {
            const rc = linux.ioctl(fd, req, @intFromPtr(arg));
            const err = linux.errno(rc);
            switch (err) {
                .SUCCESS => return,
                .INTR, .AGAIN => continue,
                else => {
                    std.debug.print("[kfd_aql] {s} (ioctl=0x{x}) failed: errno={s} ({d})\n", .{
                        name, req, @tagName(err), @intFromEnum(err),
                    });
                    return error.IoctlFailed;
                },
            }
        }
    }

    fn readSmallSysfs(path: [*:0]const u8, buf: []u8) ?[]const u8 {
        const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return null;
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);
        const n_rc = linux.read(fd, buf.ptr, buf.len);
        if (linux.errno(n_rc) != .SUCCESS) return null;
        const n: usize = @intCast(n_rc);
        return buf[0..n];
    }

    fn parsePropU32(props: []const u8, key: []const u8) ?u32 {
        var it = std.mem.tokenizeAny(u8, props, "\n");
        while (it.next()) |line| {
            var cols = std.mem.tokenizeAny(u8, line, " \t");
            const k = cols.next() orelse continue;
            if (std.mem.eql(u8, k, key)) {
                const v = cols.next() orelse return null;
                return std.fmt.parseInt(u32, v, 10) catch null;
            }
        }
        return null;
    }

    fn parsePropU64(props: []const u8, key: []const u8) ?u64 {
        var it = std.mem.tokenizeAny(u8, props, "\n");
        while (it.next()) |line| {
            var cols = std.mem.tokenizeAny(u8, line, " \t");
            const k = cols.next() orelse continue;
            if (std.mem.eql(u8, k, key)) {
                const v = cols.next() orelse return null;
                return std.fmt.parseInt(u64, v, 10) catch null;
            }
        }
        return null;
    }

    const TopoGpu = struct {
        gpu_id: u32,
        drm_render_minor: u32,
        simd_count: u32,
        gfx_target: u32,
        cwsr_size: u32,
        ctl_stack_size: u32,
        location_id: u32,
        vram_bytes: u64 = 0,
        vram_free_bytes: u64 = 0,
    };

    fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
        const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
        buf[s.len] = 0;
        return buf[0..s.len :0];
    }

    fn discoverGpus(out: *[16]TopoGpu) usize {
        var count: usize = 0;
        var path_buf: [128]u8 = undefined;
        var text_buf: [4096]u8 = undefined;
        var id_buf: [64]u8 = undefined;

        for (0..32) |node| {
            const gp_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node}) catch continue;
            const gid_raw = readSmallSysfs(gp_path.ptr, &id_buf) orelse continue;
            const gid_trim = std.mem.trim(u8, gid_raw, " \t\r\n");
            const gpu_id = std.fmt.parseInt(u32, gid_trim, 10) catch continue;
            if (gpu_id == 0) continue;

            const prop_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}) catch continue;
            const props = readSmallSysfs(prop_path.ptr, &text_buf) orelse continue;
            const expected_gfx: u32 = hal.parseGfxTarget(build_options.gpu_arch);
            const gfx = parsePropU32(props, "gfx_target_version") orelse continue;
            if (gfx != expected_gfx) continue;

            const drm = parsePropU32(props, "drm_render_minor") orelse continue;
            const simd = parsePropU32(props, "simd_count") orelse 144;
            const cwsr = parsePropU32(props, "cwsr_size") orelse DEFAULT_CWSR_SIZE;
            const ctl = parsePropU32(props, "ctl_stack_size") orelse DEFAULT_CTL_STACK_SIZE;
            const loc = parsePropU32(props, "location_id") orelse 0;
            var banks: [8]KfdMemBankInfo = undefined;
            var n_banks: usize = 0;
            var used_buf: [64]u8 = undefined;
            for (0..8) |bank| {
                const mb_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/{d}/properties", .{ node, bank }) catch break;
                const mb_props = readSmallSysfs(mb_path.ptr, &text_buf) orelse break;
                const ht_u64 = parseKfdPropU64(mb_props, "heap_type");
                const sz_bytes = parseKfdPropU64(mb_props, "size_in_bytes") orelse 0;
                const used_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/{d}/used_memory", .{ node, bank }) catch null;
                const used_bytes: ?u64 = if (used_path) |up| blk_u: {
                    const u_raw = readSmallSysfs(up.ptr, &used_buf) orelse break :blk_u null;
                    const u_trim = std.mem.trim(u8, u_raw, " \t\r\n");
                    break :blk_u std.fmt.parseInt(u64, u_trim, 10) catch null;
                } else null;
                banks[n_banks] = .{
                    .heap_type = if (ht_u64) |v| @intCast(v) else null,
                    .size_bytes = sz_bytes,
                    .used_bytes = used_bytes,
                };
                n_banks += 1;
            }
            const vram_summary = sumKfdVramBanks(banks[0..n_banks]);

            if (count < out.len) {
                out[count] = .{
                    .gpu_id = gpu_id,
                    .drm_render_minor = drm,
                    .simd_count = simd,
                    .gfx_target = gfx,
                    .cwsr_size = cwsr,
                    .ctl_stack_size = ctl,
                    .location_id = loc,
                    .vram_bytes = vram_summary.total_bytes,
                    .vram_free_bytes = vram_summary.free_bytes,
                };
                count += 1;
            }
        }
        return count;
    }

    const SIG_POOL_CAP: usize = 1024;

    const DeviceCtx = struct {
        dev_idx: u32,
        topo: TopoGpu,
        drm_fd: i32,
        ap: KfdProcessDeviceApertures,
        hdp_buf: ?hal.GpuBuf = null,
        trap_buf: ?hal.GpuBuf = null,
        sig_pool_buf: hal.GpuBuf,
        sig_next: usize = 0,
        sig_free_stack: [SIG_POOL_CAP]u16 = @splat(0),
        sig_free_len: usize = 0,
        small_bar: bool = false,
        blit_poisoned: bool = false,
        blit_queue: ?hal.QueueHandle = null,
        blit_sig: ?hal.Signal = null,
        blit_stage: ?hal.GpuBuf = null,
        blit_kernel: ?hal.KernelDesc = null,
    };

    const QueueKind = enum {
        compute_aql,
        sdma,
    };

    const QueueCtx = struct {
        kind: QueueKind = .compute_aql,
        dev_idx: u32,
        queue_id: u32,
        ring_buf: hal.GpuBuf,
        ring_bytes: u32 = RING_BYTES,
        ctrl_buf: hal.GpuBuf,
        eop_buf: ?hal.GpuBuf = null,
        cwsr_buf: ?hal.GpuBuf = null,
        kernarg_buf: ?hal.GpuBuf = null,
        doorbell_page: [*]align(4096) u8,
        doorbell_ptr: *volatile u64,
        write_idx: u64 = 0,
        last_flushed_idx: u64 = 0,
        seen_host_gen: u64 = 0,
        kernarg_pos: usize = 0,
    };

    const LoadedModule = struct {
        dev_idx: u32,
        vram_buf: hal.GpuBuf,
        parsed: elf_hsaco.ParsedElf,
    };

    pub const Impl = struct {
        allocator: std.mem.Allocator,
        kfd_fd: i32 = -1,
        num_devs: u32 = 0,
        devs: [8]DeviceCtx = undefined,
        queues: std.ArrayList(?QueueCtx) = .empty,
        modules: std.ArrayList(LoadedModule) = .empty,
        kernels: std.ArrayList(hal.KernelDesc) = .empty,
        peer_maps: std.AutoHashMapUnmanaged(u64, u8) = .empty,
        host_write_gen: u64 = 1,

        pub fn create(allocator: std.mem.Allocator) hal.Error!*Impl {
            const self = allocator.create(Impl) catch return error.OutOfMemory;
            self.* = .{ .allocator = allocator };
            return self;
        }

        pub fn halHandle(self: *Impl) hal.DeviceHAL {
            return .{ .ctx = self, .vtable = &vtable };
        }
        pub const asDevice = halHandle;

        const vtable = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinit,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeerAccess,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .createCopyQueue = createCopyQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
        };

        fn simdCount(ctx: *anyopaque, dev: u32) u32 {
            const self = fromCtx(ctx);
            if (dev >= self.num_devs) return 0;
            return self.devs[dev].topo.simd_count;
        }

        fn fromCtx(ctx: *anyopaque) *Impl {
            return @ptrCast(@alignCast(ctx));
        }

        fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
            const self = fromCtx(ctx);
            if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;

            var discovered: [16]TopoGpu = undefined;
            const n_found = discoverGpus(&discovered);
            if (n_found == 0) {
                std.debug.print("[kfd_aql] no KFD GPU matching {s} (gfx_target_version={d}) under /sys/class/kfd/kfd/topology/nodes\n", .{
                    build_options.gpu_arch,
                    hal.parseGfxTarget(build_options.gpu_arch),
                });
                return error.InvalidGpu;
            }

            const kfd_rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
            const kfd_err = linux.errno(kfd_rc);
            if (kfd_err != .SUCCESS) {
                std.debug.print("[kfd_aql] open(/dev/kfd) failed: errno={s} ({d})\n", .{ @tagName(kfd_err), @intFromEnum(kfd_err) });
                return error.OpenFailed;
            }
            self.kfd_fd = @intCast(kfd_rc);

            var ver: KfdGetVersionArgs = .{};
            try kfdIoctlNamed(self.kfd_fd, IOC_GET_VERSION, &ver, "GET_VERSION");

            var ap_q = KfdGetProcessAperturesNewArgs{
                .kfd_process_device_apertures_ptr = 0,
                .num_of_nodes = 0,
            };
            try kfdIoctlNamed(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_q, "GET_PROCESS_APERTURES_NEW(count)");
            if (ap_q.num_of_nodes == 0) return error.IoctlFailed;

            const apertures = self.allocator.alloc(KfdProcessDeviceApertures, ap_q.num_of_nodes) catch return error.OutOfMemory;
            defer self.allocator.free(apertures);
            @memset(apertures, .{});

            var ap_args = KfdGetProcessAperturesNewArgs{
                .kfd_process_device_apertures_ptr = @intFromPtr(apertures.ptr),
                .num_of_nodes = ap_q.num_of_nodes,
            };
            try kfdIoctlNamed(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_args, "GET_PROCESS_APERTURES_NEW");

            var info = hal.TopologyInfo{
                .backend = .kfd_aql,
                .num_gpus = @intCast(gpu_indices.len),
                .gpus = undefined,
            };

            var drm_path_buf: [64]u8 = undefined;
            for (gpu_indices, 0..) |gidx, i| {
                if (gidx >= n_found) return error.InvalidGpu;
                const topo = discovered[gidx];

                const drm_path = bufPrintZ(&drm_path_buf, "/dev/dri/renderD{d}", .{topo.drm_render_minor}) catch return error.OpenFailed;
                const drm_rc = linux.open(drm_path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
                const drm_err = linux.errno(drm_rc);
                if (drm_err != .SUCCESS) {
                    std.debug.print("[kfd_aql] open({s}) failed: errno={s} ({d})\n", .{ drm_path, @tagName(drm_err), @intFromEnum(drm_err) });
                    return error.OpenFailed;
                }
                const drm_fd: i32 = @intCast(drm_rc);
                drainVmInitSdma(drm_fd);

                var acq = KfdAcquireVmArgs{ .drm_fd = @intCast(drm_fd), .gpu_id = topo.gpu_id };
                try kfdIoctlNamed(self.kfd_fd, IOC_ACQUIRE_VM, &acq, "ACQUIRE_VM");

                // Optional SVM wake probe (harmless if kernel built without CONFIG_HSA_AMD_SVM).
                const wake_rc = linux.mmap(
                    null,
                    4096,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                    -1,
                    0,
                );
                if (linux.errno(wake_rc) == .SUCCESS) {
                    defer _ = linux.munmap(@ptrFromInt(wake_rc), 4096);
                    @as(*volatile u8, @ptrFromInt(wake_rc)).* = 0;
                    var svm = KfdSvmArgs6{
                        .start_addr = @intCast(wake_rc),
                        .size = 4096,
                        .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
                        .nattr = 6,
                        .attrs = .{
                            .{ .type = 1, .value = topo.gpu_id }, // PREFETCH_LOC
                            .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                            .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                            .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                            .{ .type = 2, .value = topo.gpu_id }, // ACCESS
                            .{ .type = 7, .value = 0xff }, // GRANULARITY
                        },
                    };
                    _ = linux.ioctl(self.kfd_fd, IOC_SVM_6, @intFromPtr(&svm));
                }

                var mempol = KfdSetMemoryPolicyArgs{
                    .alternate_aperture_base = 0x20_0000,
                    .alternate_aperture_size = 0x7fff_ffe0_0000,
                    .gpu_id = topo.gpu_id,
                    .default_policy = 1, // NONCOHERENT default VRAM; alternate = COHERENT
                    .alternate_policy = 0,
                };
                try kfdIoctlNamed(self.kfd_fd, IOC_SET_MEMORY_POLICY, &mempol, "SET_MEMORY_POLICY");

                var found_ap: ?KfdProcessDeviceApertures = null;
                for (apertures[0..ap_args.num_of_nodes]) |a| {
                    if (a.gpu_id == topo.gpu_id) {
                        found_ap = a;
                        break;
                    }
                }
                const ap = found_ap orelse return error.InvalidGpu;

                self.devs[i] = .{
                    .dev_idx = @intCast(i),
                    .topo = topo,
                    .drm_fd = drm_fd,
                    .ap = ap,
                    .hdp_buf = null,
                    .trap_buf = null,
                    .sig_pool_buf = undefined,
                };
                self.num_devs = @intCast(i + 1);

                // Map MMIO_REMAP (HDP flush page) required for GFX10 MEC doorbell/HDP coherency.
                const hdp_va = try reserveVa(ap, 4096);
                var hdp_args = KfdAllocMemoryOfGpuArgs{
                    .va_addr = hdp_va,
                    .size = 4096,
                    .gpu_id = topo.gpu_id,
                    .flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
                        KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                        KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                        KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                };
                if (linux.errno(linux.ioctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, @intFromPtr(&hdp_args))) == .SUCCESS) {
                    var hdp_devs = [_]u32{topo.gpu_id};
                    var hdp_map = KfdMapMemoryToGpuArgs{
                        .handle = hdp_args.handle,
                        .device_ids_array_ptr = @intFromPtr(&hdp_devs),
                        .n_devices = 1,
                    };
                    try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &hdp_map);
                    const hdp_m = linux.mmap(
                        @ptrFromInt(hdp_va),
                        4096,
                        .{ .READ = true, .WRITE = true },
                        .{ .TYPE = .SHARED, .FIXED = true },
                        self.kfd_fd,
                        @bitCast(hdp_args.mmap_offset),
                    );
                    if (linux.errno(hdp_m) != .SUCCESS) return error.MmapFailed;
                    self.devs[i].hdp_buf = .{
                        .va = hdp_va,
                        .size = 4096,
                        .handle = hdp_args.handle,
                        .host_ptr = @ptrFromInt(hdp_m),
                        .kind = .device_uncached,
                        .dev_idx = @intCast(i),
                    };
                } else {
                    _ = linux.munmap(@ptrFromInt(hdp_va), 4096);
                }

                self.devs[i].sig_pool_buf = try self.allocMemInternal(@intCast(i), SIG_POOL_CAP * 64, .host_pinned);

                var sb_args = KfdSetScratchBackingVaArgs{
                    .va_addr = ap.scratch_base,
                    .gpu_id = topo.gpu_id,
                };
                kfdIoctl(self.kfd_fd, IOC_SET_SCRATCH_BACKING_VA, &sb_args) catch {};

                const trap_buf = try self.allocMemInternal(@intCast(i), 4096, .host_pinned);
                const trap_words: [*]u32 = @ptrCast(@alignCast(trap_buf.host_ptr.?));
                trap_words[0] = if (topo.gfx_target >= 110000) 0xbfb0_0000 else 0xbf81_0000; // s_endpgm
                hostFence();
                self.devs[i].trap_buf = trap_buf;
                var th_args = KfdSetTrapHandlerArgs{
                    .tba_addr = trap_buf.va,
                    .tma_addr = trap_buf.va + 2048,
                    .gpu_id = topo.gpu_id,
                };
                try kfdIoctlNamed(self.kfd_fd, IOC_SET_TRAP_HANDLER, &th_args, "SET_TRAP_HANDLER");

                info.gpus[i] = .{
                    .dev_idx = @intCast(i),
                    .gpu_id = topo.gpu_id,
                    .drm_render_minor = topo.drm_render_minor,
                    .simd_count = topo.simd_count,
                    .gfx_target = topo.gfx_target,
                    .location_id = topo.location_id,
                    .vram_bytes = topo.vram_bytes,
                    .vram_free_bytes = topo.vram_free_bytes,
                };
            }
            return info;
        }

        fn deinit(ctx: *anyopaque) void {
            const self = fromCtx(ctx);
            for (self.queues.items, 0..) |maybe_q, idx| {
                if (maybe_q != null) {
                    self.destroyQueueInternal(idx);
                }
            }
            self.queues.deinit(self.allocator);
            self.kernels.deinit(self.allocator);
            for (self.modules.items) |*m| {
                self.freeMemInternal(m.vram_buf);
                m.parsed.deinit(self.allocator);
            }
            self.modules.deinit(self.allocator);
            for (self.devs[0..self.num_devs]) |d| {
                if (d.blit_stage) |bs| self.freeMemInternal(bs);
                self.freeMemInternal(d.sig_pool_buf);
                if (d.trap_buf) |tb| self.freeMemInternal(tb);
                if (d.hdp_buf) |hb| self.freeMemInternal(hb);
                _ = linux.close(d.drm_fd);
            }
            self.peer_maps.deinit(self.allocator);
            if (self.kfd_fd >= 0) _ = linux.close(self.kfd_fd);
            self.allocator.destroy(self);
        }

        fn reserveVa(ap: KfdProcessDeviceApertures, aligned_size: usize) hal.Error!u64 {
            const rc = linux.mmap(
                null,
                aligned_size,
                .{},
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
                -1,
                0,
            );
            if (linux.errno(rc) != .SUCCESS) return error.MmapFailed;
            const va: u64 = @intCast(rc);
            if (va < ap.gpuvm_base or va + aligned_size > ap.gpuvm_limit) {
                _ = linux.munmap(@ptrFromInt(va), aligned_size);
                return error.OutOfMemory;
            }
            return va;
        }

        fn reserveAlignedVa2M(ap: KfdProcessDeviceApertures, aligned: usize) hal.Error!u64 {
            const reserve_sz = aligned + 0x20_0000;
            const raw_rc = linux.mmap(
                null,
                reserve_sz,
                .{},
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
                -1,
                0,
            );
            if (linux.errno(raw_rc) != .SUCCESS) return error.MmapFailed;
            const raw_va: u64 = @intCast(raw_rc);
            const va = (raw_va + 0x1f_ffff) & ~@as(u64, 0x1f_ffff);
            const tail = (raw_va + reserve_sz) - (va + aligned);
            if (va > raw_va) _ = linux.munmap(@ptrFromInt(raw_va), @intCast(va - raw_va));
            if (tail > 0) _ = linux.munmap(@ptrFromInt(va + aligned), @intCast(tail));
            if (va < ap.gpuvm_base or va + aligned > ap.gpuvm_limit) {
                _ = linux.munmap(@ptrFromInt(va), aligned);
                return error.OutOfMemory;
            }
            return va;
        }

        fn allocSvmCwsr(self: *Impl, dev: u32, size: usize) hal.Error!hal.GpuBuf {
            if (dev >= self.num_devs) return error.InvalidGpu;
            const d = self.devs[dev];
            const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
            const va = try reserveAlignedVa2M(d.ap, aligned);

            const p_rc = linux.mmap(
                @ptrFromInt(va),
                aligned,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .FIXED = true, .ANONYMOUS = true },
                -1,
                0,
            );
            if (linux.errno(p_rc) != .SUCCESS) {
                _ = linux.munmap(@ptrFromInt(va), aligned);
                return error.MmapFailed;
            }
            // Fault all CWSR pages before IOC_SVM prefetch so svm_range_prefetch maps the full save area.
            var p_off: usize = 0;
            while (p_off < aligned) : (p_off += 4096) {
                @as(*volatile u8, @ptrFromInt(p_rc + p_off)).* = 0;
            }

            // PREFETCH_LOC = gpu_id wakes Navi21 from S: 0Mhz * GFXOFF prior to CREATE_QUEUE.
            var svm = KfdSvmArgs6{
                .start_addr = va,
                .size = aligned,
                .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
                .nattr = 6,
                .attrs = .{
                    .{ .type = 1, .value = d.topo.gpu_id }, // PREFETCH_LOC
                    .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                    .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                    .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                    .{ .type = 2, .value = d.topo.gpu_id }, // ACCESS
                    .{ .type = 7, .value = 0xff }, // GRANULARITY
                },
            };
            kfdIoctl(self.kfd_fd, IOC_SVM_6, &svm) catch |err| {
                _ = linux.munmap(@ptrFromInt(va), aligned);
                return err;
            };

            return .{
                .va = va,
                .size = aligned,
                .handle = 0,
                .host_ptr = @ptrFromInt(p_rc),
                .kind = .host_pinned,
                .dev_idx = dev,
            };
        }

        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            return fromCtx(ctx).allocMemInternal(dev, bytes, kind);
        }

        fn importDmabuf(ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
            return fromCtx(ctx).importDmabufInternal(dev, dmabuf_fd, size);
        }

        fn importDmabufInternal(self: *Impl, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
            if (dev >= self.num_devs) return error.InvalidGpu;
            if (dmabuf_fd < 0) return error.IoctlFailed;
            const d = self.devs[dev];
            const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
            const va = try reserveVa(d.ap, aligned);

            var args = KfdImportDmabufArgs{
                .va_addr = va,
                .gpu_id = d.topo.gpu_id,
                .dmabuf_fd = @intCast(dmabuf_fd),
            };
            kfdIoctl(self.kfd_fd, IOC_IMPORT_DMABUF, &args) catch |err| {
                _ = linux.munmap(@ptrFromInt(va), aligned);
                return err;
            };

            var dev_ids = [_]u32{d.topo.gpu_id};
            var map_args = KfdMapMemoryToGpuArgs{
                .handle = args.handle,
                .device_ids_array_ptr = @intFromPtr(&dev_ids),
                .n_devices = 1,
            };
            kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args) catch |err| {
                var free_args = KfdFreeMemoryOfGpuArgs{ .handle = args.handle };
                _ = linux.ioctl(self.kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
                _ = linux.munmap(@ptrFromInt(va), aligned);
                return err;
            };

            return .{
                .va = va,
                .size = aligned,
                .handle = args.handle,
                .host_ptr = null,
                .kind = .device_cached,
                .dev_idx = dev,
            };
        }

        fn freeKfdHandle(kfd_fd: linux.fd_t, handle: u64, gpu_id: u32, do_unmap: bool) void {
            if (do_unmap) {
                var dev_ids = [_]u32{gpu_id};
                var unmap = KfdMapMemoryToGpuArgs{
                    .handle = handle,
                    .device_ids_array_ptr = @intFromPtr(&dev_ids),
                    .n_devices = 1,
                };
                _ = linux.ioctl(kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&unmap));
            }
            var free_args = KfdFreeMemoryOfGpuArgs{ .handle = handle };
            _ = linux.ioctl(kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
        }

        fn allocKfdGpuBuf(
            self: *Impl,
            dev: u32,
            va: u64,
            aligned: usize,
            flags_in: u32,
            mmap_off_in: u64,
            map_drm: bool,
            zero_host: bool,
            kind: hal.MemKind,
            allow_small_bar_fallback: bool,
        ) hal.Error!hal.GpuBuf {
            const d = self.devs[dev];
            var do_mmap = map_drm;
            errdefer _ = linux.munmap(@ptrFromInt(va), aligned);

            var args = KfdAllocMemoryOfGpuArgs{
                .va_addr = va,
                .size = aligned,
                .mmap_offset = mmap_off_in,
                .gpu_id = d.topo.gpu_id,
                .flags = flags_in,
            };
            const rc1 = linux.ioctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, @intFromPtr(&args));
            const err1 = linux.errno(rc1);
            if (err1 != .SUCCESS) {
                if (allow_small_bar_fallback) {
                    do_mmap = false;
                    args = KfdAllocMemoryOfGpuArgs{
                        .va_addr = va,
                        .size = aligned,
                        .mmap_offset = mmap_off_in,
                        .gpu_id = d.topo.gpu_id,
                        .flags = flags_in & ~KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
                    };
                    try kfdIoctlNamed(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, &args, "ALLOC_MEMORY_OF_GPU(small_bar)");
                    if (!self.devs[dev].small_bar) {
                        self.devs[dev].small_bar = true;
                        std.debug.print(
                            "[hix2] WARN: GPU {d} (gpu_id={d}) has a small PCIe BAR (Resizable BAR disabled); falling back to GPU blit staging for H2D/D2H. Enable Above 4G Decoding + Resizable BAR in BIOS for direct BAR VRAM access and multi-GPU P2P.\n",
                            .{ dev, d.topo.gpu_id },
                        );
                    }
                } else {
                    std.debug.print("[kfd_aql] ALLOC_MEMORY_OF_GPU(size={d}, flags=0x{x}) failed: errno={s} ({d})\n", .{
                        aligned, flags_in, @tagName(err1), @intFromEnum(err1),
                    });
                    return error.IoctlFailed;
                }
            }
            var mapped = false;
            errdefer freeKfdHandle(self.kfd_fd, args.handle, d.topo.gpu_id, mapped);

            var dev_ids = [_]u32{d.topo.gpu_id};
            var map_args = KfdMapMemoryToGpuArgs{
                .handle = args.handle,
                .device_ids_array_ptr = @intFromPtr(&dev_ids),
                .n_devices = 1,
            };
            try kfdIoctlNamed(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args, "MAP_MEMORY_TO_GPU");
            mapped = true;

            var host_ptr: ?[*]u8 = if (mmap_off_in != 0) @ptrFromInt(va) else null;
            if (do_mmap) {
                const m_rc = linux.mmap(
                    @ptrFromInt(va),
                    aligned,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .SHARED, .FIXED = true },
                    d.drm_fd,
                    @bitCast(args.mmap_offset),
                );
                if (linux.errno(m_rc) != .SUCCESS) return error.MmapFailed;
                host_ptr = @ptrFromInt(m_rc);
                if (zero_host) @memset(host_ptr.?[0..aligned], 0);
            }

            return .{
                .va = va,
                .size = aligned,
                .handle = args.handle,
                .host_ptr = host_ptr,
                .kind = kind,
                .dev_idx = dev,
            };
        }

        fn allocGttBuf(self: *Impl, dev: u32, bytes: usize) hal.Error!hal.GpuBuf {
            if (dev >= self.num_devs) return error.InvalidGpu;
            const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);
            const va = try reserveAlignedVa2M(self.devs[dev].ap, aligned);
            const flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
            return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, true, true, .host_pinned, false);
        }

        fn allocMemInternal(self: *Impl, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            if (dev >= self.num_devs) return error.InvalidGpu;
            const d = self.devs[dev];
            const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);

            if (kind == .host_pinned) {
                return self.allocGttBuf(dev, bytes);
            }

            // VRAM allocation (device_cached, device_uncached, or host_vram_bar)
            const va = try reserveVa(d.ap, aligned);
            var flags: u32 = KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
                KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
            var want_bar = false;
            if (kind == .device_uncached) {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
            } else if (kind == .host_vram_bar and !d.small_bar) {
                flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
                want_bar = true;
            }
            return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, want_bar, false, kind, want_bar);
        }

        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            fromCtx(ctx).freeMemInternal(buf);
        }

        fn freeMemInternal(self: *Impl, buf: hal.GpuBuf) void {
            if (buf.dev_idx >= self.num_devs) return;
            if (self.peer_maps.fetchRemove(buf.handle)) |kv| {
                const peer_mask = kv.value;
                for (0..self.num_devs) |pidx| {
                    const bit = @as(u8, 1) << @intCast(pidx);
                    if ((peer_mask & bit) != 0 and pidx != buf.dev_idx) {
                        const pgid = self.devs[pidx].topo.gpu_id;
                        var p_ids = [_]u32{pgid};
                        var p_unmap = KfdMapMemoryToGpuArgs{
                            .handle = buf.handle,
                            .device_ids_array_ptr = @intFromPtr(&p_ids),
                            .n_devices = 1,
                        };
                        _ = linux.ioctl(self.kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&p_unmap));
                    }
                }
            }
            _ = linux.munmap(@ptrFromInt(buf.va), buf.size);
            freeKfdHandle(self.kfd_fd, buf.handle, self.devs[buf.dev_idx].topo.gpu_id, true);
        }

        fn enablePeerAccess(ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
            const self = fromCtx(ctx);
            if (src_dev >= self.num_devs or dst_dev >= self.num_devs) return error.InvalidGpu;
            if (src_dev != dst_dev) {
                const bit = @as(u8, 1) << @intCast(dst_dev);
                const cur_mask = self.peer_maps.get(buf.handle) orelse 0;
                if ((cur_mask & bit) == 0) {
                    const dst_ap = self.devs[dst_dev].ap;
                    if (buf.va < dst_ap.gpuvm_base or buf.va + buf.size > dst_ap.gpuvm_limit) {
                        return error.OutOfMemory;
                    }
                    var dev_ids = [_]u32{self.devs[dst_dev].topo.gpu_id};
                    var map_args = KfdMapMemoryToGpuArgs{
                        .handle = buf.handle,
                        .device_ids_array_ptr = @intFromPtr(&dev_ids),
                        .n_devices = 1,
                    };
                    try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args);
                    self.peer_maps.put(self.allocator, buf.handle, cur_mask | bit) catch return error.OutOfMemory;
                }
            }
            return buf.va;
        }

        fn copyElfSegments(dst: []u8, parsed: elf_hsaco.ParsedElf, elf_bytes: []const u8) void {
            @memset(dst, 0);
            for (parsed.segments) |seg| {
                const dst_off: usize = @intCast(seg.vaddr - parsed.min_vaddr);
                @memcpy(dst[dst_off .. dst_off + seg.filesz], elf_bytes[seg.file_off .. seg.file_off + seg.filesz]);
            }
        }

        fn loadModuleInternal(self: *Impl, dev: u32, elf_bytes: []const u8, host_code: bool) hal.Error!hal.ModuleHandle {
            if (dev >= self.num_devs) return error.InvalidGpu;
            var parsed = elf_hsaco.parseHsaco(self.allocator, elf_bytes) catch return error.InvalidElf;
            errdefer parsed.deinit(self.allocator);

            const code_buf = if (host_code)
                try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_pinned)
            else
                try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_vram_bar);
            errdefer self.freeMemInternal(code_buf);

            if (code_buf.host_ptr) |dst| {
                copyElfSegments(dst[0..code_buf.size], parsed, elf_bytes);
                asm volatile ("sfence" ::: .{ .memory = true });
                const flush_probe: *const volatile u8 = @ptrCast(dst);
                _ = flush_probe.*;
            } else {
                const flat = self.allocator.alloc(u8, @intCast(code_buf.size)) catch return error.OutOfMemory;
                defer self.allocator.free(flat);
                copyElfSegments(flat, parsed, elf_bytes);
                try self.copyH2DInternal(code_buf, 0, flat);
            }

            const mod_idx = self.modules.items.len;
            self.modules.append(self.allocator, .{
                .dev_idx = dev,
                .vram_buf = code_buf,
                .parsed = parsed,
            }) catch return error.OutOfMemory;
            return .{ .dev_idx = dev, .idx = mod_idx };
        }

        fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
            return fromCtx(ctx).loadModuleInternal(dev, elf_bytes, false);
        }

        fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
            const self = fromCtx(ctx);
            if (mod.idx >= self.modules.items.len) return error.KernelNotFound;
            const m = self.modules.items[mod.idx];
            for (m.parsed.kernels) |k| {
                if (std.mem.eql(u8, k.name, symbol)) {
                    return .{
                        .module_idx = mod.idx,
                        .symbol_ptr = m.vram_buf.va + k.symbol_off,
                        .kernarg_size = k.kernarg_segment_size,
                        .group_segment_size = k.group_segment_fixed_size,
                        .private_segment_size = k.private_segment_fixed_size,
                        .hidden_offset = k.hidden_offset,
                    };
                }
            }
            return error.KernelNotFound;
        }

        fn createQueue(ctx: *anyopaque, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
            const self = fromCtx(ctx);
            if (dev >= self.num_devs) return error.InvalidGpu;
            const d = self.devs[dev];

            const ring_buf = try self.allocMemInternal(dev, RING_BYTES, .host_pinned);
            errdefer self.freeMemInternal(ring_buf);
            const ctrl_buf = try self.allocMemInternal(dev, 4096, .host_pinned);
            errdefer self.freeMemInternal(ctrl_buf);
            const eop_buf = try self.allocMemInternal(dev, 4096, .device_cached);
            errdefer self.freeMemInternal(eop_buf);
            const cwsr_needed = std.mem.alignForward(usize, @as(usize, d.topo.cwsr_size) + @as(usize, d.topo.ctl_stack_size) + 0x12000, 4096);
            const cwsr_alloc_sz: usize = @max(@as(usize, 0x1801000), cwsr_needed);
            const cwsr_buf = self.allocSvmCwsr(dev, cwsr_alloc_sz) catch |svm_err| blk: {
                std.debug.print("[kfd_aql] CWSR SVM ioctl failed ({s}), falling back to KFD GTT buffer\n", .{@errorName(svm_err)});
                break :blk try self.allocGttBuf(dev, cwsr_alloc_sz);
            };
            errdefer {
                if (cwsr_buf.handle != 0) {
                    self.freeMemInternal(cwsr_buf);
                } else {
                    _ = linux.munmap(@ptrFromInt(cwsr_buf.va), cwsr_buf.size);
                }
            }
            const kernarg_buf = try self.allocMemInternal(dev, KERNARG_RING_BYTES, .host_pinned);
            errdefer self.freeMemInternal(kernarg_buf);

            const base = ctrl_buf.host_ptr.?;
            const writeU32 = struct {
                fn f(p: [*]u8, off: usize, v: u32) void {
                    const ptr: *volatile u32 = @ptrCast(@alignCast(p + off));
                    ptr.* = v;
                }
            }.f;
            const writeU64 = struct {
                fn f(p: [*]u8, off: usize, v: u64) void {
                    const ptr: *volatile u64 = @ptrCast(@alignCast(p + off));
                    ptr.* = v;
                }
            }.f;

            // Populate amd_queue_t fields before CREATE_QUEUE.
            writeU64(base, 0x00, 0x0000_0001_0000_0000); // MULTI + KERNEL_DISPATCH
            writeU64(base, 0x08, ring_buf.va);
            writeU64(base, 0x10, 0);
            writeU32(base, 0x18, QUEUE_PACKETS);
            writeU64(base, 0x20, 1);
            writeU64(base, 0x38, 0); // write_dispatch_id
            writeU32(base, 0x40, @intCast(d.ap.lds_base >> 32));
            writeU32(base, 0x44, @intCast(d.ap.scratch_base >> 32));
            const cu_count: u32 = if (d.topo.gfx_target < 100000)
                @max(@as(u32, 1), d.topo.simd_count / 4)
            else
                @max(@as(u32, 1), d.topo.simd_count / 2);
            const max_wave: u32 = if (d.topo.gfx_target < 100000) 39 else 31;
            writeU32(base, 0x48, cu_count - 1); // max_cu_id
            writeU32(base, 0x4c, max_wave); // max_wave_id
            writeU64(base, 0x80, 0); // read_dispatch_id
            writeU32(base, 0x88, 0x80); // read_dispatch_id_field_base_byte_offset
            writeU32(base, 0x8c, 0);
            writeU32(base, 0xb4, 2); // AMD_QUEUE_PROPERTIES_IS_PTR64
            writeU64(base, 0xc0, 0);
            hostFence();

            var cq = KfdCreateQueueArgs{
                .ring_base_address = ring_buf.va,
                .write_pointer_address = ctrl_buf.va + 0x38,
                .read_pointer_address = ctrl_buf.va + 0x80,
                .ring_size = @intCast(RING_BYTES),
                .gpu_id = d.topo.gpu_id,
                .queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
                .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
                .queue_priority = if (priority == .high) 11 else 3,
                .eop_buffer_address = eop_buf.va,
                .eop_buffer_size = 4096,
                .ctx_save_restore_address = cwsr_buf.va,
                .ctx_save_restore_size = d.topo.cwsr_size,
                .ctl_stack_size = d.topo.ctl_stack_size,
            };
            kfdIoctl(self.kfd_fd, IOC_CREATE_QUEUE, &cq) catch |err| {
                if (cq.queue_priority != 7) {
                    cq.queue_priority = 7;
                    try kfdIoctlNamed(self.kfd_fd, IOC_CREATE_QUEUE, &cq, "CREATE_QUEUE(compute)");
                } else return err;
            };
            errdefer {
                var dq = KfdDestroyQueueArgs{ .queue_id = cq.queue_id };
                _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
            }

            const db_page_off = cq.doorbell_offset & ~@as(u64, 0x1fff);
            const db_byte_off: usize = @intCast(cq.doorbell_offset & 0x1fff);
            const db_rc = linux.mmap(
                null,
                8192,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED },
                self.kfd_fd,
                @bitCast(db_page_off),
            );
            if (linux.errno(db_rc) != .SUCCESS) return error.MmapFailed;
            const db_page: [*]align(4096) u8 = @ptrFromInt(db_rc);
            const db_ptr: *volatile u64 = @ptrCast(@alignCast(db_page + db_byte_off));

            const q_idx = self.queues.items.len;
            self.queues.append(self.allocator, QueueCtx{
                .kind = .compute_aql,
                .dev_idx = dev,
                .queue_id = cq.queue_id,
                .ring_buf = ring_buf,
                .ring_bytes = @intCast(RING_BYTES),
                .ctrl_buf = ctrl_buf,
                .eop_buf = eop_buf,
                .cwsr_buf = cwsr_buf,
                .kernarg_buf = kernarg_buf,
                .doorbell_page = db_page,
                .doorbell_ptr = db_ptr,
            }) catch return error.OutOfMemory;

            return .{ .dev_idx = dev, .idx = q_idx };
        }

        fn createSdmaQueueInternal(self: *Impl, dev: u32) hal.Error!hal.QueueHandle {
            if (dev >= self.num_devs) return error.InvalidGpu;
            const d = self.devs[dev];

            const ring_buf = try self.allocMemInternal(dev, SDMA_RING_BYTES, .host_pinned);
            errdefer self.freeMemInternal(ring_buf);
            const ctrl_buf = try self.allocMemInternal(dev, 4096, .host_pinned);
            errdefer self.freeMemInternal(ctrl_buf);
            hostFence();

            var cq = KfdCreateQueueArgs{
                .ring_base_address = ring_buf.va,
                .write_pointer_address = ctrl_buf.va + SDMA_CTRL_WPTR_OFF,
                .read_pointer_address = ctrl_buf.va + SDMA_CTRL_RPTR_OFF,
                .ring_size = @intCast(SDMA_RING_BYTES),
                .gpu_id = d.topo.gpu_id,
                .queue_type = KFD_IOC_QUEUE_TYPE_SDMA,
                .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
                .queue_priority = 7,
                .eop_buffer_address = 0,
                .eop_buffer_size = 0,
                .ctx_save_restore_address = 0,
                .ctx_save_restore_size = 0,
                .ctl_stack_size = 0,
            };
            try kfdIoctlNamed(self.kfd_fd, IOC_CREATE_QUEUE, &cq, "CREATE_QUEUE(sdma)");
            errdefer {
                var dq = KfdDestroyQueueArgs{ .queue_id = cq.queue_id };
                _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
            }

            const db_page_off = cq.doorbell_offset & ~@as(u64, 0x1fff);
            const db_byte_off: usize = @intCast(cq.doorbell_offset & 0x1fff);
            const db_rc = linux.mmap(
                null,
                8192,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED },
                self.kfd_fd,
                @bitCast(db_page_off),
            );
            if (linux.errno(db_rc) != .SUCCESS) return error.MmapFailed;
            const db_page: [*]align(4096) u8 = @ptrFromInt(db_rc);
            errdefer _ = linux.munmap(db_page, 8192);
            const db_ptr: *volatile u64 = @ptrCast(@alignCast(db_page + db_byte_off));

            const q_idx = self.queues.items.len;
            self.queues.append(self.allocator, QueueCtx{
                .kind = .sdma,
                .dev_idx = dev,
                .queue_id = cq.queue_id,
                .ring_buf = ring_buf,
                .ring_bytes = @intCast(SDMA_RING_BYTES),
                .ctrl_buf = ctrl_buf,
                .doorbell_page = db_page,
                .doorbell_ptr = db_ptr,
            }) catch return error.OutOfMemory;

            const q = &(self.queues.items[q_idx].?);
            const selftest_ptr: *volatile u32 = @ptrCast(@alignCast(ctrl_buf.host_ptr.? + SDMA_CTRL_SELFTEST_OFF));
            const magic: u32 = 0x5d3a_cafe;
            @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(selftest_ptr))), 0, .release);
            const fence_pkt = sdma_v4.encodeFence32(ctrl_buf.va + SDMA_CTRL_SELFTEST_OFF, magic);
            try sdmaEmitPacket(q, &fence_pkt);
            sdmaFlushPtr(q);

            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
            var last_poke_ns: i128 = t0_ns;
            const st_read: *const u32 = @ptrCast(@volatileCast(selftest_ptr));
            while (@atomicLoad(u32, st_read, .acquire) != magic) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                if (t1_ns - t0_ns >= 250_000_000) {
                    const rp: *const volatile u64 = @ptrCast(@alignCast(ctrl_buf.host_ptr.? + SDMA_CTRL_RPTR_OFF));
                    const wp: *const volatile u64 = @ptrCast(@alignCast(ctrl_buf.host_ptr.? + SDMA_CTRL_WPTR_OFF));
                    std.debug.print("[kfd_aql] SDMA self-test timeout: qid={d} wptr={d} rptr={d} val=0x{x}\n", .{
                        cq.queue_id, wp.*, rp.*, @atomicLoad(u32, st_read, .monotonic),
                    });
                    self.destroyQueueInternal(q_idx);
                    return error.Timeout;
                }
                if (t1_ns - last_poke_ns >= 1_000_000) {
                    hostFence();
                    q.doorbell_ptr.* = q.write_idx;
                    last_poke_ns = t1_ns;
                }
                std.atomic.spinLoopHint();
            }

            return .{ .dev_idx = dev, .idx = q_idx };
        }

        fn createCopyQueue(ctx: *anyopaque, dev: u32) hal.Error!hal.QueueHandle {
            const self = fromCtx(ctx);
            return self.createSdmaQueueInternal(dev) catch |err| {
                std.debug.print("[kfd_aql] WARN: hardware SDMA queue unavailable ({s}); falling back to compute blit copy queue\n", .{@errorName(err)});
                return createQueue(ctx, dev, .normal);
            };
        }

        fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
            fromCtx(ctx).destroyQueueInternal(q.idx);
        }

        fn destroyQueueInternal(self: *Impl, q_idx: usize) void {
            if (q_idx >= self.queues.items.len) return;
            if (self.queues.items[q_idx]) |q| {
                var dq = KfdDestroyQueueArgs{ .queue_id = q.queue_id };
                _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
                _ = linux.munmap(q.doorbell_page, 8192);
                if (q.kernarg_buf) |kb| self.freeMemInternal(kb);
                if (q.cwsr_buf) |cb| {
                    if (cb.handle != 0) {
                        self.freeMemInternal(cb);
                    } else {
                        _ = linux.munmap(@ptrFromInt(cb.va), cb.size);
                    }
                }
                if (q.eop_buf) |eb| self.freeMemInternal(eb);
                self.freeMemInternal(q.ctrl_buf);
                self.freeMemInternal(q.ring_buf);
                self.queues.items[q_idx] = null;
            }
        }

        fn waitRingSpace(q: *const QueueCtx) hal.Error!void {
            const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
            if (q.write_idx -% rptr_ptr.* < QUEUE_PACKETS - 2) return;

            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
            var last_poke_ns: i128 = t0_ns;
            while (q.write_idx -% rptr_ptr.* >= QUEUE_PACKETS - 2) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                if (t1_ns - t0_ns >= 60_000_000_000) {
                    std.debug.print("KFD ring-full timeout: wptr={d} rptr={d} cap={d}\n", .{
                        q.write_idx, rptr_ptr.*, QUEUE_PACKETS,
                    });
                    return error.Timeout;
                }
                if (t1_ns - last_poke_ns >= 1_000_000 and q.write_idx > 0) {
                    hostFence();
                    q.doorbell_ptr.* = q.write_idx - 1;
                    last_poke_ns = t1_ns;
                }
                std.atomic.spinLoopHint();
            }
        }

        fn flushQueuePtr(q: *QueueCtx) void {
            if (q.last_flushed_idx >= q.write_idx) return;
            const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
            @atomicStore(u64, wptr_ptr, q.write_idx, .release);
            hostFence();
            q.doorbell_ptr.* = q.write_idx - 1;
            q.last_flushed_idx = q.write_idx;
        }

        inline fn sdmaUsed(q: *const QueueCtx) u32 {
            const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_RPTR_OFF));
            return (@as(u32, @truncate(q.write_idx)) -% @as(u32, @truncate(rptr_ptr.*))) & (q.ring_bytes - 1);
        }

        fn sdmaFlushPtr(q: *QueueCtx) void {
            if (q.last_flushed_idx >= q.write_idx) return;
            const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_WPTR_OFF));
            @atomicStore(u64, wptr_ptr, q.write_idx, .release);
            hostFence();
            q.doorbell_ptr.* = q.write_idx;
            q.last_flushed_idx = q.write_idx;
        }

        fn sdmaWaitSpace(q: *QueueCtx, need_bytes: u32) hal.Error!void {
            if (sdmaUsed(q) +% need_bytes +% 64 < q.ring_bytes) return;
            sdmaFlushPtr(q);

            const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_RPTR_OFF));
            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
            var last_poke_ns: i128 = t0_ns;
            while (sdmaUsed(q) +% need_bytes +% 64 >= q.ring_bytes) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                if (t1_ns - t0_ns >= 60_000_000_000) {
                    std.debug.print("[kfd_aql] SDMA ring-full timeout: wptr={d} rptr={d} cap={d}\n", .{
                        q.write_idx, rptr_ptr.*, q.ring_bytes,
                    });
                    return error.Timeout;
                }
                if (t1_ns - last_poke_ns >= 1_000_000) {
                    hostFence();
                    q.doorbell_ptr.* = q.write_idx;
                    last_poke_ns = t1_ns;
                }
                std.atomic.spinLoopHint();
            }
        }

        fn sdmaEmitPacket(q: *QueueCtx, words: []const u32) hal.Error!void {
            const pkt_bytes: u32 = @intCast(words.len * 4);
            const pad: u32 = sdma_v4.ringWrapPadBytes(q.write_idx, pkt_bytes, q.ring_bytes);
            try sdmaWaitSpace(q, pkt_bytes + pad);
            const ring_bytes = q.ring_buf.host_ptr.?;
            if (pad > 0) {
                var nop_words: [8]u32 = undefined;
                const nop_dwords: usize = @intCast(pad / 4);
                sdma_v4.encodeNop(nop_words[0..nop_dwords]);
                const tail: usize = @intCast(@as(u32, @truncate(q.write_idx)) & (q.ring_bytes - 1));
                @memcpy(ring_bytes[tail..][0..pad], std.mem.sliceAsBytes(nop_words[0..nop_dwords]));
                q.write_idx += pad;
            }
            const pos: usize = @intCast(@as(u32, @truncate(q.write_idx)) & (q.ring_bytes - 1));
            @memcpy(ring_bytes[pos..][0..pkt_bytes], std.mem.sliceAsBytes(words));
            q.write_idx += pkt_bytes;
        }

        fn flushQueue(ctx: *anyopaque, q_handle: hal.QueueHandle) void {
            const self = fromCtx(ctx);
            if (q_handle.idx >= self.queues.items.len) return;
            if (self.queues.items[q_handle.idx]) |*q| {
                switch (q.kind) {
                    .compute_aql => flushQueuePtr(q),
                    .sdma => sdmaFlushPtr(q),
                }
            }
        }

        fn submitKernel(
            ctx: *anyopaque,
            q_handle: hal.QueueHandle,
            k: hal.KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*hal.Signal,
        ) hal.Error!void {
            return submitKernelEx(ctx, q_handle, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
        }

        fn submitKernelEx(
            ctx: *anyopaque,
            q_handle: hal.QueueHandle,
            k: hal.KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*hal.Signal,
            opts: hal.DispatchOpts,
        ) hal.Error!void {
            const self = fromCtx(ctx);
            if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
            const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
            if (q.kind == .sdma) return error.Unsupported;
            const kb = q.kernarg_buf orelse return error.Unsupported;

            const alloc_sz = @max(@max(@as(usize, k.kernarg_size), kernarg_bytes.len), 256);
            const aligned_sz = (alloc_sz + 63) & ~@as(usize, 63);
            if (q.kernarg_pos + aligned_sz > KERNARG_RING_BYTES) {
                q.kernarg_pos = 0;
            }
            const ka_off = q.kernarg_pos;
            q.kernarg_pos += aligned_sz;
            const ka_va = kb.va + ka_off;
            const ka_ptr = kb.host_ptr.? + ka_off;

            @memset(ka_ptr[0..aligned_sz], 0);
            if (kernarg_bytes.len > 0) {
                @memcpy(ka_ptr[0..kernarg_bytes.len], kernarg_bytes);
            }

            const dims: u16 = if (grid[2] > 1 or block[2] > 1)
                3
            else if (grid[1] > 1 or block[1] > 1)
                2
            else
                1;

            if (k.hidden_offset) |hid| {
                const h: usize = hid;
                if (h + 66 <= aligned_sz) {
                    std.mem.writeInt(u32, ka_ptr[h + 0 ..][0..4], grid[0], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 4 ..][0..4], grid[1], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 8 ..][0..4], grid[2], .little);
                    std.mem.writeInt(u16, ka_ptr[h + 12 ..][0..2], @intCast(block[0]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 14 ..][0..2], @intCast(block[1]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 16 ..][0..2], @intCast(block[2]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 64 ..][0..2], dims, .little);
                }
            }

            try waitRingSpace(q);

            const idx = q.write_idx;
            q.write_idx += 1;
            const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
            const ring_pkts: [*]AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
            const pkt = &ring_pkts[slot];

            pkt.setup = dims;
            pkt.workgroup_size_x = @intCast(block[0]);
            pkt.workgroup_size_y = @intCast(block[1]);
            pkt.workgroup_size_z = @intCast(block[2]);
            pkt.reserved0 = 0;
            pkt.grid_size_x = grid[0] * block[0];
            pkt.grid_size_y = grid[1] * block[1];
            pkt.grid_size_z = grid[2] * block[2];
            pkt.private_segment_size = k.private_segment_size;
            pkt.group_segment_size = k.group_segment_size + lds_bytes;
            pkt.kernel_object = k.symbol_ptr;
            pkt.kernarg_address = ka_va;
            pkt.reserved2 = 0;

            if (signal) |sig| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
                pkt.completion_signal = sig.handle_va;
            } else {
                pkt.completion_signal = 0;
            }

            const acq: hal.FenceScope = opts.acquire orelse if (q.seen_host_gen != self.host_write_gen) .system else .agent;
            if (acq == .system) q.seen_host_gen = self.host_write_gen;
            const rel: hal.FenceScope = opts.release orelse if (signal != null) .system else .agent;
            const header = buildDispatchHeader(opts, acq, rel);
            @atomicStore(u16, &pkt.header, header, .release);

            if (opts.flush_doorbell or signal != null or (q.write_idx - q.last_flushed_idx) >= 64) {
                flushQueuePtr(q);
            }
        }

        fn submitBarrier(
            ctx: *anyopaque,
            q_handle: hal.QueueHandle,
            deps: []const hal.Signal,
            signal: ?*hal.Signal,
        ) hal.Error!void {
            const self = fromCtx(ctx);
            if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
            const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

            if (q.kind == .sdma) {
                for (deps) |dep| {
                    const poll_pkt = sdma_v4.encodePollMemEq32(
                        dep.handle_va + @offsetOf(AmdSignal, "value"),
                        0,
                        0xffff_ffff,
                        sdma_v4.POLL_INTERVAL_DEFAULT,
                        sdma_v4.POLL_RETRY_DEFAULT,
                    );
                    try sdmaEmitPacket(q, &poll_pkt);
                }
                if (signal) |sig| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
                    const fence_pkt = sdma_v4.encodeFence32(sig.handle_va + @offsetOf(AmdSignal, "value"), 0);
                    try sdmaEmitPacket(q, &fence_pkt);
                }
                sdmaFlushPtr(q);
                return;
            }

            try waitRingSpace(q);

            const idx = q.write_idx;
            q.write_idx += 1;
            const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
            const ring_pkts: [*]AqlBarrierPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
            const pkt = &ring_pkts[slot];
            pkt.reserved0 = 0;
            pkt.reserved1 = 0;
            pkt.reserved2 = 0;
            for (0..5) |i| {
                pkt.dep_signal[i] = if (i < deps.len) deps[i].handle_va else 0;
            }
            if (signal) |sig| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
                pkt.completion_signal = sig.handle_va;
            } else {
                pkt.completion_signal = 0;
            }
            var header: u16 = HSA_PACKET_TYPE_BARRIER_AND;
            header |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
            header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
            header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
            @atomicStore(u16, &pkt.header, header, .release);

            q.seen_host_gen = self.host_write_gen;
            flushQueuePtr(q);
        }

        fn waitSignal(ctx: *anyopaque, q_handle: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
            const self = fromCtx(ctx);
            if (q_handle.idx < self.queues.items.len) {
                if (self.queues.items[q_handle.idx]) |*q| {
                    switch (q.kind) {
                        .compute_aql => flushQueuePtr(q),
                        .sdma => sdmaFlushPtr(q),
                    }
                }
            }
            const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return error.InvalidGpu));
            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
            var last_poke_ns: i128 = t0_ns;
            var spin_i: u32 = 0;

            while (true) {
                if (@atomicLoad(i64, val_ptr, .acquire) == 0) return;
                if ((spin_i & 255) == 0) {
                    var ts1: linux.timespec = undefined;
                    _ = linux.clock_gettime(.MONOTONIC, &ts1);
                    const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                    if (t1_ns - t0_ns >= @as(i128, timeout_ns)) {
                        if (q_handle.idx < self.queues.items.len) {
                            if (self.queues.items[q_handle.idx]) |q| {
                                if (q.kind == .sdma) {
                                    const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_RPTR_OFF));
                                    const wp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_WPTR_OFF));
                                    std.debug.print(
                                        "KFD SDMA waitSignal timeout: wptr={d} rptr={d} sw_wptr={d} sig={d}\n",
                                        .{ wp.*, rp.*, q.write_idx, @atomicLoad(i64, val_ptr, .monotonic) },
                                    );
                                } else {
                                    const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                                    const wp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
                                    const hdp_ok = self.devs[q.dev_idx].hdp_buf != null;
                                    const rptr_val = rp.*;
                                    const slot: usize = @intCast(rptr_val & (QUEUE_PACKETS - 1));
                                    const ring_pkts: [*]const AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
                                    const pkt = ring_pkts[slot];
                                    std.debug.print(
                                        "KFD waitSignal timeout: wptr={d} rptr={d} sig={d} hdp={} lds_hi=0x{x} scr_hi=0x{x} pkt(hdr=0x{x} wg=({d},{d},{d}) grid=({d},{d},{d}) kobj=0x{x} ka=0x{x})\n",
                                        .{
                                            wp.*,
                                            rptr_val,
                                            @atomicLoad(i64, val_ptr, .monotonic),
                                            hdp_ok,
                                            self.devs[q.dev_idx].ap.lds_base >> 32,
                                            self.devs[q.dev_idx].ap.scratch_base >> 32,
                                            pkt.header,
                                            pkt.workgroup_size_x,
                                            pkt.workgroup_size_y,
                                            pkt.workgroup_size_z,
                                            pkt.grid_size_x,
                                            pkt.grid_size_y,
                                            pkt.grid_size_z,
                                            pkt.kernel_object,
                                            pkt.kernarg_address,
                                        },
                                    );
                                }
                            }
                        }
                        return error.Timeout;
                    }
                    // Idempotent re-ring handles async MEC MAP_QUEUES / GFXOFF exit race cleanly.
                    if (t1_ns - last_poke_ns >= 1_000_000) {
                        if (q_handle.idx < self.queues.items.len) {
                            if (self.queues.items[q_handle.idx]) |q| {
                                if (q.kind == .sdma) {
                                    const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + SDMA_CTRL_RPTR_OFF));
                                    if (q.write_idx > 0 and @as(u32, @truncate(rp.*)) != @as(u32, @truncate(q.write_idx))) {
                                        hostFence();
                                        q.doorbell_ptr.* = q.write_idx;
                                    }
                                } else {
                                    const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                                    if (q.write_idx > 0 and rp.* < q.write_idx) {
                                        hostFence();
                                        q.doorbell_ptr.* = q.write_idx - 1;
                                    }
                                }
                            }
                        }
                        last_poke_ns = t1_ns;
                    }
                }
                spin_i +%= 1;
                std.atomic.spinLoopHint();
            }
        }

        fn ensureComputeBlitKernel(self: *Impl, dev: u32) hal.Error!hal.KernelDesc {
            if (dev >= self.num_devs) return error.InvalidGpu;
            if (self.devs[dev].blit_kernel) |k| return k;
            if (BLIT_COPY_HSACO.len == 0) return error.Unsupported;
            const mod = try self.loadModuleInternal(dev, BLIT_COPY_HSACO, true);
            const kernel = try getKernel(self, mod, "hix2_blit_copy");
            self.devs[dev].blit_kernel = kernel;
            return kernel;
        }

        fn ensureBlitReady(self: *Impl, dev: u32) hal.Error!void {
            if (dev >= self.num_devs) return error.InvalidGpu;
            if (self.devs[dev].blit_queue != null) return;

            const stage = try self.allocMemInternal(dev, BLIT_STAGE_BYTES, .host_pinned);
            errdefer self.freeMemInternal(stage);
            const q = try createCopyQueue(self, dev);
            errdefer self.destroyQueueInternal(q.idx);
            const sig = try allocSignal(self, dev);

            self.devs[dev].blit_stage = stage;
            self.devs[dev].blit_queue = q;
            self.devs[dev].blit_sig = sig;
        }

        fn runBlit(self: *Impl, dev: u32, dst_va: u64, src_va: u64, nbytes: usize) hal.Error!void {
            if (nbytes == 0) return;
            const d = &self.devs[dev];
            if (d.blit_poisoned) return error.Timeout;
            const q = d.blit_queue orelse return error.InvalidGpu;
            const sig_ptr = &(d.blit_sig orelse return error.InvalidGpu);
            try submitCopyAsync(self, q, dst_va, src_va, nbytes, sig_ptr);
            waitSignal(self, q, sig_ptr, 30_000_000_000) catch |err| {
                d.blit_poisoned = true;
                self.destroyQueueInternal(q.idx);
                d.blit_queue = null;
                return err;
            };
        }

        fn blitTransfer(self: *Impl, buf: hal.GpuBuf, offset: usize, src: ?[]const u8, dst: ?[]u8) hal.Error!void {
            if (buf.dev_idx >= self.num_devs) return error.InvalidGpu;
            if (self.devs[buf.dev_idx].blit_poisoned) return error.Timeout;
            const len = if (src) |s| s.len else dst.?.len;
            try self.ensureBlitReady(buf.dev_idx);
            const stage = self.devs[buf.dev_idx].blit_stage orelse return error.OutOfMemory;
            const stage_ptr = stage.host_ptr orelse return error.Unsupported;
            var pos: usize = 0;
            while (pos < len) {
                const chunk = @min(len - pos, BLIT_STAGE_BYTES);
                if (src) |s| {
                    @memcpy(stage_ptr[0..chunk], s[pos .. pos + chunk]);
                    hostFence();
                    try self.runBlit(buf.dev_idx, buf.va + offset + pos, stage.va, chunk);
                } else {
                    try self.runBlit(buf.dev_idx, stage.va, buf.va + offset + pos, chunk);
                    asm volatile ("lfence" ::: .{ .memory = true });
                    @memcpy(dst.?[pos .. pos + chunk], stage_ptr[0..chunk]);
                }
                pos += chunk;
            }
        }

        fn copyH2DInternal(self: *Impl, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            if (offset + src.len > buf.size) return error.OutOfMemory;
            if (src.len == 0) return;
            self.host_write_gen +%= 1;
            if (buf.host_ptr) |hp| {
                @memcpy(hp[offset .. offset + src.len], src);
                asm volatile ("sfence" ::: .{ .memory = true });
                const p: *const volatile u8 = @ptrCast(hp + offset);
                _ = p.*;
                return;
            }
            return self.blitTransfer(buf, offset, src, null);
        }

        fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            return fromCtx(ctx).copyH2DInternal(buf, offset, src);
        }

        fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
            const self = fromCtx(ctx);
            if (offset + dst.len > buf.size) return error.OutOfMemory;
            if (dst.len == 0) return;
            if (buf.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                @memcpy(dst, hp[offset .. offset + dst.len]);
                return;
            }
            return self.blitTransfer(buf, offset, null, dst);
        }

        fn pollSignal(_: *anyopaque, sig: *const hal.Signal) bool {
            const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return true));
            return @atomicLoad(i64, val_ptr, .acquire) == 0;
        }

        fn submitCopyAsync(
            ctx: *anyopaque,
            q_handle: hal.QueueHandle,
            dst_va: u64,
            src_va: u64,
            nbytes: usize,
            signal: ?*hal.Signal,
        ) hal.Error!void {
            const self = fromCtx(ctx);
            if (q_handle.dev_idx >= self.num_devs) return error.InvalidGpu;
            if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
            const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

            if (q.kind == .sdma) {
                if (nbytes > 0) {
                    var off: usize = 0;
                    while (off < nbytes) {
                        const chunk: u32 = @intCast(@min(nbytes - off, sdma_v4.COPY_MAX_BYTES));
                        const pkt = sdma_v4.encodeCopyLinear(dst_va + off, src_va + off, chunk);
                        try sdmaEmitPacket(q, &pkt);
                        off += chunk;
                    }
                }
                if (signal) |sig| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
                    const fence_pkt = sdma_v4.encodeFence32(sig.handle_va + @offsetOf(AmdSignal, "value"), 0);
                    try sdmaEmitPacket(q, &fence_pkt);
                }
                sdmaFlushPtr(q);
                return;
            }

            if (nbytes == 0) {
                if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
                return;
            }
            const k = try self.ensureComputeBlitKernel(q_handle.dev_idx);
            const args = BlitCopyArgs{
                .dst_va = dst_va,
                .src_va = src_va,
                .nbytes = @intCast(nbytes),
            };
            const n_work: usize = if (((dst_va | src_va) & 15) == 0) (nbytes + 15) / 16 else nbytes;
            const blocks: u32 = @intCast(@min(@max((n_work + 255) / 256, 1), 32));
            try submitKernelEx(ctx, q_handle, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal, .{ .acquire = .system, .release = .system });
        }

        fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
            const self = fromCtx(ctx);
            if (dev >= self.num_devs) return error.InvalidGpu;
            const d = &self.devs[dev];
            const idx: usize = if (d.sig_free_len > 0) blk: {
                d.sig_free_len -= 1;
                break :blk d.sig_free_stack[d.sig_free_len];
            } else blk: {
                if (d.sig_next >= SIG_POOL_CAP) return error.OutOfMemory;
                const i = d.sig_next;
                d.sig_next += 1;
                break :blk i;
            };
            const off = idx * 64;
            const sig: *AmdSignal = @ptrCast(@alignCast(d.sig_pool_buf.host_ptr.? + off));
            sig.* = .{
                .kind = 1, // AMD_SIGNAL_KIND_USER
                .value = 1,
                .event_mailbox_ptr = 0,
                .event_id = 0,
                .reserved1 = 0,
                .start_ts = 0,
                .end_ts = 0,
                .queue_ptr = 0,
                .reserved3 = .{ 0, 0 },
            };
            return .{
                .handle_va = d.sig_pool_buf.va + off,
                .host_ptr = @ptrCast(&sig.value),
            };
        }

        fn freeSignal(ctx: *anyopaque, dev: u32, sig: hal.Signal) void {
            const self = fromCtx(ctx);
            if (dev >= self.num_devs) return;
            const d = &self.devs[dev];
            if (sig.handle_va < d.sig_pool_buf.va) return;
            const off = sig.handle_va - d.sig_pool_buf.va;
            if (off >= SIG_POOL_CAP * 64 or (off & 63) != 0) return;
            if (d.sig_free_len < SIG_POOL_CAP) {
                d.sig_free_stack[d.sig_free_len] = @intCast(off / 64);
                d.sig_free_len += 1;
            }
        }
    };
};

pub const KfdAql = if (builtin.os.tag == .linux) KfdAqlLinux.Impl else KfdAqlStub;

test "buildDispatchHeader encodes barrier and fence scopes" {
    const h_agent = buildDispatchHeader(.{ .barrier = true }, .agent, .agent);
    try std.testing.expectEqual(@as(u16, 2 | (1 << 8) | (1 << 9) | (1 << 11)), h_agent);
    const h_nobar = buildDispatchHeader(.{ .barrier = false }, .none, .system);
    try std.testing.expectEqual(@as(u16, 2 | (0 << 8) | (0 << 9) | (2 << 11)), h_nobar);
}

test "sdma_v4 encodes copy, fence, poll_mem, and nop packets" {
    const cp = sdma_v4.encodeCopyLinear(0x0000_0005_0000_0000, 0x0000_0006_0000_0000, 4096);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4095, 0, 0x0000_0000, 6, 0x0000_0000, 5 }, &cp);

    const fn_pkt = sdma_v4.encodeFence32(0x0000_0007_ffff_fffc, 0x1234_5678);
    try std.testing.expectEqualSlices(u32, &.{ 5, 0xffff_fffc, 0x7, 0x1234_5678 }, &fn_pkt);

    const pl = sdma_v4.encodePollMemEq32(0x0000_0005_0000_0008, 0, 0xffff_ffff, 4, 0xfff);
    try std.testing.expectEqualSlices(u32, &.{ 0xb000_0008, 8, 5, 0, 0xffff_ffff, 0x0fff_0004 }, &pl);

    var n1: [1]u32 = undefined;
    sdma_v4.encodeNop(&n1);
    try std.testing.expectEqualSlices(u32, &.{0}, &n1);

    var n2: [2]u32 = undefined;
    sdma_v4.encodeNop(&n2);
    try std.testing.expectEqualSlices(u32, &.{ 1 << 16, 0 }, &n2);

    var n6: [6]u32 = undefined;
    sdma_v4.encodeNop(&n6);
    try std.testing.expectEqualSlices(u32, &.{ 5 << 16, 0, 0, 0, 0, 0 }, &n6);
}

test "sdma_v4 ringWrapPadBytes and chunk counting" {
    // 256 KiB ring: 28-byte COPY_LINEAR at offset (256KiB - 16) needs 16B NOP pad -> wraps to offset 0
    const large_ring_bytes: u32 = 256 * 1024;
    const pkt_bytes: u32 = sdma_v4.COPY_DWORDS * 4;
    try std.testing.expectEqual(@as(u32, 0), sdma_v4.ringWrapPadBytes(large_ring_bytes - 28, pkt_bytes, large_ring_bytes));
    try std.testing.expectEqual(@as(u32, 16), sdma_v4.ringWrapPadBytes(large_ring_bytes - 16, pkt_bytes, large_ring_bytes));

    // Simulate wrapping a 28-byte packet past ring_bytes into a 256B ring slice
    const ring_bytes: u32 = 256;
    const pad = sdma_v4.ringWrapPadBytes(ring_bytes - 16, pkt_bytes, ring_bytes);
    try std.testing.expectEqual(@as(u32, 16), pad);
    var ring: [ring_bytes / 4]u32 = @splat(0xdead_beef);
    var wptr: u64 = ring_bytes - 16;
    if (pad > 0) {
        const tail: usize = @intCast((@as(u32, @truncate(wptr)) & (ring_bytes - 1)) / 4);
        const nop_dw: usize = @intCast(pad / 4);
        sdma_v4.encodeNop(ring[tail .. tail + nop_dw]);
        wptr += pad;
    }
    try std.testing.expectEqual(@as(u32, 3 << 16), ring[(ring_bytes - 16) / 4]);
    const cp = sdma_v4.encodeCopyLinear(0x2000, 0x1000, 64);
    const pos: usize = @intCast((@as(u32, @truncate(wptr)) & (ring_bytes - 1)) / 4);
    try std.testing.expectEqual(@as(usize, 0), pos);
    @memcpy(ring[pos .. pos + cp.len], &cp);
    wptr += pkt_bytes;
    try std.testing.expectEqual(@as(u64, ring_bytes + pkt_bytes), wptr);
    try std.testing.expectEqualSlices(u32, &cp, ring[0..sdma_v4.COPY_DWORDS]);

    // Chunk counts: COPY_MAX_BYTES -> 1 packet, COPY_MAX_BYTES + 1 -> 2, 16 MiB -> 5
    const countChunks = struct {
        fn f(n: usize) usize {
            var off: usize = 0;
            var cnt: usize = 0;
            while (off < n) : (cnt += 1) {
                off += @min(n - off, sdma_v4.COPY_MAX_BYTES);
            }
            return cnt;
        }
    }.f;
    try std.testing.expectEqual(@as(usize, 1), countChunks(sdma_v4.COPY_MAX_BYTES));
    try std.testing.expectEqual(@as(usize, 2), countChunks(sdma_v4.COPY_MAX_BYTES + 1));
    try std.testing.expectEqual(@as(usize, 5), countChunks(16 * 1024 * 1024));
}

test "sumKfdVramBanks aggregates non-ReBAR FB_PUBLIC + FB_PRIVATE banks" {
    const mib: u64 = 1024 * 1024;
    const banks = [_]KfdMemBankInfo{
        .{ .heap_type = 1, .size_bytes = 256 * mib, .used_bytes = 12 * mib }, // FB_PUBLIC (BAR)
        .{ .heap_type = 2, .size_bytes = 16128 * mib, .used_bytes = 100 * mib }, // FB_PRIVATE
        .{ .heap_type = 0, .size_bytes = 65536 * mib, .used_bytes = 0 }, // SYSTEM (ignored)
        .{ .heap_type = 3, .size_bytes = 4096 * mib, .used_bytes = 0 }, // GART (ignored)
    };
    const sum = sumKfdVramBanks(&banks);
    try std.testing.expectEqual(16384 * mib, sum.total_bytes);
    try std.testing.expectEqual((16384 - 112) * mib, sum.free_bytes);

    // Fallback when used_memory is absent on one FB bank -> free_bytes = 0, total still sums
    const no_used = [_]KfdMemBankInfo{
        .{ .heap_type = 1, .size_bytes = 256 * mib, .used_bytes = 8 * mib },
        .{ .heap_type = 2, .size_bytes = 7936 * mib, .used_bytes = null },
    };
    const sum_no_used = sumKfdVramBanks(&no_used);
    try std.testing.expectEqual(8192 * mib, sum_no_used.total_bytes);
    try std.testing.expectEqual(@as(u64, 0), sum_no_used.free_bytes);

    // Fallback when heap_type missing on bank 0
    const legacy = [_]KfdMemBankInfo{
        .{ .heap_type = null, .size_bytes = 8192 * mib, .used_bytes = null },
    };
    const sum_legacy = sumKfdVramBanks(&legacy);
    try std.testing.expectEqual(8192 * mib, sum_legacy.total_bytes);
}
