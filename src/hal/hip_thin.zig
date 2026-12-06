const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const hal = @import("hal.zig");

const hipError_t = c_int;
const hipSuccess: hipError_t = 0;

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub const HipModule = ?*anyopaque;
pub const HipFunction = ?*anyopaque;
pub const HipStream = ?*anyopaque;
pub const HipGraph = ?*anyopaque;
pub const HipGraphExec = ?*anyopaque;
pub const HipEvent = ?*anyopaque;

const FnHipInit = *const fn (flags: c_uint) callconv(.c) hipError_t;
const FnHipSetDevice = *const fn (device_id: c_int) callconv(.c) hipError_t;
const FnHipGetDeviceCount = *const fn (count: *c_int) callconv(.c) hipError_t;
const FnHipMalloc = *const fn (ptr: *?*anyopaque, size: usize) callconv(.c) hipError_t;
const FnHipFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipMemGetInfo = *const fn (free: *usize, total: *usize) callconv(.c) hipError_t;
const FnHipHostMalloc = *const fn (ptr: *?*anyopaque, size: usize, flags: c_uint) callconv(.c) hipError_t;
const FnHipHostFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipHostGetDevicePointer = *const fn (dptr: *?*anyopaque, host: ?*anyopaque, flags: c_uint) callconv(.c) hipError_t;
const FnHipMemcpy = *const fn (dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: c_int) callconv(.c) hipError_t;
const FnHipMemcpyAsync = *const fn (dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: c_int, stream: HipStream) callconv(.c) hipError_t;
const FnHipMemsetAsync = *const fn (dst: ?*anyopaque, val: c_int, bytes: usize, stream: HipStream) callconv(.c) hipError_t;
const FnHipModuleLoadData = *const fn (mod: *HipModule, image: *const anyopaque) callconv(.c) hipError_t;
const FnHipModuleUnload = *const fn (mod: HipModule) callconv(.c) hipError_t;
const FnHipModuleGetFunction = *const fn (func: *HipFunction, mod: HipModule, name: [*:0]const u8) callconv(.c) hipError_t;
const FnHipModuleLaunchKernel = *const fn (
    f: HipFunction,
    gx: c_uint,
    gy: c_uint,
    gz: c_uint,
    bx: c_uint,
    by: c_uint,
    bz: c_uint,
    shared: c_uint,
    stream: HipStream,
    params: [*]?*anyopaque,
    extra: ?[*]?*anyopaque,
) callconv(.c) hipError_t;
const FnHipStreamCreateWithFlags = *const fn (stream: *HipStream, flags: c_uint) callconv(.c) hipError_t;
const FnHipStreamDestroy = *const fn (stream: HipStream) callconv(.c) hipError_t;
const FnHipStreamSynchronize = *const fn (stream: HipStream) callconv(.c) hipError_t;
const FnHipStreamBeginCapture = *const fn (stream: HipStream, mode: c_int) callconv(.c) hipError_t;
const FnHipStreamEndCapture = *const fn (stream: HipStream, graph: *HipGraph) callconv(.c) hipError_t;
const FnHipGraphInstantiate = *const fn (
    exec: *HipGraphExec,
    graph: HipGraph,
    err_node: ?*?*anyopaque,
    log: ?[*]u8,
    log_size: usize,
) callconv(.c) hipError_t;
const FnHipGraphLaunch = *const fn (exec: HipGraphExec, stream: HipStream) callconv(.c) hipError_t;
const FnHipGraphDestroy = *const fn (graph: HipGraph) callconv(.c) hipError_t;
const FnHipGraphExecDestroy = *const fn (exec: HipGraphExec) callconv(.c) hipError_t;
const FnHipEventCreateWithFlags = *const fn (ev: *HipEvent, flags: c_uint) callconv(.c) hipError_t;
const FnHipEventDestroy = *const fn (ev: HipEvent) callconv(.c) hipError_t;
const FnHipEventRecord = *const fn (ev: HipEvent, stream: HipStream) callconv(.c) hipError_t;
const FnHipEventSynchronize = *const fn (ev: HipEvent) callconv(.c) hipError_t;
const FnHipmacGetMetrics = *const fn (device: c_int, out: *hal.HipmacMetrics) callconv(.c) hipError_t;

const hipMemcpyHostToDevice: c_int = 1;
const hipMemcpyDeviceToHost: c_int = 2;
const hipMemcpyDeviceToDevice: c_int = 3;

fn openHipLib(allocator: std.mem.Allocator) hal.Error!std.DynLib {
    const candidates: []const []const u8 = if (builtin.os.tag == .macos) &.{
        "libamdhip64.dylib",
        build_options.hipmac_lib_dir ++ "/libamdhip64.dylib",
    } else &.{
        "libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so",
        "/opt/rocm/lib64/libamdhip64.so",
    };
    for (candidates) |path| {
        if (std.DynLib.open(path)) |lib| return lib else |_| {}
    }
    if (builtin.os.tag == .macos) {
        if (std.c.getenv("HIPMAC_ROOT")) |root_c| {
            const root = std.mem.span(root_c);
            const full = std.fmt.allocPrint(allocator, "{s}/zig-out/lib/libamdhip64.dylib", .{root}) catch return error.DynLibFailed;
            defer allocator.free(full);
            if (std.DynLib.open(full)) |lib| return lib else |_| {}
        }
    } else {
        if (std.c.getenv("ROCM_PATH")) |rocm_c| {
            const rocm = std.mem.span(rocm_c);
            const full = std.fmt.allocPrint(allocator, "{s}/lib/libamdhip64.so", .{rocm}) catch return error.DynLibFailed;
            defer allocator.free(full);
            if (std.DynLib.open(full)) |lib| return lib else |_| {}
        }
    }
    return error.DynLibFailed;
}

fn loadSym(comptime T: type, lib: *std.DynLib, name: [:0]const u8) hal.Error!T {
    return lib.lookup(T, name) orelse return error.DynLibFailed;
}

pub const Device = struct {
    lib: std.DynLib,
    device_id: c_int,
    stream: HipStream,
    vram_allocated: usize = 0,
    hipSetDevice: FnHipSetDevice,
    hipGetDeviceCount: FnHipGetDeviceCount,
    hipMalloc: FnHipMalloc,
    hipFree: FnHipFree,
    hipMemGetInfo: FnHipMemGetInfo,
    hipHostMalloc: FnHipHostMalloc,
    hipHostFree: FnHipHostFree,
    hipHostGetDevicePointer: FnHipHostGetDevicePointer,
    hipMemcpy: FnHipMemcpy,
    hipMemcpyAsync: FnHipMemcpyAsync,
    hipMemsetAsync: FnHipMemsetAsync,
    hipModuleLoadData: FnHipModuleLoadData,
    hipModuleUnload: FnHipModuleUnload,
    hipModuleGetFunction: FnHipModuleGetFunction,
    hipModuleLaunchKernel: FnHipModuleLaunchKernel,
    hipStreamCreateWithFlags: FnHipStreamCreateWithFlags,
    hipStreamDestroy: FnHipStreamDestroy,
    hipStreamSynchronize: FnHipStreamSynchronize,
    hipStreamBeginCapture: FnHipStreamBeginCapture,
    hipStreamEndCapture: FnHipStreamEndCapture,
    hipGraphInstantiate: FnHipGraphInstantiate,
    hipGraphLaunch: FnHipGraphLaunch,
    hipGraphDestroy: FnHipGraphDestroy,
    hipGraphExecDestroy: FnHipGraphExecDestroy,
    hipEventCreateWithFlags: FnHipEventCreateWithFlags,
    hipEventDestroy: FnHipEventDestroy,
    hipEventRecord: FnHipEventRecord,
    hipEventSynchronize: FnHipEventSynchronize,
    hipmacGetMetrics: ?FnHipmacGetMetrics,

    pub fn init(allocator: std.mem.Allocator, device_id: u32) hal.Error!Device {
        if (builtin.os.tag == .macos) {
            // Default hipmac concurrency settings (user env vars still win via overwrite=0).
            _ = setenv("HIPMAC_BATCH", "64", 0);
            _ = setenv("HIPMAC_IB", "1", 0);
            _ = setenv("HIPMAC_IB_ELIDE", "1", 0);
        }

        var lib = try openHipLib(allocator);
        errdefer lib.close();

        const hipInit = try loadSym(FnHipInit, &lib, "hipInit");
        const hipSetDevice = try loadSym(FnHipSetDevice, &lib, "hipSetDevice");
        const hipGetDeviceCount = try loadSym(FnHipGetDeviceCount, &lib, "hipGetDeviceCount");
        const hipMalloc = try loadSym(FnHipMalloc, &lib, "hipMalloc");
        const hipFree = try loadSym(FnHipFree, &lib, "hipFree");
        const hipMemGetInfo = try loadSym(FnHipMemGetInfo, &lib, "hipMemGetInfo");
        const hipHostMalloc = try loadSym(FnHipHostMalloc, &lib, "hipHostMalloc");
        const hipHostFree = try loadSym(FnHipHostFree, &lib, "hipHostFree");
        const hipHostGetDevicePointer = try loadSym(FnHipHostGetDevicePointer, &lib, "hipHostGetDevicePointer");
        const hipMemcpy = try loadSym(FnHipMemcpy, &lib, "hipMemcpy");
        const hipMemcpyAsync = try loadSym(FnHipMemcpyAsync, &lib, "hipMemcpyAsync");
        const hipMemsetAsync = try loadSym(FnHipMemsetAsync, &lib, "hipMemsetAsync");
        const hipModuleLoadData = try loadSym(FnHipModuleLoadData, &lib, "hipModuleLoadData");
        const hipModuleUnload = try loadSym(FnHipModuleUnload, &lib, "hipModuleUnload");
        const hipModuleGetFunction = try loadSym(FnHipModuleGetFunction, &lib, "hipModuleGetFunction");
        const hipModuleLaunchKernel = try loadSym(FnHipModuleLaunchKernel, &lib, "hipModuleLaunchKernel");
        const hipStreamCreateWithFlags = try loadSym(FnHipStreamCreateWithFlags, &lib, "hipStreamCreateWithFlags");
        const hipStreamDestroy = try loadSym(FnHipStreamDestroy, &lib, "hipStreamDestroy");
        const hipStreamSynchronize = try loadSym(FnHipStreamSynchronize, &lib, "hipStreamSynchronize");
        const hipStreamBeginCapture = try loadSym(FnHipStreamBeginCapture, &lib, "hipStreamBeginCapture");
        const hipStreamEndCapture = try loadSym(FnHipStreamEndCapture, &lib, "hipStreamEndCapture");
        const hipGraphInstantiate = try loadSym(FnHipGraphInstantiate, &lib, "hipGraphInstantiate");
        const hipGraphLaunch = try loadSym(FnHipGraphLaunch, &lib, "hipGraphLaunch");
        const hipGraphDestroy = try loadSym(FnHipGraphDestroy, &lib, "hipGraphDestroy");
        const hipGraphExecDestroy = try loadSym(FnHipGraphExecDestroy, &lib, "hipGraphExecDestroy");
        const hipEventCreateWithFlags = try loadSym(FnHipEventCreateWithFlags, &lib, "hipEventCreateWithFlags");
        const hipEventDestroy = try loadSym(FnHipEventDestroy, &lib, "hipEventDestroy");
        const hipEventRecord = try loadSym(FnHipEventRecord, &lib, "hipEventRecord");
        const hipEventSynchronize = try loadSym(FnHipEventSynchronize, &lib, "hipEventSynchronize");
        const hipmacGetMetrics = lib.lookup(FnHipmacGetMetrics, "hipmacGetMetrics");

        if (hipInit(0) != hipSuccess) return error.HipInitFailed;
        var count: c_int = 0;
        if (hipGetDeviceCount(&count) != hipSuccess or count <= 0) return error.HipNoDevice;
        const dev: c_int = @intCast(device_id);
        if (dev >= count) return error.HipNoDevice;
        if (hipSetDevice(dev) != hipSuccess) return error.HipNoDevice;

        var stream: HipStream = null;
        // hipStreamNonBlocking == 1 avoids implicit null-stream serialization
        if (hipStreamCreateWithFlags(&stream, 1) != hipSuccess) return error.HipInitFailed;

        return .{
            .lib = lib,
            .device_id = dev,
            .stream = stream,
            .hipSetDevice = hipSetDevice,
            .hipGetDeviceCount = hipGetDeviceCount,
            .hipMalloc = hipMalloc,
            .hipFree = hipFree,
            .hipMemGetInfo = hipMemGetInfo,
            .hipHostMalloc = hipHostMalloc,
            .hipHostFree = hipHostFree,
            .hipHostGetDevicePointer = hipHostGetDevicePointer,
            .hipMemcpy = hipMemcpy,
            .hipMemcpyAsync = hipMemcpyAsync,
            .hipMemsetAsync = hipMemsetAsync,
            .hipModuleLoadData = hipModuleLoadData,
            .hipModuleUnload = hipModuleUnload,
            .hipModuleGetFunction = hipModuleGetFunction,
            .hipModuleLaunchKernel = hipModuleLaunchKernel,
            .hipStreamCreateWithFlags = hipStreamCreateWithFlags,
            .hipStreamDestroy = hipStreamDestroy,
            .hipStreamSynchronize = hipStreamSynchronize,
            .hipStreamBeginCapture = hipStreamBeginCapture,
            .hipStreamEndCapture = hipStreamEndCapture,
            .hipGraphInstantiate = hipGraphInstantiate,
            .hipGraphLaunch = hipGraphLaunch,
            .hipGraphDestroy = hipGraphDestroy,
            .hipGraphExecDestroy = hipGraphExecDestroy,
            .hipEventCreateWithFlags = hipEventCreateWithFlags,
            .hipEventDestroy = hipEventDestroy,
            .hipEventRecord = hipEventRecord,
            .hipEventSynchronize = hipEventSynchronize,
            .hipmacGetMetrics = hipmacGetMetrics,
        };
    }

    pub fn deinit(self: *Device) void {
        if (self.stream != null) _ = self.hipStreamDestroy(self.stream);
        self.lib.close();
    }

    pub fn alloc(self: *Device, bytes: usize) hal.Error!hal.DeviceBuf {
        const alloc_bytes = @max(bytes, 64);
        var ptr: ?*anyopaque = null;
        if (self.hipMalloc(&ptr, alloc_bytes) != hipSuccess or ptr == null) return error.HipAllocFailed;
        self.vram_allocated += alloc_bytes;
        return .{ .ptr = ptr, .bytes = alloc_bytes };
    }

    pub fn free(self: *Device, buf: hal.DeviceBuf) void {
        if (buf.ptr) |p| {
            _ = self.hipFree(p);
            self.vram_allocated -|= buf.bytes;
        }
    }

    pub fn allocPinned(self: *Device, bytes: usize) hal.Error!hal.PinnedBuf {
        const alloc_bytes = @max(bytes, 64);
        var hptr: ?*anyopaque = null;
        if (self.hipHostMalloc(&hptr, alloc_bytes, 0) != hipSuccess or hptr == null) return error.HipAllocFailed;
        var dptr: ?*anyopaque = null;
        if (self.hipHostGetDevicePointer(&dptr, hptr, 0) != hipSuccess or dptr == null) {
            _ = self.hipHostFree(hptr);
            return error.HipAllocFailed;
        }
        return .{ .host_ptr = hptr, .dev_ptr = dptr, .bytes = alloc_bytes };
    }

    pub fn freePinned(self: *Device, buf: hal.PinnedBuf) void {
        if (buf.host_ptr) |p| _ = self.hipHostFree(p);
    }

    pub fn htod(self: *Device, dst: hal.DeviceBuf, src: []const u8) hal.Error!void {
        if (src.len == 0) return;
        try self.htodAsync(dst, src);
        try self.sync();
    }

    pub fn htodAsync(self: *Device, dst: hal.DeviceBuf, src: []const u8) hal.Error!void {
        if (src.len == 0) return;
        if (self.hipMemcpyAsync(dst.ptr, src.ptr, src.len, hipMemcpyHostToDevice, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn htodOffsetAsync(self: *Device, dst: hal.DeviceBuf, dst_off: usize, src: []const u8) hal.Error!void {
        if (src.len == 0) return;
        const dst_p: ?*anyopaque = @ptrFromInt(@intFromPtr(dst.ptr.?) + dst_off);
        if (self.hipMemcpyAsync(dst_p, src.ptr, src.len, hipMemcpyHostToDevice, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn dtoh(self: *Device, dst: []u8, src: hal.DeviceBuf) hal.Error!void {
        if (dst.len == 0) return;
        try self.dtohAsync(dst, src);
        try self.sync();
    }

    pub fn dtohAsync(self: *Device, dst: []u8, src: hal.DeviceBuf) hal.Error!void {
        if (dst.len == 0) return;
        if (self.hipMemcpyAsync(dst.ptr, src.ptr, dst.len, hipMemcpyDeviceToHost, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn dtohOffsetAsync(self: *Device, dst: []u8, src: hal.DeviceBuf, src_off: usize) hal.Error!void {
        if (dst.len == 0) return;
        const src_p: ?*const anyopaque = @ptrFromInt(@intFromPtr(src.ptr.?) + src_off);
        if (self.hipMemcpyAsync(dst.ptr, src_p, dst.len, hipMemcpyDeviceToHost, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn dtodAsync(self: *Device, dst: hal.DeviceBuf, src: hal.DeviceBuf, bytes: usize) hal.Error!void {
        if (bytes == 0) return;
        if (self.hipMemcpyAsync(dst.ptr, src.ptr, bytes, hipMemcpyDeviceToDevice, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn dtodOffsetAsync(
        self: *Device,
        dst: hal.DeviceBuf,
        dst_off: usize,
        src: hal.DeviceBuf,
        src_off: usize,
        bytes: usize,
    ) hal.Error!void {
        if (bytes == 0) return;
        const dp: ?*anyopaque = @ptrFromInt(@intFromPtr(dst.ptr.?) + dst_off);
        const sp: ?*const anyopaque = @ptrFromInt(@intFromPtr(src.ptr.?) + src_off);
        if (self.hipMemcpyAsync(dp, sp, bytes, hipMemcpyDeviceToDevice, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn memsetAsync(self: *Device, dst: hal.DeviceBuf, val: u8, bytes: usize) hal.Error!void {
        if (bytes == 0) return;
        if (self.hipMemsetAsync(dst.ptr, @as(c_int, val), bytes, self.stream) != hipSuccess) return error.HipCopyFailed;
    }

    pub fn loadModuleData(self: *Device, bytes: []const u8) hal.Error!HipModule {
        var mod: HipModule = null;
        if (self.hipModuleLoadData(&mod, bytes.ptr) != hipSuccess or mod == null) return error.HipModuleLoadFailed;
        return mod;
    }

    pub fn unloadModule(self: *Device, mod: HipModule) void {
        if (mod != null) _ = self.hipModuleUnload(mod);
    }

    pub fn getFunction(self: *Device, mod: HipModule, name: [:0]const u8) hal.Error!HipFunction {
        var f: HipFunction = null;
        if (self.hipModuleGetFunction(&f, mod, name.ptr) != hipSuccess or f == null) return error.HipKernelLookupFailed;
        return f;
    }

    pub fn launch(
        self: *Device,
        f: HipFunction,
        gx: u32,
        gy: u32,
        bx: u32,
        params: []?*anyopaque,
    ) hal.Error!void {
        return self.launch3D(f, gx, gy, 1, bx, params);
    }

    pub fn launch3D(
        self: *Device,
        f: HipFunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        params: []?*anyopaque,
    ) hal.Error!void {
        const rc = self.hipModuleLaunchKernel(f, gx, gy, gz, bx, 1, 1, 0, self.stream, params.ptr, null);
        if (rc != hipSuccess) return error.HipLaunchFailed;
    }

    pub fn memInfo(self: *Device) hal.Error!struct { free: usize, total: usize } {
        var f: usize = 0;
        var t: usize = 0;
        if (self.hipMemGetInfo(&f, &t) != hipSuccess) return error.HipNoDevice;
        return .{ .free = f, .total = t };
    }

    pub fn sync(self: *Device) hal.Error!void {
        if (self.hipStreamSynchronize(self.stream) != hipSuccess) return error.HipSyncFailed;
    }

    pub fn beginCapture(self: *Device) hal.Error!void {
        // hipStreamCaptureModeThreadLocal == 1
        if (self.hipStreamBeginCapture(self.stream, 1) != hipSuccess) return error.HipGraphFailed;
    }

    pub fn endCapture(self: *Device) hal.Error!HipGraph {
        var g: HipGraph = null;
        if (self.hipStreamEndCapture(self.stream, &g) != hipSuccess or g == null) return error.HipGraphFailed;
        return g;
    }

    pub fn instantiateGraph(self: *Device, g: HipGraph) hal.Error!HipGraphExec {
        var exec: HipGraphExec = null;
        if (self.hipGraphInstantiate(&exec, g, null, null, 0) != hipSuccess or exec == null) return error.HipGraphFailed;
        return exec;
    }

    pub fn launchGraph(self: *Device, exec: HipGraphExec) hal.Error!void {
        if (self.hipGraphLaunch(exec, self.stream) != hipSuccess) return error.HipGraphFailed;
    }

    pub fn destroyGraph(self: *Device, g: HipGraph) void {
        if (g != null) _ = self.hipGraphDestroy(g);
    }

    pub fn destroyGraphExec(self: *Device, exec: HipGraphExec) void {
        if (exec != null) _ = self.hipGraphExecDestroy(exec);
    }

    pub fn createEvent(self: *Device) hal.Error!HipEvent {
        var ev: HipEvent = null;
        // hipEventDisableTiming == 0x2
        if (self.hipEventCreateWithFlags(&ev, 0x2) != hipSuccess or ev == null) return error.HipEventFailed;
        return ev;
    }

    pub fn destroyEvent(self: *Device, ev: HipEvent) void {
        if (ev != null) _ = self.hipEventDestroy(ev);
    }

    pub fn recordEvent(self: *Device, ev: HipEvent) hal.Error!void {
        if (self.hipEventRecord(ev, self.stream) != hipSuccess) return error.HipEventFailed;
    }

    pub fn syncEvent(self: *Device, ev: HipEvent) hal.Error!void {
        if (self.hipEventSynchronize(ev) != hipSuccess) return error.HipEventFailed;
    }

    pub fn metrics(self: *Device) ?hal.HipmacMetrics {
        const getm = self.hipmacGetMetrics orelse return null;
        var m: hal.HipmacMetrics = .{};
        if (getm(self.device_id, &m) != hipSuccess) return null;
        return m;
    }
};
