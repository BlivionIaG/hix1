const std = @import("std");

pub const Error = error{
    DynLibFailed,
    HipInitFailed,
    HipNoDevice,
    HipAllocFailed,
    HipCopyFailed,
    HipModuleLoadFailed,
    HipKernelLookupFailed,
    HipLaunchFailed,
    HipSyncFailed,
    HipGraphFailed,
    HipEventFailed,
};

pub const HipmacMetrics = extern struct {
    size: u32 = @sizeOf(HipmacMetrics),
    valid: u32 = 0,
    sclk_mhz: u32 = 0,
    sclk_avg_mhz: u32 = 0,
    sclk_target_mhz: u32 = 0,
    gfx_level: u32 = 0,
    gfx_levels: u32 = 0,
    mclk_mhz: u32 = 0,
    mclk_avg_mhz: u32 = 0,
    mem_level: u32 = 0,
    mem_levels: u32 = 0,
    socclk_mhz: u32 = 0,
    soc_level: u32 = 0,
    soc_levels: u32 = 0,
    activity_percent: u32 = 0,
    power_w: u32 = 0,
    power_limit_w: u32 = 0,
    power_limit_default_w: u32 = 0,
    power_limit_min_w: u32 = 0,
    power_limit_max_w: u32 = 0,
    temp_edge_c: i32 = 0,
    temp_hotspot_c: i32 = 0,
    temp_hbm_c: i32 = 0,
    temp_vrsoc_c: i32 = 0,
    temp_vrmem_c: i32 = 0,
    fan_rpm: u32 = 0,
    fan_percent: u32 = 0,
    vddgfx_mv: u32 = 0,
    features: u32 = 0,
    throttle: u32 = 0,
    dpm_mode: u32 = 0,
    boot_age_s: u32 = 0,
    session_s: u32 = 0,
    sample_us: u32 = 0,
    timestamp_ns: u64 = 0,
    fclk_mhz: u32 = 0,
    power_instant_w: u32 = 0,
};

pub const DeviceBuf = struct {
    ptr: ?*anyopaque = null,
    bytes: usize = 0,
};

pub const PinnedBuf = struct {
    host_ptr: ?*anyopaque = null,
    dev_ptr: ?*anyopaque = null,
    bytes: usize = 0,
};
