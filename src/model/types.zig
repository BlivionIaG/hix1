const std = @import("std");
const sampling = @import("util").sampling;
const model_config = @import("../loader/model_config.zig");

pub const SamplingParams = sampling.SamplingParams;

pub const DecodedImage = struct {
    width: u32 = 0,
    height: u32 = 0,
};

pub const EngineMetricsSnapshot = struct {
    active_requests: usize = 0,
    waiting_requests: usize = 0,
    max_active_seqs: usize = 0,
    tp_world: u32 = 1,
    kv_blocks_free: usize = 0,
    kv_blocks_total: usize = 0,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
};

pub const ModelInfo = struct {
    arch: model_config.ModelArch = .qwen4_moe,
    quant_format: model_config.QuantFormat = .hi2_v5_0,
    chat_template: model_config.ChatTemplateKind = .chatml,
    vocab_size: u32 = 248_320,
    max_seq_len: usize = 1_048_576,
    is_real_weights: bool = false,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    image_token_id: u32 = 0,
};

pub const TokenDelta = struct {
    req_id: u64,
    token_id: u32,
    finished: bool,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
};

pub const EngineBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        enqueue: *const fn (
            ptr: *anyopaque,
            prompt_tokens: []const u32,
            images: []DecodedImage,
            sampling: SamplingParams,
            eos_token_id: ?u32,
        ) anyerror!u64,
        cancelRequest: *const fn (ptr: *anyopaque, req_id: u64) bool,
        step: *const fn (ptr: *anyopaque) anyerror!bool,
        takeDeltas: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta,
        hasActiveWork: *const fn (ptr: *const anyopaque) bool,
        snapshotMetrics: *const fn (ptr: *const anyopaque) EngineMetricsSnapshot,
        modelInfo: *const fn (ptr: *const anyopaque) ModelInfo,
        clearRadixCache: *const fn (ptr: *anyopaque) void,
    };

    pub fn enqueue(
        self: EngineBackend,
        prompt_tokens: []const u32,
        images: []DecodedImage,
        sp: SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        return self.vtable.enqueue(self.ptr, prompt_tokens, images, sp, eos_token_id);
    }

    pub fn cancelRequest(self: EngineBackend, req_id: u64) bool {
        return self.vtable.cancelRequest(self.ptr, req_id);
    }

    pub fn step(self: EngineBackend) !bool {
        return self.vtable.step(self.ptr);
    }

    pub fn takeDeltas(self: EngineBackend, allocator: std.mem.Allocator) ![]TokenDelta {
        return self.vtable.takeDeltas(self.ptr, allocator);
    }

    pub fn hasActiveWork(self: EngineBackend) bool {
        return self.vtable.hasActiveWork(self.ptr);
    }

    pub fn snapshotMetrics(self: EngineBackend) EngineMetricsSnapshot {
        return self.vtable.snapshotMetrics(self.ptr);
    }

    pub fn modelInfo(self: EngineBackend) ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    pub fn clearRadixCache(self: EngineBackend) void {
        self.vtable.clearRadixCache(self.ptr);
    }
};
