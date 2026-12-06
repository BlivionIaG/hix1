const std = @import("std");

const TokCtx = opaque {};

extern "c" fn tok_open(path: [*:0]const u8) ?*TokCtx;
extern "c" fn tok_close(ctx: *TokCtx) void;
extern "c" fn tok_encode_mem(
    ctx: *TokCtx,
    text: [*]const u8,
    text_len: usize,
    out_ids: *[*]u16,
    threads: c_int,
) usize;
extern "c" fn tok_decode_mem(
    ctx: *TokCtx,
    ids: [*]const u16,
    n_ids: usize,
    out_bytes: *[*]u8,
) usize;
extern "c" fn tok_decode_piece(ctx: *TokCtx, id: u32, ptr_out: *?[*]const u8) usize;
extern "c" fn tok_free_buf(p: ?*anyopaque) void;

pub const ControlTokens = struct {
    eot: u32 = 65280,
    system: u32 = 65281,
    user: u32 = 65282,
    assistant: u32 = 65283,
    end: u32 = 65284,
    tool_call: u32 = 65285,
    tool_result: u32 = 65286,
    pad: u32 = 65289,
};

pub const Tokenizer = struct {
    ctx: *TokCtx,
    ctrl: ControlTokens,

    pub fn open(allocator: std.mem.Allocator, blob_path: []const u8) !Tokenizer {
        const z = try allocator.dupeSentinel(u8, blob_path, 0);
        defer allocator.free(z);
        const ctx = tok_open(z.ptr) orelse return error.TokenizerOpenFailed;
        var t = Tokenizer{ .ctx = ctx, .ctrl = .{} };
        t.ctrl = .{
            .eot = t.findSpecialOr("<|endoftext|>", 65280),
            .system = t.findSpecialOr("<|system|>", 65281),
            .user = t.findSpecialOr("<|user|>", 65282),
            .assistant = t.findSpecialOr("<|assistant|>", 65283),
            .end = t.findSpecialOr("<|end|>", 65284),
            .tool_call = t.findSpecialOr("<|tool_call|>", 65285),
            .tool_result = t.findSpecialOr("<|tool_result|>", 65286),
            .pad = t.findSpecialOr("<|pad|>", 65289),
        };
        return t;
    }

    pub fn deinit(self: *Tokenizer) void {
        tok_close(self.ctx);
    }

    fn findSpecialOr(self: *Tokenizer, tag: []const u8, fallback: u32) u32 {
        var ptr: [*]u16 = undefined;
        const n = tok_encode_mem(self.ctx, tag.ptr, tag.len, &ptr, 1);
        if (n == 0) return fallback;
        defer tok_free_buf(ptr);
        if (n == 1) return @as(u32, ptr[0]);
        return fallback;
    }

    pub fn encode(self: *Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        if (text.len == 0) return allocator.alloc(u32, 0);
        var ptr: [*]u16 = undefined;
        // threads=0 enables auto multi-threaded chunking for large inputs (>=64 KiB)
        const n = tok_encode_mem(self.ctx, text.ptr, text.len, &ptr, 0);
        if (n == 0) return error.TokenizerEncodeFailed;
        defer tok_free_buf(ptr);
        const out = try allocator.alloc(u32, n);
        for (0..n) |i| out[i] = @as(u32, ptr[i]);
        return out;
    }

    pub fn decodePiece(self: *const Tokenizer, id: u32) []const u8 {
        var ptr: ?[*]const u8 = null;
        const n = tok_decode_piece(self.ctx, id, &ptr);
        const p = ptr orelse return &.{};
        return p[0..n];
    }

    pub fn decode(self: *Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        if (ids.len == 0) return allocator.alloc(u8, 0);
        const u16_ids = try allocator.alloc(u16, ids.len);
        defer allocator.free(u16_ids);
        for (ids, 0..) |id, i| u16_ids[i] = @intCast(id);
        var ptr: [*]u8 = undefined;
        const n = tok_decode_mem(self.ctx, u16_ids.ptr, u16_ids.len, &ptr);
        if (n == 0 and ids.len > 0) return error.TokenizerDecodeFailed;
        defer tok_free_buf(ptr);
        return allocator.dupe(u8, ptr[0..n]);
    }
};
