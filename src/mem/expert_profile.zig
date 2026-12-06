const std = @import("std");
const util = @import("util");

pub const MAGIC: [8]u8 = "HIX1MOE1".*;
pub const FORMAT_VERSION: u32 = 1;
pub const DECAY_INTERVAL_TOKENS: u64 = 1024;
pub const DECAY_FACTOR: f32 = 0.95;

pub const Header = extern struct {
    magic: [8]u8,
    version: u32,
    num_layers: u32,
    num_experts: u32,
    total_tokens: u64,
    checksum_fnv64: u64,
};

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

/// Persistent EWMA MoE expert routing frequency profile (`HIX1MOE1`).
/// Supports offline calibration (`--profile-moe`), non-uniform per-layer VRAM slot
/// sizing, load-time hot-expert pre-warming, and live online auto-tuning.
pub const ExpertProfile = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    num_experts: usize,
    total_tokens: u64 = 0,
    tokens_since_decay: u64 = 0,
    scores: []f32,
    dirty: bool = false,

    pub fn init(allocator: std.mem.Allocator, num_layers: usize, num_experts: usize) !ExpertProfile {
        if (num_layers == 0 or num_experts == 0) return error.InvalidDims;
        const scores = try allocator.alloc(f32, num_layers * num_experts);
        @memset(scores, 0.0);
        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .num_experts = num_experts,
            .scores = scores,
        };
    }

    pub fn deinit(self: *ExpertProfile) void {
        self.allocator.free(self.scores);
    }

    pub fn loadFromFile(
        allocator: std.mem.Allocator,
        path: []const u8,
        expected_layers: usize,
        expected_experts: usize,
    ) !?ExpertProfile {
        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);

        const fd = util.os.openReadOnly(path_z) catch return null;
        defer util.os.close(fd);

        var hdr: Header = undefined;
        util.os.readExactFd(fd, std.mem.asBytes(&hdr)) catch return null;

        const magic_ok = std.mem.eql(u8, &hdr.magic, &MAGIC);
        const ver = std.mem.littleToNative(u32, hdr.version);
        const nl: usize = @intCast(std.mem.littleToNative(u32, hdr.num_layers));
        const ne: usize = @intCast(std.mem.littleToNative(u32, hdr.num_experts));
        const tot = std.mem.littleToNative(u64, hdr.total_tokens);
        const want_hash = std.mem.littleToNative(u64, hdr.checksum_fnv64);
        if (!magic_ok or ver != FORMAT_VERSION or nl != expected_layers or ne != expected_experts) {
            return null;
        }

        const n_elem = nl * ne;
        const raw = try allocator.alloc(u8, n_elem * @sizeOf(u32));
        defer allocator.free(raw);
        util.os.readExactFd(fd, raw) catch return null;

        if (fnv1a64(raw) != want_hash) return null;

        const scores = try allocator.alloc(f32, n_elem);
        errdefer allocator.free(scores);
        for (0..n_elem) |i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            const val: f32 = @bitCast(bits);
            scores[i] = if (std.math.isFinite(val) and val >= 0.0) val else 0.0;
        }

        return .{
            .allocator = allocator,
            .num_layers = nl,
            .num_experts = ne,
            .total_tokens = tot,
            .tokens_since_decay = 0,
            .scores = scores,
            .dirty = false,
        };
    }

    pub fn saveToFileAtomic(self: *ExpertProfile, path: []const u8) !void {
        const tmp_path = try std.fmt.allocPrint(self.allocator, "{s}.tmp.{d}", .{ path, util.os.getpid() });
        defer self.allocator.free(tmp_path);
        const tmp_z = try self.allocator.dupeSentinel(u8, tmp_path, 0);
        defer self.allocator.free(tmp_z);
        const dst_z = try self.allocator.dupeSentinel(u8, path, 0);
        defer self.allocator.free(dst_z);

        const n_elem = self.scores.len;
        const raw = try self.allocator.alloc(u8, n_elem * @sizeOf(u32));
        defer self.allocator.free(raw);
        for (self.scores, 0..) |v, i| {
            const clean: f32 = if (std.math.isFinite(v) and v >= 0.0) v else 0.0;
            std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(clean), .little);
        }

        var hdr = Header{
            .magic = MAGIC,
            .version = std.mem.nativeToLittle(u32, FORMAT_VERSION),
            .num_layers = std.mem.nativeToLittle(u32, @intCast(self.num_layers)),
            .num_experts = std.mem.nativeToLittle(u32, @intCast(self.num_experts)),
            .total_tokens = std.mem.nativeToLittle(u64, self.total_tokens),
            .checksum_fnv64 = std.mem.nativeToLittle(u64, fnv1a64(raw)),
        };

        const fd = try util.os.openWriteCreateTrunc(tmp_z, 0o644);
        var fd_open = true;
        errdefer {
            if (fd_open) util.os.close(fd);
            util.os.unlink(tmp_z);
        }

        try util.os.writeAllFd(fd, std.mem.asBytes(&hdr));
        try util.os.writeAllFd(fd, raw);
        util.os.close(fd);
        fd_open = false;

        try util.os.rename(tmp_z, dst_z);
        self.dirty = false;
    }

    pub fn layerScores(self: *const ExpertProfile, layer_idx: usize) []const f32 {
        std.debug.assert(layer_idx < self.num_layers);
        return self.scores[layer_idx * self.num_experts ..][0..self.num_experts];
    }

    pub fn recordLayerHits(self: *ExpertProfile, layer_idx: usize, expert_ids: []const u32, weight: f32) void {
        if (layer_idx >= self.num_layers or weight <= 0.0) return;
        const base = layer_idx * self.num_experts;
        for (expert_ids) |eid| {
            if (eid < self.num_experts) {
                self.scores[base + eid] += weight;
                self.dirty = true;
            }
        }
    }

    /// Advances the global token counter and applies periodic EWMA decay every 1024 tokens
    /// so live placement stays adaptive without old counts saturating. Returns true if decayed.
    pub fn onTokenStep(self: *ExpertProfile, n_tokens: u64) bool {
        if (n_tokens == 0) return false;
        self.total_tokens += n_tokens;
        self.tokens_since_decay += n_tokens;
        self.dirty = true;
        if (self.tokens_since_decay < DECAY_INTERVAL_TOKENS) return false;

        var scale: f32 = 1.0;
        while (self.tokens_since_decay >= DECAY_INTERVAL_TOKENS) {
            self.tokens_since_decay -= DECAY_INTERVAL_TOKENS;
            scale *= DECAY_FACTOR;
        }
        for (self.scores) |*s| {
            s.* *= scale;
        }
        return true;
    }

    /// Computes normalized entropy weights in [0.65, 1.50] for `vpage.allocateLayerSlots`.
    /// Layers with flatter / higher-entropy routing receive more VRAM slots than skewed layers.
    pub fn computeLayerWeights(self: *const ExpertProfile, out_weights: []f32) void {
        std.debug.assert(out_weights.len == self.num_layers);
        if (self.total_tokens == 0) {
            @memset(out_weights, 1.0);
            return;
        }

        var sum_neff: f64 = 0.0;
        var active_layers: usize = 0;
        for (0..self.num_layers) |l| {
            const row = self.layerScores(l);
            var tot: f64 = 0.0;
            for (row) |v| {
                if (v > 0.0) tot += @as(f64, v);
            }
            if (tot <= 0.0) {
                out_weights[l] = 0.0;
                continue;
            }
            var h: f64 = 0.0;
            for (row) |v| {
                if (v > 0.0) {
                    const p = @as(f64, v) / tot;
                    h -= p * @log(p);
                }
            }
            const neff = @exp(h);
            out_weights[l] = @floatCast(neff);
            sum_neff += neff;
            active_layers += 1;
        }

        if (active_layers == 0 or sum_neff <= 0.0) {
            @memset(out_weights, 1.0);
            return;
        }
        const mean_neff = sum_neff / @as(f64, @floatFromInt(active_layers));
        for (out_weights) |*w| {
            const rel: f32 = if (w.* <= 0.0) 1.0 else @floatCast(@as(f64, w.*) / mean_neff);
            w.* = std.math.clamp(rel, @as(f32, 0.65), @as(f32, 1.50));
        }
    }

    /// Writes up to `out_eids.len` active experts (`score > 0`) for `layer_idx` in descending order.
    pub fn topExpertsForLayer(self: *const ExpertProfile, layer_idx: usize, out_eids: []u32) usize {
        if (layer_idx >= self.num_layers or out_eids.len == 0) return 0;
        const row = self.layerScores(layer_idx);
        const Item = struct {
            eid: u32,
            score: f32,
        };
        const items = self.allocator.alloc(Item, self.num_experts) catch return 0;
        defer self.allocator.free(items);

        var count: usize = 0;
        for (row, 0..) |s, e| {
            if (s > 0.0) {
                items[count] = .{ .eid = @intCast(e), .score = s };
                count += 1;
            }
        }
        if (count == 0) return 0;

        std.sort.pdq(Item, items[0..count], {}, struct {
            fn lessThan(_: void, a: Item, b: Item) bool {
                if (a.score != b.score) return a.score > b.score;
                return a.eid < b.eid;
            }
        }.lessThan);

        const n_copy = @min(out_eids.len, count);
        for (0..n_copy) |i| out_eids[i] = items[i].eid;
        return n_copy;
    }

    /// Fraction of total routing mass in `layer_idx` captured by the top `k` experts.
    pub fn coverageTopK(self: *const ExpertProfile, layer_idx: usize, k: usize) f64 {
        if (layer_idx >= self.num_layers or k == 0) return 0.0;
        const row = self.layerScores(layer_idx);
        var total: f64 = 0.0;
        for (row) |s| {
            if (s > 0.0) total += @as(f64, s);
        }
        if (total <= 0.0) return 0.0;

        const top_n = @min(k, self.num_experts);
        const top_ids = self.allocator.alloc(u32, top_n) catch return 0.0;
        defer self.allocator.free(top_ids);
        const got = self.topExpertsForLayer(layer_idx, top_ids);

        var covered: f64 = 0.0;
        for (top_ids[0..got]) |eid| {
            covered += @as(f64, row[eid]);
        }
        return covered / total;
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "ExpertProfile atomic save/load round-trip and validation" {
    const allocator = std.testing.allocator;
    var prof = try ExpertProfile.init(allocator, 4, 8);
    defer prof.deinit();

    prof.recordLayerHits(0, &.{ 3, 1, 3 }, 1.0);
    prof.recordLayerHits(2, &.{7}, 2.5);
    _ = prof.onTokenStep(12);

    const path = "/tmp/hix1_expert_profile_test.bin";
    const path_z = "/tmp/hix1_expert_profile_test.bin";
    defer util.os.unlink(path_z);

    try prof.saveToFileAtomic(path);
    try std.testing.expect(!prof.dirty);

    const loaded_opt = try ExpertProfile.loadFromFile(allocator, path, 4, 8);
    try std.testing.expect(loaded_opt != null);
    var loaded = loaded_opt.?;
    defer loaded.deinit();

    try std.testing.expectEqual(@as(u64, 12), loaded.total_tokens);
    try std.testing.expectEqualSlices(f32, prof.scores, loaded.scores);

    // Mismatched dimensions must safely return null instead of failing.
    try std.testing.expect((try ExpertProfile.loadFromFile(allocator, path, 5, 8)) == null);
    try std.testing.expect((try ExpertProfile.loadFromFile(allocator, path, 4, 16)) == null);

    // Corrupt checksum rejection.
    const fd = try util.os.openReadOnly(path_z);
    var bytes: [256]u8 = undefined;
    const total_len = try util.os.fileSize(fd);
    try util.os.lseekSet(fd, 0);
    try util.os.readExactFd(fd, bytes[0..total_len]);
    util.os.close(fd);
    bytes[total_len - 1] ^= 0xff;
    const fd_w = try util.os.openWriteCreateTrunc(path_z, 0o644);
    try util.os.writeAllFd(fd_w, bytes[0..total_len]);
    util.os.close(fd_w);
    try std.testing.expect((try ExpertProfile.loadFromFile(allocator, path, 4, 8)) == null);
}

test "ExpertProfile EWMA decay, non-uniform entropy weights, and top-K ranking" {
    const allocator = std.testing.allocator;
    var prof = try ExpertProfile.init(allocator, 2, 8);
    defer prof.deinit();

    // Layer 0: heavily skewed toward expert 5 & 2.
    prof.recordLayerHits(0, &.{5}, 100.0);
    prof.recordLayerHits(0, &.{2}, 20.0);
    // Layer 1: flat uniform across all 8 experts.
    for (0..8) |e| {
        prof.recordLayerHits(1, &.{@intCast(e)}, 15.0);
    }

    try std.testing.expect(!prof.onTokenStep(512));
    try std.testing.expectApproxEqAbs(@as(f32, 100.0), prof.layerScores(0)[5], 1e-4);

    // Trigger EWMA decay at 1024 tokens.
    try std.testing.expect(prof.onTokenStep(512));
    try std.testing.expectApproxEqAbs(@as(f32, 95.0), prof.layerScores(0)[5], 1e-4);

    var weights: [2]f32 = undefined;
    prof.computeLayerWeights(&weights);
    try std.testing.expect(weights[1] > weights[0]);
    try std.testing.expect(weights[0] >= 0.65 and weights[1] <= 1.50);

    var top_ids: [4]u32 = undefined;
    const n_top = prof.topExpertsForLayer(0, &top_ids);
    try std.testing.expectEqual(@as(usize, 2), n_top);
    try std.testing.expectEqual(@as(u32, 5), top_ids[0]);
    try std.testing.expectEqual(@as(u32, 2), top_ids[1]);

    const cov1 = prof.coverageTopK(0, 1);
    try std.testing.expect(cov1 > 0.80 and cov1 < 0.85);
}
