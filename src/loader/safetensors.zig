const std = @import("std");

pub const DType = enum {
    f16,
    f32,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        return error.UnsupportedDType;
    }

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .f16 => 2,
            .f32 => 4,
        };
    }
};

pub const TensorView = struct {
    dtype: DType,
    shape: [4]usize,
    ndim: u8,
    bytes: []const u8,
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) u8,
    data_start: usize,
    tensors: std.StringHashMapUnmanaged(TensorView),

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(z);
        const fd = std.c.open(z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
        const file_len: usize = @intCast(st.size);
        if (file_len < 8) return error.InvalidSafetensors;

        const ptr = std.c.mmap(null, file_len, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return error.MmapFailed;
        const mapped: []align(std.heap.page_size_min) u8 = @as([*]align(std.heap.page_size_min) u8, @ptrCast(@alignCast(ptr)))[0..file_len];
        errdefer _ = std.c.munmap(mapped.ptr, mapped.len);

        const hdr_len: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
        if (8 + hdr_len > file_len) return error.InvalidSafetensors;
        const hdr_json = mapped[8 .. 8 + hdr_len];
        const data_start = 8 + hdr_len;

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_json, .{});
        defer parsed.deinit();

        var tensors: std.StringHashMapUnmanaged(TensorView) = .{};
        errdefer {
            var it = tensors.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            tensors.deinit(allocator);
        }

        var obj_it = parsed.value.object.iterator();
        while (obj_it.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
            const meta = entry.value_ptr.*.object;
            const dt = try DType.fromStr(meta.get("dtype").?.string);
            const shp_arr = meta.get("shape").?.array.items;
            const offs = meta.get("data_offsets").?.array.items;
            const a: usize = @intCast(offs[0].integer);
            const b: usize = @intCast(offs[1].integer);
            if (data_start + b > file_len or b < a) return error.InvalidSafetensors;

            var shape: [4]usize = @splat(0);
            var numel: usize = 1;
            for (shp_arr, 0..) |d_val, i| {
                const d: usize = @intCast(d_val.integer);
                if (i < 4) shape[i] = d;
                numel *= d;
            }
            if (numel * dt.elemBytes() != (b - a)) return error.InvalidSafetensors;

            const k_owned = try allocator.dupe(u8, entry.key_ptr.*);
            try tensors.put(allocator, k_owned, .{
                .dtype = dt,
                .shape = shape,
                .ndim = @intCast(shp_arr.len),
                .bytes = mapped[data_start + a .. data_start + b],
            });
        }

        return .{
            .allocator = allocator,
            .mapped = mapped,
            .data_start = data_start,
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *SafetensorsFile) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.tensors.deinit(self.allocator);
        _ = std.c.munmap(self.mapped.ptr, self.mapped.len);
    }

    pub fn get(self: *const SafetensorsFile, name: []const u8) !TensorView {
        return self.tensors.get(name) orelse error.MissingTensor;
    }
};
