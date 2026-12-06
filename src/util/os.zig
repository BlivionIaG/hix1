const std = @import("std");
const builtin = @import("builtin");

pub const fd_t = std.posix.fd_t;
pub const page_size_min = std.heap.page_size_min;

pub const SEEK_SET: std.c.whence_t = 0;
pub const SEEK_CUR: std.c.whence_t = 1;
pub const SEEK_END: std.c.whence_t = 2;

pub fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

pub fn getpid() u32 {
    return @intCast(std.c.getpid());
}

pub fn openReadOnly(path_z: [*:0]const u8) !fd_t {
    const flags: std.c.O = .{ .ACCMODE = .RDONLY, .CLOEXEC = true };
    const rc = std.c.open(path_z, flags, @as(std.c.mode_t, 0));
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.OpenFailed;
    return @intCast(rc);
}

pub fn openWriteCreateTrunc(path_z: [*:0]const u8, mode: std.c.mode_t) !fd_t {
    const flags: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
    const rc = std.c.open(path_z, flags, mode);
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.OpenFailed;
    return @intCast(rc);
}

pub fn openWriteCreateExcl(path_z: [*:0]const u8, mode: std.c.mode_t) !fd_t {
    const flags: std.c.O = .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true };
    const rc = std.c.open(path_z, flags, mode);
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.OpenFailed;
    return @intCast(rc);
}

pub fn openReadWriteCreateTrunc(path_z: [*:0]const u8, mode: std.c.mode_t) !fd_t {
    const flags: std.c.O = .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
    const rc = std.c.open(path_z, flags, mode);
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.OpenFailed;
    return @intCast(rc);
}

pub fn close(fd: fd_t) void {
    _ = std.c.close(fd);
}

pub fn unlink(path_z: [*:0]const u8) void {
    _ = std.c.unlink(path_z);
}

pub fn rmdir(path_z: [*:0]const u8) void {
    _ = std.c.rmdir(path_z);
}

pub fn rename(old_z: [*:0]const u8, new_z: [*:0]const u8) !void {
    const rc = std.c.rename(old_z, new_z);
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.RenameFailed;
}

pub fn mkdirPrivate(path_z: [*:0]const u8) !void {
    const rc = std.c.mkdir(path_z, 0o700);
    const err = std.c.errno(rc);
    if (err == .SUCCESS) return;
    if (err == .EXIST) return error.PathAlreadyExists;
    return error.MkdirFailed;
}

pub const FileStat = struct {
    size: u64,
    mtime_sec: i64,
};

pub fn fstat(fd: fd_t) !FileStat {
    if (comptime builtin.os.tag == .linux) {
        var stx: std.os.linux.Statx = undefined;
        const rc = std.os.linux.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .MTIME = true, .SIZE = true }, &stx);
        if (std.os.linux.errno(rc) != .SUCCESS) return error.FileStatFailed;
        return .{
            .size = stx.size,
            .mtime_sec = stx.mtime.sec,
        };
    } else {
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size < 0) return error.FileStatFailed;
        return .{
            .size = @intCast(st.size),
            .mtime_sec = @intCast(st.mtime().sec),
        };
    }
}

pub fn fileSize(fd: fd_t) !usize {
    const end_rc = std.c.lseek(fd, 0, SEEK_END);
    if (std.c.errno(end_rc) != .SUCCESS or end_rc < 0) return error.SeekFailed;
    return @intCast(end_rc);
}

pub fn lseekSet(fd: fd_t, offset: u64) !void {
    const rc = std.c.lseek(fd, @intCast(offset), SEEK_SET);
    if (std.c.errno(rc) != .SUCCESS or rc < 0) return error.SeekFailed;
}

pub fn readUpTo(fd: fd_t, dst: []u8) !usize {
    while (true) {
        const rc = std.c.read(fd, dst.ptr, dst.len);
        const err = std.c.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc < 0) return error.ReadFailed;
        return @intCast(rc);
    }
}

pub fn readExactFd(fd: fd_t, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        const rc = std.c.read(fd, dst[got..].ptr, dst.len - got);
        const err = std.c.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc < 0) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        got += @intCast(rc);
    }
}

pub fn writeAllFd(fd: fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.write(fd, data[off..].ptr, data.len - off);
        const err = std.c.errno(rc);
        if (err != .SUCCESS or rc < 0) {
            if (err == .INTR or err == .AGAIN) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        off += @intCast(rc);
    }
}

pub fn preadExactFd(fd: fd_t, dst: []u8, offset: u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const rc = std.c.pread(fd, dst[off..].ptr, dst.len - off, @intCast(offset + off));
        const err = std.c.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc < 0) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        off += @intCast(rc);
    }
}

pub fn pwriteExactFd(fd: fd_t, src: []const u8, offset: u64) !void {
    var off: usize = 0;
    while (off < src.len) {
        const rc = std.c.pwrite(fd, src[off..].ptr, src.len - off, @intCast(offset + off));
        const err = std.c.errno(rc);
        if (err == .INTR or err == .AGAIN) continue;
        if (err != .SUCCESS or rc < 0) return error.WriteFailed;
        if (rc == 0) return error.WriteFailed;
        off += @intCast(rc);
    }
}

pub fn mmapReadOnly(fd: fd_t, size: usize) ![]align(page_size_min) const u8 {
    return std.posix.mmap(
        null,
        size,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        fd,
        0,
    ) catch return error.MmapFailed;
}

pub fn munmap(slice: []align(page_size_min) const u8) void {
    std.posix.munmap(slice);
}

pub fn availableRamBytes() ?u64 {
    if (builtin.os.tag == .macos) {
        var memsize: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &memsize, &len, null, 0) == 0 and memsize > 0) {
            return (memsize * 3) / 4;
        }
        return null;
    } else if (builtin.os.tag == .linux) {
        const fd = openReadOnly("/proc/meminfo") catch return null;
        defer close(fd);
        var buf: [4096]u8 = undefined;
        var used: usize = 0;
        while (used < buf.len) {
            const n = readUpTo(fd, buf[used..]) catch return null;
            if (n == 0) break;
            used += n;
        }
        var lines = std.mem.splitScalar(u8, buf[0..used], '\n');
        var avail_kb: ?u64 = null;
        var total_kb: ?u64 = null;
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "MemAvailable:")) {
                const rest = std.mem.trim(u8, line["MemAvailable:".len..], " \t\rkB");
                avail_kb = std.fmt.parseInt(u64, rest, 10) catch null;
            } else if (std.mem.startsWith(u8, line, "MemTotal:")) {
                const rest = std.mem.trim(u8, line["MemTotal:".len..], " \t\rkB");
                total_kb = std.fmt.parseInt(u64, rest, 10) catch null;
            }
        }
        if (avail_kb) |kb| return kb * 1024;
        if (total_kb) |kb| return kb * 1024;
        return null;
    }
    return null;
}
