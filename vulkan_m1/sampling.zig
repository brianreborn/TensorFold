//! Request-local sampling after the Vulkan top-k reduction.
const std = @import("std");
pub const max_k = 20;
pub const Candidate = extern struct { score: f32, id: u32 };
pub const Params = extern struct {
    vocab: u32,
    penalty: f32,
    row: u32,
    tentative: [3]u32 = @splat(0),
    k: u32,
    merge: u32 = 0,
};

fn number(v: ?std.json.Value, fallback: f64) !f64 {
    const item = v orelse return fallback;
    return switch (item) {
        .float => item.float,
        .integer => @floatFromInt(item.integer),
        else => error.InvalidChatMessages,
    };
}

pub const Config = struct {
    temperature: f64 = 0,
    top_p: f64 = 1,
    k: u32 = max_k,
    seed: ?u64 = null,
    speculative: bool = true,

    pub fn parse(input: ?std.json.Value, thinking: bool) !Config {
        const v = input orelse return .{};
        if (v != .object) return error.InvalidChatMessages;
        const obj = v.object;
        const t = try number(obj.get("temperature"), if (thinking) 1 else 0.7);
        const p = try number(obj.get("top_p"), if (thinking) 0.95 else 0.8);
        const k = try number(obj.get("top_k"), max_k);
        if (!(t >= 0 and t <= 2 and p > 0 and p <= 1 and k >= 1 and k <= max_k and @floor(k) == k))
            return error.InvalidChatMessages;
        var config = Config{ .temperature = t, .top_p = p, .k = @intFromFloat(k) };
        if (obj.get("seed")) |val| {
            if (val != .integer) return error.InvalidChatMessages;
            config.seed = @bitCast(val.integer);
        }
        if (obj.get("speculative")) |val| {
            if (val != .bool) return error.InvalidChatMessages;
            config.speculative = val.bool;
        }
        return config;
    }
};

pub const Sampler = struct {
    config: Config = .{},
    state: u64 = 0,

    pub fn active(self: Sampler) bool {
        return self.config.temperature > 0;
    }

    // SplitMix64. Advance exactly once for each target distribution visited.
    fn uniform(self: *Sampler) f64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return @as(f64, @floatFromInt((z ^ (z >> 31)) >> 11)) * 0x1.0p-53;
    }

    pub fn draw(self: *Sampler, sorted: []const Candidate) !u32 {
        const cfg = self.config;
        var weights: [max_k]f64 = undefined;
        var total: f64 = 0;
        for (sorted[0..cfg.k], 0..) |c, i| {
            if (!std.math.isFinite(c.score)) return error.NonfiniteLogit;
            const delta = @as(f64, c.score) - sorted[0].score;
            weights[i] = if (delta == 0) 1 else @exp(delta / cfg.temperature);
            total += weights[i];
        }
        var mass: f64 = 0;
        var n: usize = 0;
        while (n < cfg.k and (n == 0 or mass < total * cfg.top_p)) {
            mass += weights[n];
            n += 1;
        }
        var target = self.uniform() * mass;
        for (weights[0..n], 0..) |weight, i| {
            if (target < weight) return sorted[i].id;
            target -= weight;
        }
        return sorted[n - 1].id;
    }
};

test "temperature, nucleus boundary, stable seed and invalid logits" {
    var a = Sampler{ .config = .{ .temperature = 1, .k = 3, .top_p = 0.6 } };
    var candidates = [_]Candidate{ .{ .id = 0, .score = 10 }, .{ .id = 1, .score = 10 }, .{ .id = 2, .score = 10 } };
    var b = a;
    var ones: usize = 0;
    for (0..10000) |_| {
        const id = try a.draw(&candidates);
        try std.testing.expectEqual(id, try b.draw(&candidates));
        try std.testing.expect(id < 2);
        ones += id;
    }
    try std.testing.expect(ones > 4800 and ones < 5200);
    a.config.top_p = 1;
    a.config.temperature = 0.5;
    candidates[0].score = 11;
    var zeros: usize = 0;
    for (0..10000) |_| zeros += @intFromBool(try a.draw(&candidates) == 0);
    try std.testing.expect(zeros > 7700 and zeros < 8100);
    candidates[2].score = std.math.inf(f32);
    try std.testing.expectError(error.NonfiniteLogit, a.draw(&candidates));
}

test "request defaults, boundary values and validation" {
    const alloc = std.testing.allocator;
    const empty = try std.json.parseFromSlice(std.json.Value, alloc, "{}", .{});
    defer empty.deinit();
    try std.testing.expectEqual(@as(f64, 0), (try Config.parse(null, true)).temperature);
    try std.testing.expectEqual(@as(f64, 0.95), (try Config.parse(empty.value, true)).top_p);
    try std.testing.expectEqual(@as(f64, 0.7), (try Config.parse(empty.value, false)).temperature);
    const explicit = try std.json.parseFromSlice(std.json.Value, alloc,
        \\{"seed":-1,"top_k":1,"temperature":0,"top_p":1,"speculative":false}
    , .{});
    defer explicit.deinit();
    const cfg = try Config.parse(explicit.value, true);
    try std.testing.expect(!cfg.speculative and cfg.temperature == 0 and cfg.k == 1);
    try std.testing.expectEqual(@as(u64, 0xffffffffffffffff), cfg.seed.?);
    for ([_][]const u8{
        \\{"top_p":0}
        ,
        \\{"temperature":-1}
        ,
        \\{"top_k":1.5}
        ,
        \\{"top_k":21}
        ,
        \\{"seed":0.25}
        ,
        \\{"speculative":"true"}
        ,
    }) |raw| {
        const invalid = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
        defer invalid.deinit();
        try std.testing.expectError(error.InvalidChatMessages, Config.parse(invalid.value, true));
    }
}
