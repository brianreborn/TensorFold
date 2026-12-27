// A single failed projection invalidates the whole expert. The other workers
// have finished before this runs. Staging reads never publish a slot.
pub fn invalidate(cache: anytype, jobs: anytype) void {
    for (jobs) |job| {
        if (job.is_stage) continue;
        const slot = job.pslot;
        const key = cache.slot_key[slot];
        if (key < 0) continue;
        cache.key_to_slot[@intCast(key)] = -1;
        cache.slot_key[slot] = -1;
    }
}

test "partly read experts cannot hit, duplicate projections and staging are safe" {
    const t = @import("std").testing;
    const Job = struct { pslot: usize, is_stage: bool = false };
    var c = struct {
        slot_key: [2]i32 = .{ 1, 0 },
        key_to_slot: [2]i32 = .{ 1, 0 },
    }{};
    invalidate(&c, [_]Job{ .{ .pslot = 1 }, .{ .pslot = 1 }, .{ .pslot = 0, .is_stage = true } });
    try t.expectEqualSlices(i32, &.{ 1, -1 }, &c.slot_key);
    try t.expectEqualSlices(i32, &.{ -1, 0 }, &c.key_to_slot);
}
