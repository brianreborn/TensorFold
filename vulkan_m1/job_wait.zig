const builtin = @import("builtin");
const std = @import("std");

const Counter = std.atomic.Value(u32);

pub fn waitWord(counter: *const Counter, expected: u32) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wait(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &counter.raw, expected, 0);
    } else if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.syscall4(.futex, @intFromPtr(&counter.raw), 128, expected, 0);
    } else if (comptime builtin.os.tag == .freebsd and builtin.link_libc) {
        _ = std.c._umtx_op(@intFromPtr(counter), @backingInt(std.c.UMTX_OP.WAIT_UINT_PRIVATE), expected, 0, 0);
    } else {
        std.Thread.yield() catch {};
    }
}

pub fn wakeAll(counter: *Counter) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .WAKE_ALL = true, .NO_ERRNO = true }, &counter.raw, 0);
    } else if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.syscall3(.futex, @intFromPtr(&counter.raw), 129, 0x7fffffff);
    } else if (comptime builtin.os.tag == .freebsd and builtin.link_libc) {
        _ = std.c._umtx_op(@intFromPtr(counter), @backingInt(std.c.UMTX_OP.WAKE_PRIVATE), 0x7fffffff, 0, 0);
    }
}

fn parkSystem(_: void, counter: *Counter, expected: u32) void {
    waitWord(counter, expected);
}

pub fn complete(counter: *Counter, target: u32) void {
    const done = counter.fetchAdd(1, .release) + 1;
    if (done == target) wakeAll(counter);
}

pub fn wait(counter: *Counter, target: u32) void {
    waitWith(counter, target, {}, parkSystem);
}

fn waitWith(counter: *Counter, target: u32, context: anytype, comptime park: anytype) void {
    var spins: u8 = 0;
    while (counter.load(.acquire) < target) {
        if (spins < 64) {
            spins += 1;
            std.atomic.spinLoopHint();
            continue;
        }
        const observed = counter.load(.acquire);
        if (observed >= target) return;
        park(context, counter, observed);
    }
}

test "wait returns when completion preceded the wait" {
    var counter = Counter.init(0);
    complete(&counter, 1);
    wait(&counter, 1);
    try std.testing.expectEqual(@as(u32, 1), counter.load(.acquire));
}

test "wait rechecks after a spurious park return" {
    const Spurious = struct {
        calls: usize = 0,

        fn park(self: *@This(), counter: *Counter, _: u32) void {
            self.calls += 1;
            if (self.calls == 2) complete(counter, 1);
        }
    };

    var counter = Counter.init(0);
    var spurious = Spurious{};
    waitWith(&counter, 1, &spurious, Spurious.park);
    try std.testing.expectEqual(@as(usize, 2), spurious.calls);
    try std.testing.expectEqual(@as(u32, 1), counter.load(.acquire));
}

test "last worker completion releases a parked waiter" {
    const Release = struct {
        ready: std.atomic.Value(bool) = .init(false),
        counter: *Counter,

        fn run(self: *@This()) void {
            while (!self.ready.load(.acquire)) std.atomic.spinLoopHint();
            complete(self.counter, 2);
        }

        fn park(self: *@This(), counter: *Counter, expected: u32) void {
            self.ready.store(true, .release);
            parkSystem({}, counter, expected);
        }
    };

    var counter = Counter.init(1);
    var release = Release{ .counter = &counter };
    const thread = try std.Thread.spawn(.{}, Release.run, .{&release});
    waitWith(&counter, 2, &release, Release.park);
    thread.join();
    try std.testing.expectEqual(@as(u32, 2), counter.load(.acquire));
}

// One producer and one designated reader. Only the producer recycles terminal states.
pub const Prediction = struct {
    const idle = 0;
    const queued = 1;
    const reading = 2;
    const ready = 3;
    const failed = 4;
    state: Counter = .init(idle),
    key: usize = 0,
    pending: bool = false, // Producer only.
    bytes: []align(4096) u8 = &.{},

    pub fn offer(self: *Prediction, key: usize) bool {
        if (self.state.load(.acquire) == reading) return false;
        std.debug.assert(self.state.load(.acquire) != queued);
        self.pending = true;
        self.key = key;
        self.state.store(queued, .release);
        return true;
    }

    pub fn claim(self: *Prediction) bool {
        return self.state.cmpxchgStrong(queued, reading, .acquire, .monotonic) == null;
    }

    pub fn finish(self: *Prediction, ok: bool) void {
        self.state.store(if (ok) ready else failed, .release);
        wakeAll(&self.state);
    }

    // A queued read loses to demand. An active read owns only its private buffer.
    pub fn cancelQueued(self: *Prediction) void {
        _ = self.state.cmpxchgStrong(queued, idle, .acq_rel, .acquire);
    }

    pub fn matches(self: *Prediction, key: usize) bool {
        return self.state.load(.acquire) >= reading and self.key == key;
    }

    pub fn take(self: *Prediction) bool {
        wait(&self.state, ready);
        return self.state.swap(idle, .acq_rel) == ready;
    }

    pub fn drain(self: *Prediction) void {
        self.pending = false;
        self.cancelQueued();
        if (self.state.load(.acquire) >= reading) _ = self.take();
    }
};

// Partition only the live demand prefix. The tail remains available for rollback.
pub fn promote(pred: *Prediction, jobs: anytype, remaining: *usize) ?@TypeOf(jobs[0]) {
    if (!pred.pending) return null;
    pred.pending = false;
    pred.cancelQueued();
    for (jobs[0..remaining.*], 0..) |job, j| {
        if (job.chunk_idx != 254 or !pred.matches(job.layer * 256 + job.eid)) continue;
        remaining.* -= 1;
        if (j != remaining.*) std.mem.swap(@TypeOf(job), &jobs[j], &jobs[remaining.*]);
        return job;
    }
    return null;
}

const TestJob = struct { layer: usize = 1, eid: u32, chunk_idx: u8 = 254 };

test "unrelated prediction cannot block demand or reuse a busy buffer" {
    var pred = Prediction{};
    try std.testing.expect(pred.offer(257));
    try std.testing.expect(pred.claim());
    var jobs = [_]TestJob{.{ .eid = 2 }};
    var remaining: usize = jobs.len;
    try std.testing.expect(promote(&pred, &jobs, &remaining) == null);
    try std.testing.expectEqual(1, remaining);
    try std.testing.expect(!pred.offer(259));
    pred.finish(true);
    try std.testing.expect(pred.offer(259));
    pred.cancelQueued();
    try std.testing.expect(!pred.claim());
    pred.drain();
}

test "only a matching packed expert waits and failed predictions require retry" {
    var pred = Prediction{};
    for (0..256) |i| {
        try std.testing.expect(pred.offer(257));
        try std.testing.expect(pred.claim());
        var jobs = [_]TestJob{ .{ .eid = 1 }, .{ .eid = 2 } };
        var remaining: usize = jobs.len;
        const hit = promote(&pred, &jobs, &remaining).?;
        try std.testing.expectEqual(1, hit.eid);
        try std.testing.expectEqual(1, remaining);
        try std.testing.expectEqual(2, jobs[0].eid);
        try std.testing.expect(promote(&pred, &jobs, &remaining) == null);
        const ok = i % 2 == 0;
        const th = try std.Thread.spawn(.{}, Prediction.finish, .{ &pred, ok });
        const result = pred.take();
        th.join();
        try std.testing.expectEqual(ok, result);
    }
}

test "drain before reuse waits for the active writer" {
    var pred = Prediction{};
    try std.testing.expect(pred.offer(257));
    try std.testing.expect(pred.claim());
    const th = try std.Thread.spawn(.{}, Prediction.finish, .{ &pred, true });
    pred.drain();
    th.join();
    try std.testing.expect(!pred.matches(257));
    try std.testing.expect(pred.offer(258));
    pred.drain();
    try std.testing.expect(!pred.claim());
}
