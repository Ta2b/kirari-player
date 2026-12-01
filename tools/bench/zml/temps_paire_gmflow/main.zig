//! Rejoue sur le même client deux exécutables GMFlow ou RIFE de lecture.
//! L'entrée reste résidente et toutes les sorties restent sur le GPU.
const std = @import("std");
const pjrt = @import("pjrt");
const c = @import("c");

fn wait(api: *const pjrt.Api, io: std.Io, event: *pjrt.Event) !void {
    defer event.deinit(api);
    try event.await(api, io);
}

const Context = struct {
    io: std.Io,
    alloc: std.mem.Allocator,
    api: *const pjrt.Api,
    client: *pjrt.Client,
    shape: [4]i64,
    output_count: usize,

    fn load(self: Context, path: []const u8) !*pjrt.LoadedExecutable {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.alloc, .limited(256 << 20));
        defer self.alloc.free(bytes);
        const exe = try self.client.deserializeAndLoad(self.api, bytes);
        errdefer exe.deinit(self.api);
        const compiled = try exe.executable(self.api);
        defer compiled.deinit(self.api);
        // Le nombre de sorties détermine la capacité du tableau transmis à Execute.
        var query: c.PJRT_Executable_NumOutputs_Args = .{ .struct_size = c.PJRT_Executable_NumOutputs_Args_STRUCT_SIZE, .extension_start = null, .num_outputs = 0, .executable = @ptrCast(compiled) };
        if (self.api.inner.PJRT_Executable_NumOutputs.?(@ptrCast(&query))) |err| {
            var destroy: c.PJRT_Error_Destroy_Args = .{ .struct_size = c.PJRT_Error_Destroy_Args_STRUCT_SIZE, .extension_start = null, .@"error" = @ptrCast(err) };
            self.api.inner.PJRT_Error_Destroy.?(@ptrCast(&destroy));
            return error.CannotReadOutputArity;
        }
        if (query.num_outputs != self.output_count) return error.IncompatibleOutputCount;
        const stats = try compiled.getCompiledMemoryStats(self.api);
        std.debug.print("programme\t{s}\ttemp={d}\tout={d}\n", .{ path, stats.temp_size_in_bytes, stats.output_size_in_bytes });
        return exe;
    }

    fn upload(self: Context, path: []const u8) !*pjrt.Buffer {
        const size: usize = @intCast(self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3] * 2);
        const raw = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.alloc, .limited(size + 1));
        defer self.alloc.free(raw);
        if (raw.len != size) return error.InvalidCapture;
        const devices = self.client.addressableDevices(self.api);
        if (devices.len != 1 or devices[0].getDescription(self.api).id(self.api) != 0) return error.InvalidDevice;
        const input, const transfer = try self.client.bufferFromHostBuffer(self.api, .{
            .data = raw.ptr,
            .buffer_type = .f16,
            .dims = &self.shape,
            .byte_strides = null,
            .layout = .{ .tiled = .{ .minor_to_major = &.{ 3, 2, 1, 0 }, .tile_dims = &.{}, .tile_dims_sizes = &.{} } },
            .host_buffer_semantics = .ImmutableUntilTransferCompletes,
            .dst = .{ .device = devices[0] },
        });
        errdefer input.deinit(self.api);
        if (transfer) |ev| try wait(self.api, self.io, ev);
        try wait(self.api, self.io, input.readyEvent(self.api));
        return input;
    }

    fn run(self: Context, exe: *pjrt.LoadedExecutable, input: *pjrt.Buffer) !i128 {
        var storage: [14]*pjrt.Buffer = undefined;
        const outputs = storage[0..self.output_count];
        var events = [1]?*pjrt.Event{null};
        const inputs = [_]*const pjrt.Buffer{input};
        const start = std.Io.Timestamp.now(self.io, .awake);
        try exe.execute(self.api, .{
            .arguments = &.{&inputs},
            .num_args = 1,
            .results = &.{outputs.ptr},
            .events = &events,
            .non_donatable_input_indices = &.{0},
            .context = null,
        });
        defer for (outputs) |output| output.deinit(self.api);
        try wait(self.api, self.io, events[0] orelse return error.MissingCompletionEvent);
        return start.untilNow(self.io, .awake).toNanoseconds();
    }
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len != 7 and args.len != 8) return error.ExpectedPluginStockCandidateCaptureRunsWarmup;
    const rife = args.len == 8;
    if (rife and !std.mem.eql(u8, args[7], "rife425")) return error.UnknownModel;
    const runs = try std.fmt.parseInt(usize, args[5], 10);
    const warmup = try std.fmt.parseInt(usize, args[6], 10);
    if (runs < 2 or warmup < 1) return error.InvalidRuns;
    const api = try pjrt.Api.loadFrom(try alloc.dupeSentinel(u8, args[1], 0));
    const client = try pjrt.Client.init(api, &.{pjrt.NamedValue.init(.bool, "preallocate", false)});
    defer client.deinit(api);
    const ctx = Context{
        .io = init.io, .alloc = alloc, .api = api, .client = client,
        .shape = if (rife) .{ 1, 11, 768, 1280 } else .{ 1, 6, 1152, 1920 },
        .output_count = if (rife) 2 else 14,
    };
    const stock = try ctx.load(args[2]);
    defer stock.deinit(api);
    const candidate = try ctx.load(args[3]);
    defer candidate.deinit(api);
    const input = try ctx.upload(args[4]);
    defer input.deinit(api);
    const samples = try alloc.alloc(i128, runs);
    for ([_]*pjrt.LoadedExecutable{ stock, candidate, candidate, stock }, 0..) |exe, round| {
        const name = if (exe == stock) "stock" else "candidat";
        for (0..warmup) |i| {
            const ns = try ctx.run(exe, input);
            if (i == 0) std.debug.print("premier\t{s}\t{d}\t{d}\n", .{ name, round, ns });
        }
        for (samples) |*ns| ns.* = try ctx.run(exe, input);
        for (samples, 0..) |ns, k| std.debug.print("time\t{s}\t{d}\t{d}\t{d}\n", .{ name, round, k, ns });
    }
}
