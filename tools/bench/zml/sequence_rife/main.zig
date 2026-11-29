// Deux paires adjacentes, sept instants par paire. Seules les sorties de la dernière
// phase de contrôle quittent PJRT. Les temps muraux incluent chaque soumission et sa fin.
const std = @import("std");
const pjrt = @import("pjrt");

const h = 768;
const w = 1280;
const area = h * w;
const steps = 14;
const Mode = enum { direct, froid, instants, suite };
const Context = struct {
    io: std.Io,
    alloc: std.mem.Allocator,
    api: *const pjrt.Api,
    client: *pjrt.Client,

    fn awaitEvent(self: Context, event: ?*pjrt.Event) !void {
        const ev = event orelse return error.MissingEvent;
        defer ev.deinit(self.api);
        try ev.await(self.api, self.io);
    }

    fn program(self: Context, kind: Mode) !*pjrt.LoadedExecutable {
        const path = try std.fmt.allocPrint(self.alloc, "{s}.mlir", .{@tagName(kind)});
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.alloc, .limited(128 * 1024 * 1024));
        const exe = try self.client.compileRaw(self.api, .{
            .bytecode = bytes,
            .bytecode_format = .mlir,
            .compile_options_pb = "\x1a\x0e\x20\x01\x28\x01\x4a\x08\x08\x01\x10\x01\x1a\x02\x08\x00",
        });
        errdefer exe.deinit(self.api);
        const compiled = try exe.executable(self.api);
        defer compiled.deinit(self.api);
        var serial = try compiled.serialize(self.api);
        defer serial.deinit();
        const file = try std.fmt.allocPrint(self.alloc, "{s}.pjrt", .{@tagName(kind)});
        try std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = file, .data = serial.bytes });
        return exe;
    }

    fn input(self: Context, name: []const u8, inputs: *[steps]*pjrt.Buffer, start: usize, total: *usize) !void {
        const data = try std.Io.Dir.cwd().readFileAlloc(self.io, name, self.alloc, .limited(11 * area * 2 + 1));
        if (data.len != 11 * area * 2) return error.InvalidPair;
        for (0..7) |k| {
            const u: f16 = @as(f16, @floatFromInt(k + 1)) / 8;
            @memset(std.mem.bytesAsSlice(u16, data[6 * area * 2 .. 7 * area * 2]), @as(u16, @bitCast(u)));
            const devices = self.client.addressableDevices(self.api);
            const buf, const transferred = try self.client.bufferFromHostBuffer(self.api, .{
                .data = data.ptr,
                .dims = &.{ 1, 11, h, w },
                .buffer_type = .f16,
                .byte_strides = null,
                .layout = .{ .tiled = .{ .minor_to_major = &.{ 3, 2, 1, 0 }, .tile_dims = &.{}, .tile_dims_sizes = &.{} } },
                .host_buffer_semantics = .ImmutableUntilTransferCompletes,
                .dst = .{ .device = devices[0] },
            });
            inputs[start + k] = buf;
            total.* += 1;
            if (transferred != null) try self.awaitEvent(transferred);
            try self.awaitEvent(buf.readyEvent(self.api));
        }
    }

    fn apply(self: Context, exe: *pjrt.LoadedExecutable, mode: Mode, pair: *pjrt.Buffer, features: *?*pjrt.Buffer) ![2]*pjrt.Buffer {
        const reuse = mode == .instants or mode == .suite;
        const save = mode == .froid or mode == .suite;
        const args: [2]*const pjrt.Buffer = .{ pair, if (reuse) features.* orelse return error.MissingFeatures else pair };
        // Les quatre modules du préparateur ont précisément deux ou trois sorties externes.
        var out: [3]*pjrt.Buffer = undefined;
        var events = [1]?*pjrt.Event{null};
        const indices = [_]i64{ 0, 1 };
        const n: usize = if (reuse) 2 else 1;
        try exe.execute(self.api, .{
            .arguments = &.{&args},
            .num_args = n,
            .results = &.{&out},
            .events = &events,
            .non_donatable_input_indices = indices[0..n],
            .context = null,
        });
        errdefer for (out[0..if (save) @as(usize, 3) else 2]) |b| b.deinit(self.api);
        try self.awaitEvent(events[0]);
        for (out[0..2], [_]i64{ 4, 1 }) |buffer, c| {
            if (buffer.elementType(self.api) != .f16 or !std.mem.eql(i64, buffer.dimensions(self.api), &.{ 1, c, h, w }))
                return error.InvalidOutput;
        }
        if (save) {
            if (!std.mem.eql(i64, out[2].dimensions(self.api), &.{ 2, 4, h, w }) or out[2].elementType(self.api) != .f16)
                return error.InvalidFeatures;
            if (features.*) |old| old.deinit(self.api);
            features.* = out[2];
        }
        return out[0..2].*;
    }

    fn sequence(self: Context, programs: *const [4]*pjrt.LoadedExecutable, inputs: *const [steps]*pjrt.Buffer, cached: bool, verify: bool, sample: ?*[steps]i128) !void {
        var features: ?*pjrt.Buffer = null;
        defer if (features) |b| b.deinit(self.api);
        for (inputs, 0..) |pair, k| {
            const mode: Mode = if (!cached) .direct else if (k == 0) .froid else if (k == 7) .suite else .instants;
            const before = std.Io.Timestamp.now(self.io, .awake);
            const outputs = try self.apply(programs[@backingInt(mode)], mode, pair, &features);
            defer for (outputs) |b| b.deinit(self.api);
            if (sample) |elapsed| elapsed[k] = before.untilNow(self.io, .awake).toNanoseconds();
            if (verify) for (outputs, [_]usize{ 4, 1 }, 0..) |out, c, index| {
                const bytes = try self.alloc.alloc(u8, area * c * 2);
                defer self.alloc.free(bytes);
                try self.awaitEvent(try out.toHostBuffer(self.api, bytes));
                const label: []const u8 = if (cached) "reprise" else "direct";
                const name = try std.fmt.allocPrint(self.alloc, "{s}-{d}-{d}.fp16", .{ label, k, index });
                try std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = name, .data = bytes });
            };
        }
    }
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len != 3) return error.ExpectedPluginAndRuns;
    const runs = try std.fmt.parseInt(usize, args[2], 10);
    if (runs < 2) return error.InvalidRuns;
    const api = try pjrt.Api.loadFrom(try alloc.dupeSentinel(u8, args[1], 0));
    const client = try pjrt.Client.init(api, &.{pjrt.NamedValue.init(.bool, "preallocate", false)});
    defer client.deinit(api);
    const devices = client.addressableDevices(api);
    if (devices.len != 1 or devices[0].getDescription(api).id(api) != 0) return error.InvalidDevice;
    const ctx = Context{ .io = init.io, .alloc = alloc, .api = api, .client = client };
    var programs: [4]*pjrt.LoadedExecutable = undefined;
    var loaded: usize = 0;
    defer for (programs[0..loaded]) |exe| exe.deinit(api);
    for ([_]Mode{ .direct, .froid, .instants, .suite }, &programs) |mode, *ptr| {
        ptr.* = try ctx.program(mode);
        loaded += 1;
    }
    var inputs: [steps]*pjrt.Buffer = undefined;
    var uploaded: usize = 0;
    defer for (inputs[0..uploaded]) |buf| buf.deinit(api);
    try ctx.input("précédente.fp16", &inputs, 0, &uploaded);
    try ctx.input("actuelle.fp16", &inputs, 7, &uploaded);
    for ([_]bool{ false, true, true, false }, 0..) |cached, round| {
        // La mesure inclut le passage froid et la transition entre les deux paires.
        for (0..3) |_| try ctx.sequence(&programs, &inputs, cached, false, null);
        for (0..runs) |k| {
            var elapsed: [steps]i128 = undefined;
            const start = std.Io.Timestamp.now(init.io, .awake);
            try ctx.sequence(&programs, &inputs, cached, false, &elapsed);
            const ns = start.untilNow(init.io, .awake).toNanoseconds();
            for (elapsed, 0..) |step_ns, i| std.debug.print("step_ns\t{d}\t{d}\t{d}\t{d}\n", .{ round, k, i, step_ns });
            std.debug.print("sequence_ns\t{d}\t{d}\t{d}\n", .{ round, k, ns });
        }
    }
    for ([_]bool{ false, true }) |cached| try ctx.sequence(&programs, &inputs, cached, true, null);
}
