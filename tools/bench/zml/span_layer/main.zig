const std = @import("std");
const pjrt = @import("pjrt");
const layer = @import("layer.zig");
const trace = @import("trace.zig");
const gmflow = @import("gmflow_match.zig");

const Fragment = struct {
    variants: []const []const u8,
    inputs: []const struct { shape: [4]i64, file: ?[]const u8 = null },
    resident_program: ?[]const u8 = null,
    reuse_executables: bool = false,
    output: [4]i64,
    previous_from_image: ?[]const u8 = null,
};

fn volume(shape: [4]i64, element_size: usize) !usize {
    var bytes = element_size;
    for (shape) |dim| {
        if (dim <= 0) return error.InvalidShape;
        bytes = try std.math.mul(usize, bytes, @intCast(dim));
    }
    return bytes;
}

fn wait(event: ?*pjrt.Event, api: *const pjrt.Api, io: std.Io) !void {
    if (event) |ev| {
        defer ev.deinit(api);
        try ev.await(api, io);
    }
}

fn call(exe: *pjrt.LoadedExecutable, api: *const pjrt.Api, io: std.Io, inputs: []const *const pjrt.Buffer, indices: []const i64) !*pjrt.Buffer {
    var results: [1]*pjrt.Buffer = undefined;
    var events = [1]?*pjrt.Event{null};
    try exe.execute(api, .{
        .arguments = &.{inputs.ptr},
        .num_args = inputs.len,
        .results = &.{&results},
        .events = &events,
        .non_donatable_input_indices = indices,
        .context = null,
    });
    errdefer results[0].deinit(api);
    try wait(events[0] orelse return error.MissingCompletionEvent, api, io);
    return results[0];
}

const Study = enum {
    direct,
    vertical,
    strips,
    square4,
    block90,
    flat_gate,
    gate_pipeline,
    gate_indexed,
    chain,
    chain_sum,
    stream_rows,
    phase3,
    matching,
    matching_online,
    fragment,

    const flags = std.StaticStringMap(Study).initComptime(.{
        .{ "--phases3", .phase3 },
        .{ "--chaine-somme", .chain_sum },
        .{ "--lignes", .stream_rows },
        .{ "--direct", .direct },
        .{ "--bandes", .strips },
        .{ "--carre4", .square4 },
        .{ "--bloc90", .block90 },
        .{ "--porte2d", .flat_gate },
        .{ "--porte-etat", .gate_pipeline },
        .{ "--porte-indice", .gate_indexed },
        .{ "--chaine", .chain },
    });

    fn names(self: Study, fragment: ?Fragment) []const []const u8 {
        return switch (self) {
            .direct => &.{"direct"},
            .vertical => &.{ "direct", "vertical" },
            .strips => &.{ "direct", "vertical", "strips" },
            .square4 => &.{ "direct", "square4" },
            .block90 => &.{ "direct", "strips" },
            .flat_gate => &.{ "direct", "flat_gate" },
            .gate_pipeline => &.{ "direct", "gate_pipeline" },
            .chain => &.{ "direct", "chain_loop" },
            .chain_sum => &.{ "direct", "chain_sum" },
            .stream_rows => &.{ "direct", "stream_rows" },
            .phase3 => &.{ "direct", "phase3" },
            .gate_indexed => &.{ "direct", "gate_indexed" },
            .matching => &.{ "stacked", "split" },
            .matching_online => &.{ "split", "online" },
            .fragment => fragment.?.variants,
        };
    }
};

fn emitVariants(init: std.process.Init, output: []const u8, op: anytype, variants: []const @TypeOf(op.variant)) !void {
    const alloc = init.arena.allocator();
    var marked = op;
    for (variants) |variant| {
        marked.variant = variant;
        const name = try std.fmt.allocPrint(alloc, "kirari_span_{s}", .{@tagName(variant)});
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}.mlir", .{ output, @tagName(variant) });
        try trace.write(init, path, name, marked);
    }
}

// Le dernier argument peut être produit par un autre module SDK dans le même client.
fn residentArgument(init: std.process.Init, client: *pjrt.Client, api: *const pjrt.Api, directory: []const u8, name: []const u8, options: []const u8, inputs: []const *const pjrt.Buffer, indices: []const i64, shape: [4]i64, runs: usize, warmup: usize) !*pjrt.Buffer {
    const alloc = init.arena.allocator();
    const io = init.io;
    const path = try std.fs.path.join(alloc, &.{ directory, name });
    const mlir = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(128 * 1024 * 1024));
    const exe = try client.compileRaw(api, .{ .bytecode = mlir, .bytecode_format = .mlir, .compile_options_pb = options });
    defer exe.deinit(api);
    const compiled = try exe.executable(api);
    defer compiled.deinit(api);
    var serial = try compiled.serialize(api);
    defer serial.deinit();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(alloc, "{s}.pjrt", .{path}), .data = serial.bytes });
    for (0..warmup) |_| (try call(exe, api, io, inputs, indices)).deinit(api);
    for (0..runs) |k| {
        const start = std.Io.Timestamp.now(io, .awake);
        const result = try call(exe, api, io, inputs, indices);
        const ns = start.untilNow(io, .awake).toNanoseconds();
        result.deinit(api);
        std.debug.print("resident_input_ns\t{d}\t{d}\n", .{ k, ns });
    }
    const value = try call(exe, api, io, inputs, indices);
    errdefer value.deinit(api);
    if (value.elementType(api) != .f16 or !std.mem.eql(i64, value.dimensions(api), &shape)) return error.InvalidCachedArgument;
    return value;
}

fn measure(init: std.process.Init, plugin: []const u8, output: []const u8, runs: usize, warmup: usize, mode: Study, fragment: ?Fragment) !void {
    const matching = mode == .matching or mode == .matching_online;
    const alloc = init.arena.allocator();
    const io = init.io;
    const cwd = std.Io.Dir.cwd();
    const api = try pjrt.Api.loadFrom(try alloc.dupeSentinel(u8, plugin, 0));
    const client = try pjrt.Client.init(api, &.{pjrt.NamedValue.init(.bool, "preallocate", false)});
    defer client.deinit(api);
    const devices = client.addressableDevices(api);
    if (devices.len != 1 or devices[0].getDescription(api).id(api) != 0) return error.ExpectedOneVisibleDeviceAtZero;
    const gpu = devices[0].getDescription(api).kind(api);
    std.debug.print("device\t{s}\n", .{gpu});

    // CompileOptionsProto du lecteur (network.cpp), 1 réplique, 1 partition, carte 0.
    const options = "\x1a\x0e\x20\x01\x28\x01\x4a\x08\x08\x01\x10\x01\x1a\x02\x08\x00";
    var storage: [3]*pjrt.LoadedExecutable = undefined;
    const variants = mode.names(fragment);
    const exes = storage[0..variants.len];
    var built: usize = 0;
    defer for (exes[0..built]) |exe| exe.deinit(api);
    for (exes, variants) |*exe, variant| {
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}.mlir", .{ output, variant });
        // Les préfixes de RIFE et le DistilDRBA intégral contiennent leurs poids FP16 en texte MLIR.
        const mlir = try cwd.readFileAlloc(io, path, alloc, .limited(128 * 1024 * 1024));
        const key = std.hash.Fnv1a_64.hash(mlir);
        const cache = try std.fmt.allocPrint(alloc, "{s}.{x:0>16}.0.pjrt", .{ path, key });
        const load_saved = if (fragment) |f| f.reuse_executables else false;
        exe.* = if (load_saved) load: {
            const binary = try cwd.readFileAlloc(io, cache, alloc, .limited(512 * 1024 * 1024));
            break :load try client.deserializeAndLoad(api, binary);
        } else try client.compileRaw(api, .{ .bytecode = mlir, .bytecode_format = .mlir, .compile_options_pb = options });
        built += 1;
        const program = try exe.*.executable(api);
        defer program.deinit(api);
        if (!load_saved) {
            var serialized = try program.serialize(api);
            defer serialized.deinit();
            try cwd.writeFile(io, .{ .sub_path = cache, .data = serialized.bytes });
        } else std.debug.print("cache_charge\t{s}\t{s}\n", .{ variant, cache });
        const stats = try program.getCompiledMemoryStats(api);
        std.debug.print("memory\t{s}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ variant, stats.argument_size_in_bytes, stats.output_size_in_bytes, stats.temp_size_in_bytes, stats.alias_size_in_bytes, stats.generated_code_size_in_bytes });
    }
    // Fragment avec 0/0 : inspecter les exécutables et leurs thunks avant de chronométrer.
    if (runs == 0) return;
    const input_count: usize = if (fragment) |f| f.inputs.len else if (matching) 2 else 1;
    const buffers = try alloc.alloc(*pjrt.Buffer, input_count);
    const inputs = try alloc.alloc(*const pjrt.Buffer, input_count);
    const indices = try alloc.alloc(i64, input_count);
    var uploaded: usize = 0;
    defer for (buffers[0..uploaded]) |buffer| buffer.deinit(api);
    for (0..input_count) |index| {
        indices[index] = @intCast(index);
        const input_shape = if (fragment) |f| f.inputs[index].shape else if (matching) gmflow.shape else layer.shape;
        if (fragment) |f| if (f.inputs[index].file == null) {
            if (index == 0 or index + 1 != input_count) return error.InvalidCachedArgument;
            const cached = try residentArgument(init, client, api, output, f.resident_program orelse return error.MissingCachedProgram, options, inputs[0..index], indices[0..index], input_shape, runs, warmup);
            buffers[index] = cached;
            inputs[index] = cached;
            uploaded += 1;
            continue;
        };
        const data = if (matching or fragment != null) from_file: {
            const file = if (fragment) |f| f.inputs[index].file.? else if (index == 0) "q.f32" else "k.f32";
            const path = try std.fs.path.join(alloc, &.{ output, file });
            const bytes = try volume(input_shape, if (matching) 4 else 2);
            const raw = try cwd.readFileAlloc(io, path, alloc, .limited(try std.math.add(usize, bytes, 1)));
            if (raw.len != bytes) return error.InvalidFeatureCapture;
            break :from_file raw;
        } else random_values: {
            const host = try alloc.alloc(f16, try volume(input_shape, 1));
            var prng = std.Random.DefaultPrng.init(0x5350414e);
            const random = prng.random();
            for (host) |*p| p.* = @floatCast((random.float(f32) - 0.5) * 2);
            break :random_values std.mem.sliceAsBytes(host);
        };
        const input, const transfer = try client.bufferFromHostBuffer(api, .{
            .data = data.ptr,
            .dims = &input_shape,
            .buffer_type = if (matching) .f32 else .f16,
            .byte_strides = null,
            .layout = .{ .tiled = .{ .minor_to_major = &.{ 3, 2, 1, 0 }, .tile_dims = &.{}, .tile_dims_sizes = &.{} } },
            .host_buffer_semantics = .ImmutableUntilTransferCompletes,
            .dst = .{ .device = devices[0] },
        });
        inputs[index] = input;
        buffers[index] = input;
        uploaded += 1;
        try wait(transfer, api, io);
        try wait(input.readyEvent(api), api, io);
    }

    // L'ancre d'une série F,R,…,R,T sort du même exécutable dense que le témoin courant.
    // Sa sortie devient l'entrée 1 de T et reste sur GPU; une lecture après les séries sert au contrôle CPU.
    const anchor_file = if (fragment) |f| f.previous_from_image else null;
    if (anchor_file) |filename| {
        const f = fragment.?;
        if (input_count < 2 or !std.mem.eql(u8, variants[0], "dense") or !std.mem.eql(i64, &f.inputs[1].shape, &f.output))
            return error.InvalidAnchor;
        const shape = f.inputs[0].shape;
        const file = try std.fs.path.join(alloc, &.{ output, filename });
        const bytes = try volume(shape, 2);
        const raw = try cwd.readFileAlloc(io, file, alloc, .limited(bytes + 1));
        if (raw.len != bytes) return error.InvalidFeatureCapture;
        const anchor, const transfer = try client.bufferFromHostBuffer(api, .{
            .data = raw.ptr,
            .dims = &shape,
            .buffer_type = .f16,
            .byte_strides = null,
            .layout = .{ .tiled = .{ .minor_to_major = &.{ 3, 2, 1, 0 }, .tile_dims = &.{}, .tile_dims_sizes = &.{} } },
            .host_buffer_semantics = .ImmutableUntilTransferCompletes,
            .dst = .{ .device = devices[0] },
        });
        defer anchor.deinit(api);
        try wait(transfer, api, io);
        inputs[0] = anchor;
        const previous = try call(exes[0], api, io, inputs, indices);
        inputs[0] = buffers[0];
        buffers[1].deinit(api);
        buffers[1] = previous;
        inputs[1] = previous;
    }

    const entries = try alloc.alloc(u64, runs);
    const rounds: []const usize = switch (variants.len) {
        1 => &.{ 0, 0 },
        2 => &.{ 0, 1, 1, 0 },
        3 => &.{ 0, 1, 2, 2, 1, 0 },
        else => unreachable,
    };
    for (rounds, 0..) |which, round| {
        for (0..warmup) |_| (try call(exes[which], api, io, inputs, indices)).deinit(api);
        for (entries) |*ns| {
            const start: std.Io.Timestamp = .now(io, .awake);
            const result = try call(exes[which], api, io, inputs, indices);
            ns.* = @intCast(start.untilNow(io, .awake).toNanoseconds());
            result.deinit(api);
        }
        for (entries, 0..) |ns, k| std.debug.print("time\t{s}\t{d}\t{d}\t{d}\n", .{ variants[which], round, k, ns });
    }
    // Une seule lecture hôte par variante, après les séries.
    const result_size: usize = if (fragment) |f| try volume(f.output, 2) else if (matching) gmflow.flow_bytes else try volume(layer.shape, 2);
    const dst = try alloc.alloc(u8, result_size);
    if (anchor_file != null) {
        try wait(try buffers[1].toHostBuffer(api, dst), api, io);
        const path = try std.fs.path.join(alloc, &.{ output, "ancre-pjrt.fp16" });
        try cwd.writeFile(io, .{ .sub_path = path, .data = dst });
    }
    for (exes, variants) |exe, variant| {
        const result = try call(exe, api, io, inputs, indices);
        defer result.deinit(api);
        try wait(try result.toHostBuffer(api, dst), api, io);
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}.{s}", .{ output, variant, if (matching) "f32" else "fp16" });
        try cwd.writeFile(io, .{ .sub_path = path, .data = dst });
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len < 2) return error.ExpectedEmitOrMeasure;
    const command = args[1];
    const last = args[args.len - 1];
    const span_study = Study.flags.get(last);
    const match_commands = std.StaticStringMap(Study).initComptime(.{
        .{ "emit-match", .matching },               .{ "measure-match", .matching },
        .{ "emit-match-online", .matching_online }, .{ "measure-match-online", .matching_online },
    });
    const match_mode = match_commands.get(command);
    const mode: Study = match_mode orelse if (std.mem.eql(u8, command, "measure-fragment")) .fragment else span_study orelse .vertical;
    if (span_study != null and (match_mode != null or mode == .fragment)) return error.InvalidMode;
    const nargs = args.len - @intFromBool(span_study != null);
    if (nargs == 4 and std.mem.eql(u8, command, "emit")) {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], alloc, .limited(64 * 1024 * 1024));
        if (mode == .chain or mode == .chain_sum or mode == .stream_rows) {
            const chain = @import("block_chain.zig");
            const variants: []const chain.Variant = switch (mode) {
                .chain => &.{ .direct, .chain_loop },
                .chain_sum => &.{ .direct, .chain_sum },
                .stream_rows => &.{ .direct, .stream_rows },
                else => unreachable,
            };
            try emitVariants(init, args[3], try chain.Chain.fromPackage(bytes), variants);
        } else if (mode == .block90 or mode == .flat_gate or mode == .gate_pipeline or mode == .gate_indexed) {
            const block = @import("block.zig");
            const variants: []const block.Variant = switch (mode) {
                .block90 => &.{ .direct, .strips },
                .flat_gate => &.{ .direct, .flat_gate },
                .gate_pipeline => &.{ .direct, .gate_pipeline },
                .gate_indexed => &.{ .direct, .gate_indexed },
                else => unreachable,
            };
            try emitVariants(init, args[3], try block.Block.fromPackage(bytes), variants);
        } else {
            const variants: []const layer.Variants = switch (mode) {
                .direct => &.{.direct},
                .strips => &.{ .direct, .vertical, .strips },
                .square4 => &.{ .direct, .square4 },
                .phase3 => &.{ .direct, .phase3 },
                .vertical => &.{ .direct, .vertical },
                else => unreachable,
            };
            try emitVariants(init, args[3], try layer.Layer.fromPackage(bytes), variants);
        }
    } else if (nargs == 4 and match_mode != null and std.mem.startsWith(u8, command, "emit-")) {
        const constants = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], alloc, .limited(gmflow.package_bytes + 1));
        const pair: [2]gmflow.Variant = if (mode == .matching_online) .{ .split, .online } else .{ .stacked, .split };
        for (pair) |variant| {
            const name = @tagName(variant);
            const path = try std.fmt.allocPrint(alloc, "{s}/{s}.mlir", .{ args[3], name });
            try trace.write(init, path, name, gmflow.Match{ .package = constants, .variant = variant });
        }
    } else if (nargs == 6 and (std.mem.eql(u8, args[1], "measure") or (match_mode != null and std.mem.startsWith(u8, command, "measure-")) or std.mem.eql(u8, args[1], "measure-fragment"))) {
        const runs = try std.fmt.parseInt(usize, args[4], 10);
        const warmup = try std.fmt.parseInt(usize, args[5], 10);
        const compile_only = mode == .fragment and runs == 0 and warmup == 0;
        if (!compile_only and (runs < 2 or warmup == 0)) return error.InvalidIterations;
        var fragment: ?Fragment = null;
        if (std.mem.eql(u8, args[1], "measure-fragment")) {
            const path = try std.fs.path.join(alloc, &.{ args[3], "case.json" });
            const raw = try std.Io.Dir.cwd().readFileAlloc(init.io, path, alloc, .limited(1024 * 1024));
            const parsed = try std.json.parseFromSlice(Fragment, alloc, raw, .{ .ignore_unknown_fields = true });
            fragment = parsed.value;
            if (parsed.value.inputs.len == 0 or parsed.value.variants.len != 2) return error.InvalidFragment;
            const cached = parsed.value.resident_program != null;
            if (cached != (parsed.value.inputs[parsed.value.inputs.len - 1].file == null) or (cached and parsed.value.previous_from_image != null)) return error.InvalidFragment;
        }
        try measure(init, args[2], args[3], runs, warmup, mode, fragment);
    } else return error.ExpectedEmitOrMeasure;
}
