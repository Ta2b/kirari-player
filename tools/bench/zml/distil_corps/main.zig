//! Huit résiduels 3×3 DistilDRBA, extraits du dernier IFBlock.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Residual = @import("rife_blocks.zig").Residual;
const activation = @import("rife_activation.zig");
const trace = @import("trace.zig");
const Tensor = zml.Tensor;

const h = 48;
const w = 80;
const c = 96;
const filter_bytes = c * c * 9 * @sizeOf(f16);
const unit_bytes = filter_bytes + 2 * c * @sizeOf(f16);

fn phases(x: Tensor) Tensor {
    const pad = x.transpose(.{ 0, 2, 3, 1 }).withTags(.{ .n, .y, .x, .c }).pad(0, .{
        .y = Tensor.Pad{ .low = 1, .high = 1 },
        .x = Tensor.Pad{ .low = 1, .high = 1 },
    });
    var lines: [4]Tensor = undefined;
    for (&lines, 0..) |*line, j| {
        const from: i64 = @intCast(j);
        line.* = pad.slice(1, .{ .start = from, .end = from + h - 1, .step = 2 }).convert(.f32);
    }
    // Une phase par lot. Les trois décalages horizontaux se contractent avec les canaux.
    const v = Tensor.concatenate(&.{ lines[0].sub(lines[2]), lines[1].add(lines[2]), lines[2].sub(lines[1]), lines[1].sub(lines[3]) }, 0).convert(.f16);
    var columns: [3]Tensor = undefined;
    for (&columns, 0..) |*column, j| {
        const from: i64 = @intCast(j);
        column.* = v.slice(2, .{ .start = from, .end = from + w });
    }
    return Tensor.concatenate(&columns, 3).reshape(.{ 4, h / 2 * w, 3 * c });
}

fn filterPhases(w_oihw: Tensor) Tensor {
    const weights = w_oihw.transpose(.{ 2, 3, 1, 0 }).convert(.f32);
    const a = weights.slice(0, .{ .end = 1 });
    const b = weights.slice(0, .{ .start = 1, .end = 2 });
    const d = weights.slice(0, .{ .start = 2, .end = 3 });
    return Tensor.concatenate(&.{ a, a.add(b).add(d).scale(0.5), a.sub(b).add(d).scale(0.5), d }, 0)
        .convert(.f16).reshape(.{ 4, 3 * c, c });
}

fn winograd(x: Tensor, weights: Tensor) Tensor {
    const products = phases(x).dotGeneral(filterPhases(weights), &.{.{ 2, 1 }}, &.{.{ 0, 0 }})
        .reshape(.{ 4, h / 2, w, c }).convert(.f32);
    var m: [4]Tensor = undefined;
    for (&m, 0..) |*term, j| {
        const from: i64 = @intCast(j);
        term.* = products.slice(0, .{ .start = from, .end = from + 1 });
    }
    const even = m[0].add(m[1]).add(m[2]);
    const odd = m[1].sub(m[2]).sub(m[3]);
    return Tensor.stack(&.{ even, odd }, 2, .phase).reshape(.{ 1, h, w, c }).convert(.f16).transpose(.{ 0, 3, 1, 2 });
}

const Body = struct {
    weights: []const u8,
    vertical: bool,

    pub fn trace(self: Body, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        if (self.weights.len != unit_bytes * 8) return error.InvalidWeights;
        var x = Tensor.init(.{ 1, c, h, w }, .f16);
        const loc = compiler.unknown_location;
        _ = scope.block.addArgument(mlir.Type.rankedTensor(x.dims(), compiler.mlirType(.f16)), loc);
        scope.registerTensorAsBlockArgument(x.id, 0);
        var names: [8][80]u8 = undefined;
        for (0..8) |index| {
            const name = try std.fmt.bufPrint(&names[index], "/block2/convblock/convblock.{d}/conv/Conv", .{index});
            compiler.pushLocation(@src(), name);
            defer compiler.popLocation();
            const raw = self.weights[index * unit_bytes ..][0..unit_bytes];
            const k = Tensor.constantTensor(.init(.{ c, c, 3, 3 }, .f16), raw[0..filter_bytes]);
            const bias = Tensor.constantTensor(.init(.{c}, .f16), raw[filter_bytes..][0 .. c * 2]);
            const beta = Tensor.constantTensor(.init(.{ 1, c, 1, 1 }, .f16), raw[filter_bytes + c * 2 ..]);
            if (self.vertical) {
                const y = winograd(x, k);
                const with_bias = y.add(bias.broadcast(y.shape(), &.{1}));
                x = activation.leaky(with_bias.mul(beta.broad(y.shape())).add(x), false);
            } else {
                const unit: Residual = .{ .layer = .{ .weight = k, .bias = bias, .name = name }, .beta = beta };
                x = unit.forward(x, false);
            }
        }
        _ = func.return_(compiler.mlir_ctx, x.value(), loc).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len != 3) return error.ExpectedWeightsAndOutputFolder;
    const weights = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], alloc, .limited(8 * unit_bytes + 1));
    for ([_]bool{ false, true }) |vertical| {
        const variant = if (vertical) "vertical_dot" else "direct";
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}.mlir", .{ args[2], variant });
        try trace.write(init, path, variant, Body{ .weights = weights, .vertical = vertical });
    }
}
