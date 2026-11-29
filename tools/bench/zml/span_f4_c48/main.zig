//! F(4,3) vertical de SPAN Performance. Les six plans partagent une convolution
//! horizontale groupée ; le choix de la tuile physique appartient au compilateur.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

const channels = 48;
const rows = 36;
const shape = [4]i64{ 1, 540, 960, channels };
const a = 0.75;
const b = 1.5;
const aa = a * a;
const bb = b * b;
const filter_bytes = channels * 9 * channels * @sizeOf(f16);

fn conv(x: Tensor, weights: Tensor, vertical_pad: i64, groups: i64) Tensor {
    return x.conv2d(weights, .{
        .padding = &.{ vertical_pad, vertical_pad, 1, 1 },
        .input_feature_dimension = 3,
        .input_spatial_dimensions = &.{ 1, 2 },
        .kernel_input_feature_dimension = 3,
        .kernel_spatial_dimensions = &.{ 1, 2 },
        .output_feature_dimension = 3,
        .output_spatial_dimensions = &.{ 1, 2 },
        .feature_group_count = groups,
    });
}

fn filters(weights: Tensor) Tensor {
    const ca = 1.0 / (2 * aa * (aa - bb));
    const cb = 1.0 / (2 * bb * (bb - aa));
    const w = weights.convert(.f64);
    const lo = w.slice(1, .{ .end = 1 });
    const mid = w.slice(1, .{ .start = 1, .end = 2 });
    const hi = w.slice(1, .{ .start = 2 });
    const ua = lo.add(hi.scale(aa));
    const ub = lo.add(hi.scale(bb));
    const v = Tensor.concatenate(&.{
        lo.scale(1.0 / (aa * bb)),      ua.add(mid.scale(a)).scale(ca), ua.sub(mid.scale(a)).scale(ca),
        ub.add(mid.scale(b)).scale(cb), ub.sub(mid.scale(b)).scale(cb), hi,
    }, 0);
    return v.convert(.f32).convert(.f16);
}

fn transform(x: [6]Tensor) Tensor {
    const ua = x[4].sub(x[2].scale(bb));
    const va = x[3].scale(a).sub(x[1].scale(a * bb));
    const ub = x[4].sub(x[2].scale(aa));
    const vb = x[3].scale(b).sub(x[1].scale(b * aa));
    const v = Tensor.concatenate(&.{
        x[0].scale(aa * bb).add(x[4]).sub(x[2].scale(aa + bb)), ua.add(va), ua.sub(va),
        ub.add(vb),                                             ub.sub(vb), x[1].scale(aa * bb).add(x[5]).sub(x[3].scale(aa + bb)),
    }, 3);
    return v.clamp(.scalar(-65504, .f32), .scalar(65504, .f32)).convert(.f16);
}

fn band(input: Tensor, weights: Tensor, bias: Tensor) Tensor {
    var x: [6]Tensor = undefined;
    for (&x, 0..) |*part, k| {
        const pos: i64 = @intCast(k);
        part.* = input.slice(1, .{ .start = pos, .end = pos + rows - 3, .step = 4 }).convert(.f32);
    }
    const products = conv(transform(x), weights, 0, 6);
    var m: [6]Tensor = undefined;
    for (&m, 0..) |*part, k| {
        const pos: i64 = @intCast(k * channels);
        part.* = products.slice(3, .{ .start = pos, .end = pos + channels }).convert(.f32);
    }
    const left = m[1].add(m[2]);
    const right = m[3].add(m[4]);
    const dl = m[1].sub(m[2]);
    const dr = m[3].sub(m[4]);
    const y = Tensor.stack(&.{
        m[0].add(left).add(right),                        dl.scale(a).add(dr.scale(b)), left.scale(aa).add(right.scale(bb)),
        m[5].add(dl.scale(a * aa)).add(dr.scale(b * bb)),
    }, 2, .phase).reshape(.{ 1, rows, shape[2], channels });
    return y.add(bias.broadcast(y.shape(), &.{3})).relu().convert(.f16);
}

const Interior = struct {
    image: Tensor,
    weights: Tensor,
    bias: Tensor,
    pub const State = struct { first: Tensor, output: Tensor };
    pub fn cond(_: Interior, s: State) Tensor {
        return s.first.cmp(.LT, .scalar(shape[1] - rows, .i32));
    }
    pub fn body(self: Interior, s: State) State {
        const x = self.image.slice(1, .dyn(s.first.addConstant(-1), rows + 2));
        return .{ .first = s.first.addConstant(rows), .output = s.output.dynamicUpdateSlice1d(band(x, self.weights, self.bias), 1, s.first) };
    }
};

fn vertical(image: Tensor, weights: Tensor, bias: Tensor) Tensor {
    const w = filters(weights);
    const x = image.withTags(.{ .n, .h, .w, .c });
    const top = x.slice(1, .{ .end = rows + 1 }).pad(0, .{ .h = Tensor.Pad{ .low = 1 } });
    const out = Tensor.zeroes(image.shape()).dynamicUpdateSlice1d(band(top, w, bias), 1, .scalar(0, .i32));
    const center = zml.ops.@"while"(Interior, .{ .image = x, .weights = w, .bias = bias }, .{ .first = .scalar(rows, .i32), .output = out });
    const bottom = x.slice(1, .{ .start = shape[1] - rows - 1 }).pad(0, .{ .h = Tensor.Pad{ .high = 1 } });
    return center.output.dynamicUpdateSlice1d(band(bottom, w, bias), 1, .scalar(shape[1] - rows, .i32));
}

const Layer = struct {
    data: []const u8,
    f4: bool,
    pub fn trace(self: Layer, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const x = Tensor.init(@as([]const i64, &shape), .f16);
        const loc = compiler.unknown_location;
        _ = scope.block.addArgument(mlir.Type.rankedTensor(x.dims(), compiler.mlirType(.f16)), loc);
        scope.registerTensorAsBlockArgument(x.id, 0);
        const w = Tensor.constantTensor(.init(.{ channels, 3, 3, channels }, .f16), self.data[0..filter_bytes]);
        const bias = Tensor.constantTensor(.init(.{channels}, .f32), self.data[filter_bytes..]);
        const output = if (self.f4) vertical(x, w, bias) else blk: {
            const c = conv(x, w, 1, 1);
            break :blk c.add(bias.convert(.f16).broadcast(c.shape(), &.{3})).relu();
        };
        _ = func.return_(compiler.mlir_ctx, output.value(), loc).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len != 3) return error.ExpectedWeightsAndDirectory;
    const bytes = filter_bytes + channels * @sizeOf(f32);
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], allocator, .limited(bytes + 1));
    if (data.len != bytes) return error.InvalidWeights;
    for ([_][]const u8{ "direct", "vertical4" }, 0..) |name, i| {
        const path = try std.fmt.allocPrint(allocator, "{s}/{s}.mlir", .{ args[2], name });
        try @import("trace.zig").write(init, path, name, Layer{ .data = data, .f4 = i == 1 });
    }
}
