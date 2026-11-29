//! Convolution c1_r du premier bloc SPAN Balanced sur les activations NHWC du lecteur.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

pub const shape = [4]i64{ 1, 540, 960, 64 };
pub const Variants = enum { direct, vertical, strips, square4, phase3 };
pub const Layer = struct {
    weight: []const u8,
    bias: []const u8,
    variant: Variants = .direct,

    pub fn fromPackage(package: []const u8) !Layer {
        if (package.len < 40 or !std.mem.eql(u8, package[0..8], "AJPSPAN8")) return error.InvalidSpanWeights;
        if (std.mem.readInt(u32, package[8..12], .little) != 2 or std.mem.readInt(u32, package[12..16], .little) != 8 or
            std.mem.readInt(u32, package[16..20], .little) != 64 or std.mem.readInt(u32, package[20..24], .little) != 64 or
            std.mem.readInt(u64, package[24..32], .little) != package.len - 40 or
            std.mem.readInt(u32, package[32..36], .little) != std.hash.Crc32.hash(package[40..]) or
            std.mem.readInt(u32, package[36..40], .little) != 2) return error.InvalidSpanWeights;
        const bias_size = 64 * 4;
        const stem = 64 * 9 * 16 * 2 + bias_size;
        const filter = 64 * 9 * 64 * 2;
        const block_conv = filter + bias_size;
        // Entête + 25 échelles + stem ; vient ensuite la première convolution du premier bloc.
        const begin = 40 + 25 * 4 + stem;
        if (package.len < begin + block_conv) return error.TruncatedWeights;
        return .{ .weight = package[begin..][0..filter], .bias = package[begin + filter ..][0..bias_size] };
    }

    pub fn trace(self: Layer, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const image = Tensor.init(@as([]const i64, &shape), .f16);
        const loc = compiler.unknown_location;
        _ = scope.block.addArgument(mlir.Type.rankedTensor(image.dims(), compiler.mlirType(.f16)), loc);
        scope.registerTensorAsBlockArgument(image.id, 0);
        compiler.pushLocation(@src(), "block_1/c1_r.eval_conv");
        defer compiler.popLocation();
        const weight = Tensor.constantTensor(.init(.{ 64, 3, 3, 64 }, .f16), self.weight);
        const bias = Tensor.constantTensor(.init(.{64}, .f32), self.bias).convert(.f16);
        const y = switch (self.variant) {
            .direct => finish(convolve(image, weight, 1, 1), bias),
            .vertical => finish(winograd(image, weight), bias),
            .strips => runStrips(image, weight, bias),
            .phase3 => @import("phase3.zig").run(image, weight, bias),
            .square4 => @import("winograd4.zig").run(image, weight, bias),
        };
        _ = func.return_(compiler.mlir_ctx, y.value(), loc).appendTo(scope.block);
    }
};

fn convolve(image: Tensor, kernel: Tensor, vertical_padding: i64, groups: i64) Tensor {
    return image.conv2d(kernel, .{
        .padding = &.{ vertical_padding, vertical_padding, 1, 1 },
        .input_feature_dimension = 3,
        .input_spatial_dimensions = &.{ 1, 2 },
        .kernel_input_feature_dimension = 3,
        .kernel_spatial_dimensions = &.{ 1, 2 },
        .output_feature_dimension = 3,
        .output_spatial_dimensions = &.{ 1, 2 },
        .feature_group_count = groups,
    });
}

// F(2,3) sur les lignes. Les quatre produits horizontaux se rangent dans les
// groupes d'une même convolution 1×3 ; aucun dépliage des trois colonnes en mémoire.
fn winograd(image: Tensor, weight: Tensor) Tensor {
    const h = shape[1];
    const pad = image.withTags(.{ .n, .h, .w, .c }).pad(0, .{ .h = Tensor.Pad{ .low = 1, .high = 1 } });
    var rows: [4]Tensor = undefined;
    for (&rows, 0..) |*row, k| {
        const i: i64 = @intCast(k);
        row.* = pad.slice(1, .{ .start = i, .end = i + h - 1, .step = 2 });
    }
    const v = transformRows(rows);
    return reconstruct(convolve(v, transformFilter(weight), 0, 4));
}

fn finish(rows: Tensor, bias: Tensor) Tensor {
    return rows.add(bias.broadcast(rows.shape(), &.{3})).relu();
}

fn transformRows(rows: [4]Tensor) Tensor {
    return Tensor.concatenate(&.{ rows[0].sub(rows[2]), rows[1].add(rows[2]), rows[2].sub(rows[1]), rows[1].sub(rows[3]) }, 3);
}

fn transformFilter(weight: Tensor) Tensor {
    const w = weight.convert(.f32);
    const a = w.slice(1, .{ .start = 0, .end = 1 });
    const b = w.slice(1, .{ .start = 1, .end = 2 });
    const c = w.slice(1, .{ .start = 2, .end = 3 });
    return Tensor.concatenate(&.{ a, a.add(b).add(c).scale(0.5), a.sub(b).add(c).scale(0.5), c }, 0).convert(.f16);
}

fn reconstruct(y: Tensor) Tensor {
    var m: [4]Tensor = undefined;
    for (&m, 0..) |*part, k| {
        const start: i64 = @intCast(k * 64);
        part.* = y.slice(3, .{ .start = start, .end = start + 64 });
    }
    const even = m[0].add(m[1]).add(m[2]);
    const odd = m[1].sub(m[2]).sub(m[3]);
    return Tensor.stack(&.{ even, odd }, 2, .phase).reshape(.{ 1, 2 * y.dim(1), y.dim(2), 64 });
}

// 270 paires de lignes en 18 bandes complètes. V et M totalisent
// 2 × 15 × 960 × 256 × 2 octets, soit 14,0625 Mio par bande.
const strip_pairs: i64 = 15;
const StripLoop = struct {
    image: Tensor,
    filter: Tensor,
    bias: Tensor,
    pub const State = struct { first: Tensor, output: Tensor };

    pub fn cond(_: @This(), state: State) Tensor {
        return state.first.cmp(.LT, .scalar(shape[1], .i32));
    }
    pub fn body(self: @This(), state: State) State {
        const first = Tensor.arange(.{ .end = strip_pairs }, .i32).scale(2).add(state.first);
        const image = self.image.withTags(.{ .n, .h, .w, .c });
        var rows: [4]Tensor = undefined;
        for (&rows, 0..) |*row, k| {
            const offset: i64 = @intCast(k);
            const indices = first.addConstant(offset - 1);
            const valid = indices.cmp(.GE, .scalar(0, .i32)).logical(.AND, indices.cmp(.LT, .scalar(shape[1], .i32)));
            const indices_in = indices.clamp(.scalar(0, .i32), .scalar(shape[1] - 1, .i32)).withTags(.{.row});
            const data = image.gather(.{ .h = indices_in }, .{ .indices_are_sorted = true });
            row.* = valid.broadcast(data.shape(), &.{1}).select(data, .scalar(0, .f16));
        }
        const v = transformRows(rows);
        const pair_output = convolve(v, self.filter, 0, 4);
        const output_rows = finish(reconstruct(pair_output), self.bias);
        return .{
            .first = state.first.addConstant(2 * strip_pairs),
            .output = state.output.dynamicUpdateSlice1d(output_rows, 1, state.first),
        };
    }
};

fn runStrips(image: Tensor, weight: Tensor, bias: Tensor) Tensor {
    comptime {
        if (@rem(shape[1], 2 * strip_pairs) != 0 or 2 * strip_pairs * shape[2] * 4 * shape[3] * @sizeOf(f16) > 16 * 1024 * 1024) @compileError("taille de bande SPAN incompatible");
    }
    // Les captures sont invariantes. Le seul grand tampon modifié par le corps
    // est sa sortie. dynamic_update_slice autorise XLA à la mettre à jour sur place.
    return zml.ops.@"while"(StripLoop, .{ .image = image, .filter = transformFilter(weight), .bias = bias }, .{ .first = .scalar(0, .i32), .output = Tensor.zeroes(image.shape()) }).output;
}
