//! Bloc 1 du SPAN Balanced sur la grille NHWC du lecteur, entier ou par bandes horizontales.
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const layer = @import("layer.zig");
const Tensor = zml.Tensor;
const height = layer.shape[1];
const rows: i64 = 90;
const halo: i64 = 3; // Trois convolutions 3×3 de pas 1.

pub const Variant = enum { direct, strips, flat_gate, gate_pipeline, gate_indexed };

const Parameters = struct {
    weight: []const u8,
    bias: []const u8,

    fn take(data: *[]const u8, side: usize) !Parameters {
        const weight_size = 64 * side * side * 64 * @sizeOf(f16);
        const total = weight_size + 64 * @sizeOf(f32);
        if (data.len < total) return error.TruncatedWeights;
        const result: Parameters = .{ .weight = data.*[0..weight_size], .bias = data.*[weight_size..total] };
        data.* = data.*[total..];
        return result;
    }

    pub fn affine(self: Parameters, side: i64) Affine {
        return .{
            .weight = Tensor.constantTensor(.init(.{ 64, side, side, 64 }, .f16), self.weight),
            .bias = Tensor.constantTensor(.init(.{64}, .f32), self.bias).convert(.f16),
        };
    }
};

pub const Block = struct {
    conv: [3]Parameters,
    gate: Parameters,
    variant: Variant = .direct,

    pub fn fromPackage(package: []const u8) !Block {
        var body = try bodyWeights(package);
        return read(&body);
    }

    pub fn bodyWeights(package: []const u8) ![]const u8 {
        // Le même lecteur vérifie l’en-tête et le CRC, et situe exactement c1.
        const first = try layer.Layer.fromPackage(package);
        return package[@intFromPtr(first.weight.ptr) - @intFromPtr(package.ptr) ..];
    }

    pub fn read(data: *[]const u8) !Block {
        const first = try Parameters.take(data, 3);
        const second = try Parameters.take(data, 3);
        const third = try Parameters.take(data, 3);
        return .{ .conv = .{ first, second, third }, .gate = try Parameters.take(data, 1) };
    }

    pub fn trace(self: Block, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const image = Tensor.init(@as([]const i64, &layer.shape), .f16);
        const loc = compiler.unknown_location;
        _ = scope.block.addArgument(mlir.Type.rankedTensor(image.dims(), compiler.mlirType(.f16)), loc);
        scope.registerTensorAsBlockArgument(image.id, 0);
        const ops: Operations = .{
            .conv = .{ self.conv[0].affine(3), self.conv[1].affine(3), self.conv[2].affine(3) },
            .gate = self.gate.affine(1),
            .variant = self.variant,
        };
        const out = switch (self.variant) {
            .direct, .flat_gate, .gate_pipeline, .gate_indexed => ops.run(image, image, .{ 1, 1 }),
            .strips => strips(ops, image),
        };
        _ = func.return_(compiler.mlir_ctx, out.value(), loc).appendTo(scope.block);
    }
};

pub const Affine = struct {
    weight: Tensor,
    bias: Tensor,

    pub fn apply(self: Affine, x: Tensor, vertical: [2]i64, name: []const u8) Tensor {
        const compiler = zml.Compiler.current();
        compiler.pushLocation(@src(), name);
        defer compiler.popLocation();
        const p = @divFloor(self.weight.dim(1), 2);
        const y = x.conv2d(self.weight, .{
            .padding = &.{ vertical[0], vertical[1], p, p },
            .input_feature_dimension = 3,
            .input_spatial_dimensions = &.{ 1, 2 },
            .kernel_input_feature_dimension = 3,
            .kernel_spatial_dimensions = &.{ 1, 2 },
            .output_feature_dimension = 3,
            .output_spatial_dimensions = &.{ 1, 2 },
        });
        return y.add(self.bias.broadcast(y.shape(), &.{3}));
    }
};

const Operations = struct {
    conv: [3]Affine,
    gate: Affine,
    variant: Variant,

    fn run(self: Operations, tile: Tensor, skip: Tensor, vertical: [2]i64) Tensor {
        const first = self.conv[0].apply(tile, vertical, "block_1/c1_r.eval_conv").relu();
        const second = self.conv[1].apply(first, vertical, "block_1/c2_r.eval_conv").relu();
        const residual = self.conv[2].apply(second, vertical, "block_1/c3_r.eval_conv");
        if (self.variant == .gate_pipeline or self.variant == .gate_indexed) {
            return @import("gate_pipeline.zig").run(skip, residual, self.gate.weight, self.gate.bias, self.variant == .gate_indexed);
        }
        if (self.variant == .flat_gate) {
            const compiler = zml.Compiler.current();
            compiler.pushLocation(@src(), "block_1/att_conv/porte_2d");
            defer compiler.popLocation();
            const flat = residual.reshape(.{ residual.dim(1) * residual.dim(2), 64 });
            const dot = flat.dotGeneral(self.gate.weight.reshape(.{ 64, 64 }), &.{.{ 1, 1 }}, &.{});
            const gate = dot.add(self.gate.bias.broadcast(dot.shape(), &.{1})).tanh();
            return skip.reshape(flat.shape()).add(flat).mul(gate).reshape(residual.shape());
        }
        const gate = self.gate.apply(residual, .{ 0, 0 }, "block_1/att_conv").tanh();
        return skip.add(residual).mul(gate);
    }
};

const Interior = struct {
    ops: Operations,
    image: Tensor,
    pub const State = struct { first: Tensor, output: Tensor };

    pub fn cond(_: @This(), s: State) Tensor {
        return s.first.cmp(.LT, .scalar(height - rows, .i32));
    }

    pub fn body(self: @This(), s: State) State {
        // Le halo se contracte à chaque étape : 96 → 94 → 92 → 90 lignes.
        const tile = self.image.slice(1, .dyn(s.first.addConstant(-halo), rows + 2 * halo));
        const skip = tile.slice(1, .{ .start = halo, .end = halo + rows });
        const result = self.ops.run(tile, skip, .{ 0, 0 });
        return .{ .first = s.first.addConstant(rows), .output = s.output.dynamicUpdateSlice1d(result, 1, s.first) };
    }
};

fn strips(ops: Operations, image: Tensor) Tensor {
    comptime {
        if (@rem(height, rows) != 0 or height < 3 * rows) @compileError("hauteur de bande SPAN incompatible");
    }
    // Au bord supérieur et inférieur, chaque convolution ajoute elle-même son zéro.
    // Étendre une seule fois l'entrée ferait entrer les biais des halos dans l'image.
    const top = image.slice(1, .{ .end = rows + halo });
    const first = ops.run(top, top.slice(1, .{ .end = rows }), .{ 1, 0 });
    const start = Tensor.zeroes(image.shape()).dynamicUpdateSlice1d(first, 1, .scalar(0, .i32));
    const middle = zml.ops.@"while"(Interior, .{ .ops = ops, .image = image }, .{ .first = .scalar(rows, .i32), .output = start });
    const bottom = image.slice(1, .{ .start = height - rows - halo, .end = height });
    const last = ops.run(bottom, bottom.slice(1, .{ .start = halo, .end = halo + rows }), .{ 0, 1 });
    return middle.output.dynamicUpdateSlice1d(last, 1, .scalar(height - rows, .i32));
}
