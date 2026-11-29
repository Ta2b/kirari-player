//! Préparation des 28 canaux avant la première convolution du D4 de RIFE 4.25 lite.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const sampling = @import("motion_sampling.zig");
const Tensor = zml.Tensor;

const h = 768;
const w = 1280;

fn argument(c: *zml.Compiler, scope: *zml.Compiler.Scope, dims: []const i64, type_: zml.DataType, i: usize) Tensor {
    const x = Tensor.init(dims, type_);
    _ = scope.block.addArgument(mlir.Type.rankedTensor(dims, c.mlirType(type_)), c.unknown_location);
    scope.registerTensorAsBlockArgument(x.id, i);
    return x;
}

const D4 = struct {
    pub fn trace(_: D4, c: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const image = argument(c, scope, &.{ 2, 7, h, w }, .f32, 0);
        const grid = argument(c, scope, &.{ 2, h, w, 2 }, .f32, 1);
        const time = argument(c, scope, &.{ 1, 1, h, w }, .f16, 2);
        const attributes = argument(c, scope, &.{ 1, 9, h, w }, .f16, 3);
        const flow = argument(c, scope, &.{ 1, 4, h, w }, .f16, 4);

        const pack = try sampling.rife425LiteD4(image, grid, time, attributes, flow);
        _ = func.return_(c.mlir_ctx, pack.value(), c.unknown_location).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedOutputPath;
    try @import("trace.zig").write(init, args[1], "centresD4", D4{});
}
