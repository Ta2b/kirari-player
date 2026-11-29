//! Épilogue des 20 filtres utiles de la tête RIFE 4.22 lite après la convolution en quatre phases.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

fn arg(c: *zml.Compiler, scope: *zml.Compiler.Scope, dims: []const i64, i: usize) Tensor {
    const x = Tensor.init(dims, .f16);
    _ = scope.block.addArgument(mlir.Type.rankedTensor(dims, c.mlirType(.f16)), c.unknown_location);
    scope.registerTensorAsBlockArgument(x.id, i);
    return x;
}

const Head = struct {
    h: i64,
    w: i64,
    previous_flow_only: bool,

    fn pixels(self: Head, low: Tensor, bias: Tensor, first: i64, count: i64) Tensor {
        const shape = zml.Shape.init(.{ .n = 1, .c = count, .h = self.h, .w = self.w }, .i32);
        const yy = Tensor.arange(.{ .end = self.h }, .i32).broadcast(shape, &.{2});
        const xx = Tensor.arange(.{ .end = self.w }, .i32).broadcast(shape, &.{3});
        const cc = Tensor.arange(.{ .end = count }, .i32).addConstant(first).broadcast(shape, &.{1});
        // Deux CRD ×2. L'offset +1 du premier shuffle est le crop de la transposée ONNX.
        const channel = cc.scale(4).add(yy.remainderConst(2).scale(2)).add(xx.remainderConst(2));
        const hi_y = yy.divByConst(2).addConstant(1);
        const hi_x = xx.divByConst(2).addConstant(1);
        const phase = channel.scale(4).add(hi_y.remainderConst(2).scale(2)).add(hi_x.remainderConst(2));
        const pixel = hi_y.divByConst(2).scale(low.dim(3)).add(hi_x.divByConst(2));
        const table = low.transpose(.{ 0, 2, 3, 1 }).reshape(.{ .row = low.dim(2) * low.dim(3) * 80 });
        const delta = table.gather(.{ .row = pixel.scale(80).add(phase) }, .{});
        return delta.add(bias.withTags(.{.b}).gather(.{ .b = channel }, .{}));
    }

    // Le flot d'avant sert aussi aux warps en HWC4. Le Gather de ses composantes lit cette
    // disposition directement, au même site NCHW que le delta, avant le dernier arrondi FP16.
    fn basePlanes(self: Head, base: Tensor) Tensor {
        const shape = zml.Shape.init(.{ .n = 1, .c = 4, .h = self.h, .w = self.w }, .i32);
        const yy = Tensor.arange(.{ .end = self.h }, .i32).broadcast(shape, &.{2});
        const xx = Tensor.arange(.{ .end = self.w }, .i32).broadcast(shape, &.{3});
        const cc = Tensor.arange(.{ .end = 4 }, .i32).broadcast(shape, &.{1});
        const address = yy.scale(self.w).add(xx).scale(4).add(cc);
        return base.transpose(.{ 0, 2, 3, 1 }).reshape(.{ .pixel = self.h * self.w * 4 }).gather(.{ .pixel = address }, .{});
    }

    pub fn trace(self: Head, c: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        if (self.previous_flow_only) {
            const base = arg(c, scope, &.{ 1, 4, self.h, self.w }, 0);
            _ = func.returns(c.mlir_ctx, &.{self.basePlanes(base).value()}, c.unknown_location).appendTo(scope.block);
            return;
        }
        const low = arg(c, scope, &.{ 1, 80, @divExact(self.h, 4) + 1, @divExact(self.w, 4) + 1 }, 0);
        const bias = arg(c, scope, &.{20}, 1);
        const base = arg(c, scope, &.{ 1, 4, self.h, self.w }, 2);
        const flow = self.basePlanes(base).add(self.pixels(low, bias, 0, 4));
        const mask = self.pixels(low, bias, 4, 1).sigmoid();
        _ = func.returns(c.mlir_ctx, &.{ flow.value(), mask.value() }, c.unknown_location).appendTo(scope.block);
    }
};
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4 and (args.len != 5 or !std.mem.eql(u8, args[4], "--flot-precedent"))) return error.ExpectedRowsColumnsOutput;
    const h = try std.fmt.parseInt(i64, args[1], 10);
    const w = try std.fmt.parseInt(i64, args[2], 10);
    if (h <= 0 or w <= 0 or h > 2160 or w > 3840 or @mod(h, 4) != 0 or @mod(w, 4) != 0) return error.InvalidShape;
    try @import("trace.zig").write(init, args[3], "kirari_rife422_head", Head{ .h = h, .w = w, .previous_flow_only = args.len == 5 });
}
