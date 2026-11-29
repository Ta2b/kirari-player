//! Une C1 du mode Performance E4M3, jusqu'à la première ReLU FP16.
//! Les entrées non quantifiées et les mêmes sorties rendent compte des conversions.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const hlo = @import("mlir/dialects/stablehlo");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

const ch = 48;
const taps = ch * 3 * 3 * ch;
const image = [4]i64{ 1, 540, 960, ch };
const filter = [4]i64{ ch, 3, 3, ch };
const bytes = 4 + 8 * ch + 3 * taps;

const C1 = struct {
    data: []const u8,
    native: bool,

    fn convolution(compiler: *zml.Compiler, x: Tensor, w: Tensor, out: zml.DataType) Tensor {
        // La méthode Tensor.conv2d rend le dtype de l'entrée. Le binding officiel
        // StableHLO permet de demander un résultat FP32 aux tenseurs E4M3.
        const loc = compiler.unknown_location;
        const op = hlo.convolution(compiler.mlir_ctx, x.value(), w.value(), mlir.Type.rankedTensor(&image, compiler.mlirType(out)), .{
            .window_strides = &.{ 1, 1 },
            .pad_value = &.{ 1, 1, 1, 1 },
            .pad_shape = &.{ 2, 2 },
            .lhs_dilation = &.{ 1, 1 },
            .rhs_dilation = &.{ 1, 1 },
            .window_reversal = &.{ false, false },
            .input_batch_dimension = 0,
            .input_feature_dimension = 3,
            .input_spatial_dimensions = &.{ 1, 2 },
            .kernel_output_feature_dimension = 0,
            .kernel_input_feature_dimension = 3,
            .kernel_spatial_dimensions = &.{ 1, 2 },
            .output_batch_dimension = 0,
            .output_feature_dimension = 3,
            .output_spatial_dimensions = &.{ 1, 2 },
            .feature_group_count = 1,
            .batch_group_count = 1,
            .precision_config = &.{ .DEFAULT, .DEFAULT },
        }, loc).appendTo(compiler.currentScope().block);
        return Tensor.fromMlirValue(op.result(0));
    }

    pub fn trace(self: C1, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const x = Tensor.init(@as([]const i64, &image), .f16);
        const loc = compiler.unknown_location;
        _ = scope.block.addArgument(mlir.Type.rankedTensor(&image, compiler.mlirType(.f16)), loc);
        scope.registerTensorAsBlockArgument(x.id, 0);
        const scale = Tensor.constantTensor(.scalar(.f32), self.data[0..4]);
        const wc = 4 + 4 * ch;
        const bc = wc + 4 * ch;
        const alpha = Tensor.constantTensor(.init(.{ch}, .f32), self.data[4..wc]);
        const bias = Tensor.constantTensor(.init(.{ch}, .f32), self.data[wc..bc]);
        const q = x.convert(.f32).div(scale).clamp(.scalar(-448, .f32), .scalar(448, .f32)).convert(.f8e4m3fn);
        const result = if (self.native) blk: {
            const w = Tensor.constantTensor(.init(@as([]const i64, &filter), .f8e4m3fn), self.data[bc .. bc + taps]);
            // OperandUpcaster élargit la contraction à FP32. Ce littéral doit rester
            // E4M3 jusqu'à F8GraphConv ; sinon ConstantFolding le réécrit en FP32.
            const acc = convolution(compiler, q, w.optimizationBarrier(), .f32);
            const y = acc.mul(alpha.broadcast(acc.shape(), &.{3})).add(bias.broadcast(acc.shape(), &.{3}));
            break :blk y.maximum(.scalar(0, .f32)).convert(.f16);
        } else blk: {
            const w = Tensor.constantTensor(.init(@as([]const i64, &filter), .f16), self.data[bc + taps ..]);
            const restored = q.convert(.f32).mul(scale).convert(.f16);
            const acc = convolution(compiler, restored, w, .f16);
            const y = acc.add(bias.convert(.f16).broadcast(acc.shape(), &.{3}));
            break :blk y.maximum(.scalar(0, .f16));
        };
        _ = func.return_(compiler.mlir_ctx, result.value(), loc).appendTo(scope.block);
    }
};
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedPackageAndFolder;
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(bytes + 1));
    if (data.len != bytes) return error.InvalidConstants;
    for ([_][]const u8{ "qdq", "fp8" }, 0..) |name, i| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}.mlir", .{ args[2], name });
        try @import("trace.zig").write(init, path, name, C1{ .data = data, .native = i == 1 });
    }
}
