//! Appariement de GMFlow au huitième. Les constantes sont extraites de la paire ONNX.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

pub const shape = [4]i64{ 1, 128, 36, 60 };
const tokens = shape[2] * shape[3];
pub const flow_bytes = 2 * 2 * tokens * @sizeOf(f32);
pub const package_bytes = (1 + 2 * 2 * tokens + 2 * 2 * tokens) * @sizeOf(f16);

const global = @import("gmflow_global.zig");

pub const Variant = enum { stacked, split, online };
pub const Match = struct {
    package: []const u8,
    variant: Variant,

    pub fn trace(self: Match, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        if (self.package.len != package_bytes) return error.InvalidMatchConstants;
        const loc = compiler.unknown_location;
        var features: [2]Tensor = undefined;
        for (&features, 0..) |*feature, index| {
            feature.* = Tensor.init(@as([]const i64, &shape), .f32);
            _ = scope.block.addArgument(mlir.Type.rankedTensor(feature.dims(), compiler.mlirType(.f32)), loc);
            scope.registerTensorAsBlockArgument(feature.id, index);
        }
        compiler.pushLocation(@src(), "/flownet/MatMul");
        const q = features[0].reshape(.{ 1, 128, tokens }).transpose(.{ 0, 2, 1 });
        const k = features[1].reshape(.{ 1, 128, tokens });
        compiler.popLocation();

        const grid_start = 2 + 2 * tokens * 2 * @sizeOf(f16);
        const scale = Tensor.constantTensor(.scalar(.f16), self.package[0..2]).convert(.f32);
        const coords = Tensor.constantTensor(.init(.{ 2, tokens, 2 }, .f16), self.package[2..grid_start]).convert(.f32);
        const origin = Tensor.constantTensor(.init(.{ 2, 2, 36, 60 }, .f16), self.package[grid_start..]).convert(.f32);
        compiler.pushLocation(@src(), "/flownet/Softmax");
        const positions = if (self.variant == .online) try global.streamed(q, k, scale, coords) else result: {
            compiler.pushLocation(@src(), "/flownet/MatMul");
            const scores = q.dotGeneral(k, &.{.{ 2, 1 }}, &.{.{ 0, 0 }}).div(scale);
            compiler.popLocation();
            const reverse = scores.transpose(.{ 0, 2, 1 });
            if (self.variant == .split) {
                const ab = global.project(scores, coords.slice(0, .{ .end = 1 }));
                const ba = global.project(reverse, coords.slice(0, .{ .start = 1, .end = 2 }));
                break :result Tensor.concatenate(&.{ ab, ba }, 0);
            }
            break :result global.project(Tensor.concatenate(&.{ scores, reverse }, 0), coords);
        };
        compiler.popLocation();
        compiler.pushLocation(@src(), "/flownet/Sub_2");
        const flow = positions.reshape(.{ 2, 36, 60, 2 }).transpose(.{ 0, 3, 1, 2 }).sub(origin);
        compiler.popLocation();
        _ = func.return_(compiler.mlir_ctx, flow.value(), loc).appendTo(scope.block);
    }
};
