//! Convolution 3×3 NHWC exacte aux neuf origines modulo trois, avec accumulation
//! FP16 explicite. La boucle limite à 90 lignes le volume d’une phase matérialisée.
const std = @import("std");
const zml = @import("zml/core");
const stablehlo = @import("mlir/dialects/stablehlo");
const Tensor = zml.Tensor;
const h: i64 = 540;
const w: i64 = 960;
const c: i64 = 64;
const rows: i64 = 90;
const samples: i64 = @divExact(rows * w, 9);
const phases: i64 = @divExact(h, rows) * 9;

const Pass = struct {
    padded: Tensor,
    filter: Tensor,
    bias: Tensor,
    pub const State = struct { i: Tensor, out: Tensor };

    pub fn cond(_: Pass, s: State) Tensor {
        return s.i.cmp(.LT, .scalar(phases, .i32));
    }

    pub fn body(self: Pass, s: State) State {
        const compiler = zml.Compiler.current();
        compiler.pushLocation(@src(), "c1_r.eval_conv/neuf_origines");
        defer compiler.popLocation();
        const band = s.i.div(.scalar(9, .i32));
        const phase = s.i.remainderConst(9);
        const y = band.scale(rows).add(phase.div(.scalar(3, .i32)));
        const x = phase.remainderConst(3);
        const patch = self.padded.slices(.{ 1, 2 }, &.{ .dyn(y, rows), .dyn(x, w) });
        // t,ky,u,kx,c → t,u,ky,kx,c ; les coefficients restent dans l’ordre OHWI.
        const tiles = patch.reshape(.{ @divExact(rows, 3), 3, @divExact(w, 3), 3, c });
        const a = tiles.transpose(.{ 0, 2, 1, 3, 4 }).reshape(.{ samples, 9 * c });
        const product = a.dotGeneral(self.filter, &.{.{ 1, 1 }}, &.{});
        const precision: stablehlo.DotPrecision = .{ .algorithm = .{ .accumulation = .f16 } };
        product.value().owner().setAttributeByName("algorithm", precision.algorithmAttr(compiler.mlir_ctx, compiler.mlirType(.f16)).?);
        const result = product.add(self.bias.broadcast(product.shape(), &.{1})).relu();
        return .{ .i = s.i.addConstant(1), .out = s.out.dynamicUpdateSlice1d(result.reshape(.{ 1, samples, c }), 0, s.i) };
    }
};

pub fn run(image: Tensor, weight: Tensor, bias: Tensor) Tensor {
    std.debug.assert(std.mem.eql(i64, image.dims(), &.{ 1, h, w, c }));
    const pad: Tensor.Pad = .{ .low = 1, .high = 1 };
    const padded = image.withTags(.{ .n, .h, .w, .c }).pad(0, .{ .h = pad, .w = pad });
    const ctx: Pass = .{ .padded = padded, .filter = weight.reshape(.{ c, 9 * c }), .bias = bias };
    const state = zml.ops.@"while"(Pass, ctx, .{ .i = .scalar(0, .i32), .out = Tensor.zeroes(.init(.{ phases, samples, c }, .f16)) });
    // bande, phase_y, phase_x, t, u, c → bande, t, phase_y, u, phase_x, c.
    return state.out.reshape(.{ @divExact(h, rows), 3, 3, @divExact(rows, 3), @divExact(w, 3), c }).transpose(.{ 0, 3, 1, 4, 2, 5 }).reshape(image.shape());
}
