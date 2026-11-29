//! Épilogue du bloc SPAN. La somme latérale de chaque bande arrive au GEMM
//! comme élément d’état de boucle. Le résidu reste dans sa carte NHWC.
const std = @import("std");
const zml = @import("zml/core");
const Tensor = zml.Tensor;

const rows: i64 = 90;

const Pipe = struct {
    r: Tensor,
    skip: Tensor,
    weights: Tensor,
    bias: Tensor,
    band: i64,
    indexed: bool,

    pub const State = struct { offset: Tensor, sum: Tensor, output: Tensor };

    fn partial(self: Pipe, x: Tensor, offset: Tensor) Tensor {
        return x.slice(0, .dyn(offset, self.band));
    }

    fn side(self: Pipe, offset: Tensor) Tensor {
        return self.partial(self.r, offset).add(self.partial(self.skip, offset));
    }

    pub fn cond(self: Pipe, s: State) Tensor {
        const limit = if (self.indexed) @divExact(self.r.dim(0), self.band) else self.r.dim(0);
        return s.offset.cmp(.LT, .scalar(limit, .i32));
    }

    pub fn body(self: Pipe, s: State) State {
        const compiler = zml.Compiler.current();
        compiler.pushLocation(@src(), "block_1/att_conv/porte_et_somme");
        defer compiler.popLocation();
        const row = if (self.indexed) s.offset.mul(.scalar(self.band, .i32)) else s.offset;
        const band = self.partial(self.r, row);
        const dot = band.dotGeneral(self.weights, &.{.{ 1, 1 }}, &.{});
        const tanh = dot.add(self.bias.broadcast(dot.shape(), &.{1})).tanh();
        const after = row.addConstant(self.band);
        const gated = tanh.mul(s.sum);
        const update = if (self.indexed) gated.reshape(.{ 1, self.band, gated.dim(1) }) else gated;
        return .{
            .offset = if (self.indexed) s.offset.addConstant(1) else after,
            .output = s.output.dynamicUpdateSlice1d(update, 0, s.offset),
            // La dernière tranche est bornée par dynamic_slice. Son coût éventuel
            // apparaît dans les thunks et la mesure du bloc entier.
            .sum = self.side(after),
        };
    }
};

pub fn run(skip: Tensor, r: Tensor, weights: Tensor, bias: Tensor, indexed: bool) Tensor {
    const h = r.dim(1);
    const w = r.dim(2);
    const c = r.dim(3);
    std.debug.assert(r.dim(0) == 1 and h > rows and @rem(h, rows) == 0);
    const pipe: Pipe = .{
        .r = r.reshape(.{ h * w, c }),
        .skip = skip.reshape(.{ h * w, c }),
        .weights = weights.reshape(.{ c, c }),
        .bias = bias,
        .band = rows * w,
        .indexed = indexed,
    };
    const zero: Tensor = .scalar(0, .i32);
    // Le premier axe et l’indice unitaire rendent la couverture des bandes
    // explicite pour DusAccumulatorZeroInitElimination.
    const output_shape = if (indexed) pipe.r.reshape(.{ @divExact(h, rows), pipe.band, c }).shape() else pipe.r.shape();
    const state = zml.ops.@"while"(Pipe, pipe, .{
        .offset = zero,
        .sum = pipe.side(zero),
        .output = Tensor.zeroes(output_shape),
    });
    return state.output.reshape(r.shape());
}
