//! Blocs Balanced réels 2..4. Le corps transporte le résidu et la somme FP16
//! d’un bloc au suivant, sans remise à zéro ni réassemblage des activations.
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const block = @import("block.zig");
const layer = @import("layer.zig");
const Tensor = zml.Tensor;
const Affine = block.Affine;

pub const Variant = enum { direct, chain_loop, chain_sum, stream_rows };

pub const Kernels = struct {
    conv: [3]Affine,
    gate: Affine,

    fn init(src: block.Block) Kernels {
        return .{ .conv = .{ src.conv[0].affine(3), src.conv[1].affine(3), src.conv[2].affine(3) }, .gate = src.gate.affine(1) };
    }

    fn residual(self: Kernels, x: Tensor) Tensor {
        const first = self.conv[0].apply(x, .{ 1, 1 }, "c1_r.eval_conv").relu();
        const second = self.conv[1].apply(first, .{ 1, 1 }, "c2_r.eval_conv").relu();
        return self.conv[2].apply(second, .{ 1, 1 }, "c3_r.eval_conv");
    }

    fn combine(l: Kernels, r: Kernels) Kernels {
        var result: Kernels = undefined;
        for (0..3) |c| result.conv[c] = stack(l.conv[c], r.conv[c]);
        result.gate = stack(l.gate, r.gate);
        return result;
    }

    fn at(self: Kernels, i: Tensor) Kernels {
        var result: Kernels = undefined;
        for (0..3) |c| result.conv[c] = get(self.conv[c], i);
        result.gate = get(self.gate, i);
        return result;
    }
};

fn stack(l: Affine, r: Affine) Affine {
    return .{ .weight = Tensor.stack(&.{ l.weight, r.weight }, 0, ._), .bias = Tensor.stack(&.{ l.bias, r.bias }, 0, ._) };
}

fn get(k: Affine, i: Tensor) Affine {
    return .{ .weight = k.weight.slice(0, .dyn(i, 1)).squeeze(0), .bias = k.bias.slice(0, .dyn(i, 1)).squeeze(0) };
}

fn gated(r: Tensor, sum: Tensor, kernel: Affine) Tensor {
    const compiler = zml.Compiler.current();
    compiler.pushLocation(@src(), "att_conv/somme_du_bloc");
    defer compiler.popLocation();
    const channels = r.dim(3);
    const x = r.reshape(.{ r.dim(1) * r.dim(2), channels });
    const y = x.dotGeneral(kernel.weight.reshape(.{ channels, channels }), &.{.{ 1, 1 }}, &.{});
    return y.add(kernel.bias.broadcast(y.shape(), &.{1})).tanh().mul(sum.reshape(x.shape())).reshape(r.shape());
}

const Pipe = struct {
    next: Kernels,
    recover: bool,
    pub const State = struct { i: Tensor, signal: Tensor, sum: Tensor, gate: Affine };

    fn gatedState(self: Pipe, s: State) Tensor {
        // La variante expérimentale transporte x et la somme FP16. La différence
        // s−x peut différer du r originel d’un arrondi ; le dense reste le témoin.
        const r = if (self.recover) s.sum.sub(s.signal) else s.signal;
        return gated(r, s.sum, s.gate);
    }

    pub fn cond(_: Pipe, s: State) Tensor {
        return s.i.cmp(.LT, .scalar(2, .i32));
    }

    pub fn body(self: Pipe, s: State) State {
        const x = self.gatedState(s);
        const next = self.next.at(s.i);
        const r = next.residual(x);
        return .{ .i = s.i.addConstant(1), .signal = if (self.recover) x else r, .sum = x.add(r), .gate = next.gate };
    }
};

pub const Chain = struct {
    blocks: [3]block.Block,
    variant: Variant = .direct,

    pub fn fromPackage(package: []const u8) !Chain {
        var bytes = try block.Block.bodyWeights(package);
        _ = try block.Block.read(&bytes); // La vraie entrée de ce fragment provient du bloc 1.
        var blocks: [3]block.Block = undefined;
        for (&blocks) |*item| item.* = try block.Block.read(&bytes);
        return .{ .blocks = blocks };
    }

    pub fn trace(self: Chain, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const input = Tensor.init(@as([]const i64, &layer.shape), .f16);
        _ = scope.block.addArgument(mlir.Type.rankedTensor(input.dims(), compiler.mlirType(.f16)), compiler.unknown_location);
        scope.registerTensorAsBlockArgument(input.id, 0);
        var kernels: [3]Kernels = undefined;
        for (self.blocks, &kernels) |b, *k| k.* = Kernels.init(b);
        const x = switch (self.variant) {
            .stream_rows => @import("stream_rows.zig").run(input, kernels),
            .direct => out: {
                var x = input;
                for (kernels) |k| {
                    const r = k.residual(x);
                    // Même projection 1×1 cuDNN que le réseau dense du lecteur.
                    x = x.add(r).mul(k.gate.apply(r, .{ 0, 0 }, "att_conv").tanh());
                }
                break :out x;
            },
            .chain_loop, .chain_sum => out: {
                const r = kernels[0].residual(input);
                const pipe: Pipe = .{ .next = Kernels.combine(kernels[1], kernels[2]), .recover = self.variant == .chain_sum };
                const state = zml.ops.@"while"(Pipe, pipe, .{
                    .i = .scalar(0, .i32),
                    .signal = if (pipe.recover) input else r,
                    .sum = input.add(r),
                    .gate = kernels[0].gate,
                });
                break :out pipe.gatedState(state);
            },
        };
        _ = func.return_(compiler.mlir_ctx, x.value(), compiler.unknown_location).appendTo(scope.block);
    }
};
