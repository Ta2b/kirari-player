//! Première self-attention décalée de GMFlow au quart, avec les poids du lecteur.
//! Chaque projection travaille ligne par ligne et partage la même entrée.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const tracer = @import("trace.zig");

const Tensor = zml.Tensor;
const batch = 4;
const h = 72;
const w = 120;
const c = 128;
const splits = 8;
const wh = 9;
const ww = 15;
const windows = splits * splits;
const tokens = wh * ww;

fn windowOrder(x: Tensor) Tensor {
    const shifted = x.reshape(.{ batch, h, w, c }).rollRight1d(1, -4).rollRight1d(2, -7);
    return shifted.reshape(.{ batch, splits, wh, splits, ww, c })
        .transpose(.{ 0, 1, 3, 2, 4, 5 }).reshape(.{ batch, h * w, c });
}

fn rasterOrder(x: Tensor) Tensor {
    return x.reshape(.{ batch, splits, splits, wh, ww, c })
        .transpose(.{ 0, 1, 3, 2, 4, 5 }).reshape(.{ batch, h, w, c })
        .rollRight1d(1, 4).rollRight1d(2, 7).reshape(.{ batch, h * w, c });
}

const Model = struct {
    reorder_input: bool,
    weights: [3][]const u8,
    mask: []const u8,

    pub fn trace(self: Model, compiler: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const input = Tensor.init(.{ batch, h * w, c, 2 }, .f16);
        _ = scope.block.addArgument(mlir.Type.rankedTensor(input.dims(), compiler.mlirType(.f16)), compiler.unknown_location);
        scope.registerTensorAsBlockArgument(input.id, 0);
        // Le banc transporte chaque FP32 sur deux mots de 16 bits sans arrondi.
        const x = input.bitCast(.f32);
        compiler.pushLocation(@src(), "/flownet/transformer/layers.1/self_attn_1");
        defer compiler.popLocation();
        const source = if (self.reorder_input) windowOrder(x) else x;
        var qkv: [3]Tensor = undefined;
        for (&qkv, self.weights) |*dest, data| {
            const kernel = Tensor.constantTensor(.init(.{ c, c }, .f16), data).convert(.f32)
                .broadcast(.init(.{ batch, c, c }, .f32), &.{ 1, 2 });
            const projected = source.dotGeneral(kernel, &.{.{ 2, 1 }}, &.{.{ 0, 0 }});
            const ordered = if (self.reorder_input) projected else windowOrder(projected);
            dest.* = ordered.reshape(.{ batch * windows, tokens, c });
        }
        const q, const k, const v = qkv;
        const scores = q.dotGeneral(k, &.{.{ 2, 2 }}, &.{.{ 0, 0 }}).div(.scalar(11.3125, .f32));
        const mask = Tensor.constantTensor(.init(.{ batch * windows, tokens, tokens }, .f16), self.mask).convert(.f32);
        const biased = scores.add(mask);
        const exp = biased.sub(biased.max(2)).exp();
        const prob = exp.div(exp.sum(2));
        const y = rasterOrder(prob.dotGeneral(v, &.{.{ 2, 1 }}, &.{.{ 0, 0 }}));
        _ = func.return_(compiler.mlir_ctx, y.bitCast(.f16).value(), compiler.unknown_location).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    if (args.len != 2) return error.ExpectedDirectory;
    var model = Model{ .reorder_input = false, .weights = undefined, .mask = undefined };
    for (&model.weights, [_][]const u8{ "q.f16", "k.f16", "v.f16" }) |*weight, name| {
        const file = try std.fs.path.join(alloc, &.{ args[1], name });
        weight.* = try std.Io.Dir.cwd().readFileAlloc(init.io, file, alloc, .limited(c * c * 2 + 1));
        if (weight.*.len != c * c * 2) return error.InvalidWeights;
    }
    const mask_path = try std.fs.path.join(alloc, &.{ args[1], "masque.f16" });
    const mask = try std.Io.Dir.cwd().readFileAlloc(init.io, mask_path, alloc, .limited(windows * tokens * tokens * 2 + 1));
    if (mask.len != windows * tokens * tokens * 2) return error.InvalidMask;
    // La sonde fixe le masque numérique de l’ONNX, répété sur le lot dans les deux bras.
    // Le réseau complet à 1 152 lignes laisse la répétition au compilateur PJRT.
    const full_mask = try alloc.alloc(u8, batch * mask.len);
    for (0..batch) |i| @memcpy(full_mask[i * mask.len ..][0..mask.len], mask);
    model.mask = full_mask;
    for ([_][]const u8{ "direct", "partage" }, 0..) |name, i| {
        model.reorder_input = i == 1;
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}.mlir", .{ args[1], name });
        try tracer.write(init, path, name, model);
    }
}
