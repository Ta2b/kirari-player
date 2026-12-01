//! Bandes denses des trois blocs successifs. Chaque filtre 3×3 garde ses deux
//! dernières lignes. Le raccourci résiduel conserve le décalage des trois filtres.
const std = @import("std");
const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Kernels = @import("block_chain.zig").Kernels;
const rows: i64 = 45;
const delay: i64 = 9;
const Edge = enum { top, interior, bottom };

const History = struct { conv: [3]Tensor, skip: Tensor };
const Band = struct { value: Tensor, last: [3]History };

fn tail(x: Tensor, n: i64) Tensor {
    return x.slice(1, .{ .start = x.dim(1) - n, .end = x.dim(1) });
}

fn evaluate(blocks: [3]Kernels, input: Tensor, previous: ?[3]History, comptime edge: Edge) Band {
    var x = input;
    var last: [3]History = undefined;
    for (blocks, 0..) |block, i| {
        const skip = x;
        last[i].skip = tail(x, 3);
        for (block.conv, 0..) |kernel, j| {
            last[i].conv[j] = tail(x, 2);
            const joined = if (edge == .top) x else Tensor.concatenate(&.{ previous.?[i].conv[j], x }, 1);
            x = kernel.apply(joined, .{ @intFromBool(edge == .top), @intFromBool(edge == .bottom) }, ([_][]const u8{ "c1_r.eval_conv", "c2_r.eval_conv", "c3_r.eval_conv" })[j]);
            if (j != 2) x = x.relu();
        }
        const aligned = if (edge == .top) skip else Tensor.concatenate(&.{ previous.?[i].skip, skip }, 1);
        const gate = block.gate.apply(x, .{ 0, 0 }, "att_conv").tanh();
        x = aligned.slice(1, .{ .end = x.dim(1) }).add(x).mul(gate);
    }
    return .{ .value = x, .last = last };
}

const Interior = struct {
    image: Tensor,
    blocks: [3]Kernels,
    pub const State = struct { first: Tensor, output: Tensor, last: [3]History };

    pub fn cond(self: Interior, s: State) Tensor {
        return s.first.cmp(.LT, .scalar(self.image.dim(1) - rows, .i32));
    }

    pub fn body(self: Interior, s: State) State {
        const input = self.image.slice(1, .dyn(s.first.addConstant(delay), rows));
        const band = evaluate(self.blocks, input, s.last, .interior);
        return .{ .first = s.first.addConstant(rows), .output = s.output.dynamicUpdateSlice1d(band.value, 1, s.first), .last = band.last };
    }
};

pub fn run(image: Tensor, blocks: [3]Kernels) Tensor {
    const height = image.dim(1);
    std.debug.assert(height >= 3 * rows and @rem(height, rows) == 0);
    // Au bord supérieur, chaque convolution ajoute elle-même son zéro et
    // retranche une ligne. Au bord inférieur elle en restitue une.
    const top = evaluate(blocks, image.slice(1, .{ .end = rows + delay }), null, .top);
    const body = zml.ops.@"while"(Interior, .{ .image = image, .blocks = blocks }, .{
        .first = .scalar(rows, .i32),
        .output = Tensor.zeroes(image.shape()).dynamicUpdateSlice1d(top.value, 1, .scalar(0, .i32)),
        .last = top.last,
    });
    const bottom = evaluate(blocks, image.slice(1, .{ .start = height - rows + delay }), body.last, .bottom);
    return body.output.dynamicUpdateSlice1d(bottom.value, 1, .scalar(height - rows, .i32));
}
