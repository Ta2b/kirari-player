//! Coupe de l'appariement local GMFlow du moteur de paire. Les tuiles
//! groupent 2×8 requêtes et leur fenêtre commune de 10×16 clés.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const tracer = @import("trace.zig");
const Tensor = zml.Tensor;

fn arg(c: *zml.Compiler, scope: *zml.Compiler.Scope, shape: [4]i64, index: usize) Tensor {
    const t = Tensor.init(@as([]const i64, &shape), .f16);
    _ = scope.block.addArgument(mlir.Type.rankedTensor(t.dims(), c.mlirType(.f16)), c.unknown_location);
    scope.registerTensorAsBlockArgument(t.id, index);
    return t.convert(.f32);
}

fn offsets(comptime count: usize, comptime width: i64, comptime origin: i64, comptime y: bool) Tensor {
    const values = comptime blk: {
        var items: [count]f32 = undefined;
        for (&items, 0..) |*item, i| {
            const j: i64 = @intCast(i);
            item.* = @floatFromInt((if (y) @divTrunc(j, width) else @mod(j, width)) - origin);
        }
        break :blk items;
    };
    return Tensor.constantTensor(.init(.{count}, .f32), std.mem.asBytes(&values));
}

fn coord(shape: zml.Shape, dim: i64, stride: i64, sub: Tensor, subdim: i64) Tensor {
    const base = Tensor.arange(.{ .end = shape.dim(dim) }, .i32).scale(stride).convert(.f32);
    return base.broadcast(shape, &.{dim}).add(sub.broadcast(shape, &.{subdim}));
}

const Model = struct {
    h: i64,
    w: i64,
    tiled: bool,

    // Chaque clé dispose des coordonnées absolues qu'utilise le MatMul ONNX, y
    // compris aux bords. Réunir les coordonnées relatives avant la soustraction
    // changerait l'arrondi du flot.
    fn finish(self: Model, raw: Tensor, qx: Tensor, qy: Tensor, kx: Tensor, ky: Tensor, init: Tensor) Tensor {
        const zero = Tensor.scalar(0, .f32);
        const in_image = kx.cmp(.GE, zero).logical(.AND, ky.cmp(.GE, zero))
            .logical(.AND, kx.cmp(.LT, .scalar(self.w, .f32))).logical(.AND, ky.cmp(.LT, .scalar(self.h, .f32)));
        const masked = in_image.select(raw.div(.scalar(11.3125, .f32)), .scalar(-10000, .f32));
        const s = if (self.tiled) blk: {
            const member = kx.sub(qx).abs().cmp(.LE, .scalar(4, .f32))
                .logical(.AND, ky.sub(qy).abs().cmp(.LE, .scalar(4, .f32)));
            // Les 79 clés ajoutées pour le produit dense ne font pas partie du softmax ONNX.
            break :blk member.select(masked, .scalar(-std.math.inf(f32), .f32));
        } else masked;
        const last: i64 = @intCast(raw.rank() - 1);
        const e = s.sub(s.max(last)).exp();
        const p = e.div(e.sum(last));
        var xy: [2]Tensor = undefined;
        for (&xy, [2]Tensor{ kx, ky }, [2]Tensor{ qx, qy }) |*dst, keys, origin| {
            const absolute = p.mul(keys).sum(last);
            const center = origin.slice(last, .{ .start = 0, .end = 1 });
            var r = absolute.sub(center);
            if (self.tiled) {
                r = r.reshape(.{ 2, @divExact(self.h, 2), @divExact(self.w, 8), 2, 8 })
                    .transpose(.{ 0, 1, 3, 2, 4 });
            }
            dst.* = r.reshape(.{ 2, 1, self.h, self.w });
        }
        const residual = Tensor.concatenate(&xy, 1).convert(.f16).convert(.f32);
        return init.add(residual).convert(.f16);
    }

    fn forward(self: Model, q: Tensor, k: Tensor, init: Tensor) Tensor {
        const h = self.h;
        const w = self.w;
        if (!self.tiled) {
            const padded = k.withTags(.{ .n, .c, .h, .w }).pad(0, .{
                .h = Tensor.Pad{ .low = 4, .high = 4 },
                .w = Tensor.Pad{ .low = 4, .high = 4 },
            }).withTags(.{ .a, .b, .c, .d });
            const query = q.withTags(.{ .a, .b, .c, .d });
            var scores: [81]Tensor = undefined;
            for (&scores, 0..) |*s, j| {
                const iy: i64 = @intCast(j / 9);
                const ix: i64 = @intCast(j % 9);
                const key = padded.slice(2, .{ .start = iy, .end = iy + h })
                    .slice(3, .{ .start = ix, .end = ix + w });
                s.* = query.mul(key).sum(1);
            }
            const raw = Tensor.concatenate(&scores, 1).transpose(.{ 0, 2, 3, 1 });
            const shape = raw.shape();
            const x = Tensor.arange(.{ .end = w }, .i32).convert(.f32).broadcast(shape, &.{2});
            const y = Tensor.arange(.{ .end = h }, .i32).convert(.f32).broadcast(shape, &.{1});
            return self.finish(raw, x, y, x.add(offsets(81, 9, 4, false).broadcast(shape, &.{3})), y.add(offsets(81, 9, 4, true).broadcast(shape, &.{3})), init);
        }
        const tiles_h = @divExact(h, 2);
        const tiles_w = @divExact(w, 8);
        const padded = k.transpose(.{ 0, 2, 3, 1 }).withTags(.{ .n, .h, .w, .c })
            .pad(0, .{ .h = Tensor.Pad{ .low = 4, .high = 4 }, .w = Tensor.Pad{ .low = 4, .high = 4 } });
        const query = q.transpose(.{ 0, 2, 3, 1 }).reshape(.{ 2, tiles_h, 2, tiles_w, 8, 128 })
            .transpose(.{ 0, 1, 3, 2, 4, 5 }).reshape(.{ 2, tiles_h, tiles_w, 16, 128 });
        var rows: [20]Tensor = undefined;
        for (0..10) |y| {
            const dy: i64 = @intCast(y);
            const row = padded.slice(1, .{ .start = dy, .end = dy + h - 1, .step = 2 });
            for (0..2) |half| {
                const start: i64 = @intCast(8 * half);
                rows[2 * y + half] = row.slice(2, .{ .start = start, .end = start + w })
                    .reshape(.{ 2, tiles_h, tiles_w, 8, 128 });
            }
        }
        const keys = Tensor.concatenate(&rows, 3);
        const raw = query.dotGeneral(keys, &.{.{ 4, 4 }}, &.{ .{ 0, 0 }, .{ 1, 1 }, .{ 2, 2 } });
        const shape = raw.shape();
        const qx = coord(shape, 2, 8, offsets(16, 8, 0, false), 3);
        const qy = coord(shape, 1, 2, offsets(16, 8, 0, true), 3);
        const kx = coord(shape, 2, 8, offsets(160, 16, 4, false), 4);
        const ky = coord(shape, 1, 2, offsets(160, 16, 4, true), 4);
        return self.finish(raw, qx, qy, kx, ky, init);
    }

    pub fn trace(self: Model, c: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const shape = [4]i64{ 2, 128, self.h, self.w };
        const q = arg(c, scope, shape, 0);
        const k = arg(c, scope, shape, 1);
        const init = arg(c, scope, .{ 2, 2, self.h, self.w }, 2);
        c.pushLocation(@src(), "/flownet/local_correlation_softmax");
        defer c.popLocation();
        const value = self.forward(q, k, init);
        _ = func.return_(c.mlir_ctx, value.value(), c.unknown_location).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedHeightWidthDirectory;
    const h = try std.fmt.parseInt(i64, args[1], 10);
    const w = try std.fmt.parseInt(i64, args[2], 10);
    if (!((h == 72 and w == 120) or (h == 144 and w == 240))) return error.InvalidGeometry;
    for ([_][]const u8{ "direct", "tuiles" }, 0..) |name, i| {
        const path = try std.fmt.allocPrint(init.arena.allocator(), "{s}/{s}.mlir", .{ args[3], name });
        try tracer.write(init, path, name, Model{ .h = h, .w = w, .tiled = i != 0 });
    }
}
