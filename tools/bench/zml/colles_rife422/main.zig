//! Les trois warps utilisent les mêmes sept valeurs FP16 par pixel et par image.
const std = @import("std");
const zml = @import("zml/core");
const mlir = @import("mlir");
const func = @import("mlir/dialects/func");
const Tensor = zml.Tensor;

const Kind = enum { pixels8, fenetreD4, fenetreD1D2 };
const Layout = enum { words, seven, eight };
const h = 1088;
const w = 1920;

fn arg(c: *zml.Compiler, scope: *zml.Compiler.Scope, dims: []const i64, dtype: zml.DataType, i: usize) Tensor {
    const x = Tensor.init(dims, dtype);
    _ = scope.block.addArgument(mlir.Type.rankedTensor(dims, c.mlirType(dtype)), c.unknown_location);
    scope.registerTensorAsBlockArgument(x.id, i);
    return x;
}

fn pack(source: Tensor, layout: Layout) Tensor {
    const raw = source.transpose(.{ 0, 2, 3, 1 }).withTags(.{ .n, .h, .w, .c });
    const padded = raw.pad(0, .{ .c = Tensor.Pad{ .high = 1 } });
    return if (layout == .eight) padded else padded.reshape(.{ 2, h, w, 2, 4 }).bitCast(.u64);
}

fn gather(source: Tensor, coords: Tensor, layout: Layout) Tensor {
    const image = source.withTags(.{ .n, .h, .w, .word });
    const grid = coords.withTags(.{ .n, .oh, .ow, .coord });
    const tile = image.gatherSlices(.{ .h = 2, .w = 2 }, grid, .{});
    const values = if (layout == .eight) tile else tile.bitCast(.f16).reshape(.{ 2, grid.dim(.oh), grid.dim(.ow), 2, 2, 8 });
    return values.slice(5, .{ .start = 0, .end = 7 }).transpose(.{ 0, 1, 2, 5, 3, 4 }).convert(.f32);
}

const Warp = struct {
    kind: Kind,
    layout: Layout,

    pub fn trace(self: Warp, c: *zml.Compiler, scope: *zml.Compiler.Scope) !void {
        const value = if (self.kind == .pixels8) blk: {
            break :blk pack(arg(c, scope, &.{ 2, 7, h, w }, .f16, 0), self.layout);
        } else blk: {
            const divisor: i64 = if (self.kind == .fenetreD4) 2 else 1;
            const source = switch (self.layout) {
                .seven => arg(c, scope, &.{ 2, 7, h, w }, .f16, 0).withTags(.{ .n, .c, .h, .w }),
                .eight => arg(c, scope, &.{ 2, h, w, 8 }, .f16, 0),
                .words => arg(c, scope, &.{ 2, h, w, 2 }, .u64, 0),
            };
            const grid = arg(c, scope, &.{ 2, @divExact(h, divisor), @divExact(w, divisor), 2 }, .i32, 1);
            if (self.layout == .seven)
                break :blk source.gatherSlices(.{ .h = 2, .w = 2 }, grid.withTags(.{ .n, .oh, .ow, .coord }), .{}).convert(.f32);
            break :blk gather(source, grid, self.layout);
        };
        _ = func.return_(c.mlir_ctx, value.value(), c.unknown_location).appendTo(scope.block);
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2 and args.len != 3) return error.ExpectedOutputDirectory;
    const layout: Layout = if (args.len == 2) .words else std.meta.stringToEnum(Layout, args[2]) orelse return error.InvalidLayout;
    for ([_]Kind{ .pixels8, .fenetreD4, .fenetreD1D2 }) |kind| {
        if (layout == .seven and kind == .pixels8) continue;
        const filename = try std.fmt.allocPrint(init.arena.allocator(), "{s}/{s}.mlir", .{ args[1], @tagName(kind) });
        try @import("trace.zig").write(init, filename, @tagName(kind), Warp{ .kind = kind, .layout = layout });
    }
}
