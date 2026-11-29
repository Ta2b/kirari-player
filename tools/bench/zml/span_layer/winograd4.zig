//! F(4×4,3×3) de Lavin et Gray, équation (16), sur la couche C64 du microbanc.
//! Les 36 produits indépendants contractent uniquement les canaux. Une bande
//! contient 5 × 240 tuiles, pour 10,55 Mio logiques de cartes V et M en FP16.
const zml = @import("zml/core");
const Tensor = zml.Tensor;

const rows_per_band = 20;
const tile_rows = rows_per_band / 4;
const tile_cols = 240;
const channels = 64;

fn inputTransform(d: [6]Tensor) [6]Tensor {
    const near_sum = d[1].add(d[2]).scale(4);
    const near_difference = d[1].sub(d[2]).scale(4);
    const far_sum = d[3].add(d[4]);
    const far_difference = d[4].sub(d[3]);
    const middle = d[4].sub(d[2]);
    const odd = d[3].sub(d[1]).scale(2);
    return .{
        d[0].scale(4).sub(d[2].scale(5)).add(d[4]),
        far_sum.sub(near_sum),
        far_difference.add(near_difference),
        middle.add(odd),
        middle.sub(odd),
        d[1].scale(4).sub(d[3].scale(5)).add(d[5]),
    };
}

fn weightTransform(g: [3]Tensor) [6]Tensor {
    const ends = g[0].add(g[2]);
    const wide = g[0].add(g[2].scale(4));
    return .{
        g[0].scale(0.25),
        ends.add(g[1]).scale(-1.0 / 6.0),
        g[1].sub(ends).scale(1.0 / 6.0),
        wide.add(g[1].scale(2)).scale(1.0 / 24.0),
        wide.sub(g[1].scale(2)).scale(1.0 / 24.0),
        g[2],
    };
}

fn outputTransform(m: [6]Tensor) [4]Tensor {
    const left = m[1].add(m[2]);
    const right = m[3].add(m[4]);
    const a = m[1].sub(m[2]);
    const b = m[3].sub(m[4]);
    return .{
        m[0].add(left).add(right),
        a.add(b.scale(2)),
        left.add(right.scale(4)),
        a.add(b.scale(8)).add(m[5]),
    };
}

fn separable(comptime n: usize, comptime m: usize, comptime f: fn ([n]Tensor) [m]Tensor, x: [n][n]Tensor) [m][m]Tensor {
    var rows: [n][m]Tensor = undefined;
    for (x, &rows) |row, *t| t.* = f(row);
    var result: [m][m]Tensor = undefined;
    for (0..m) |j| {
        var col: [n]Tensor = undefined;
        for (0..n) |i| col[i] = rows[i][j];
        const transformed = f(col);
        for (0..m) |i| result[i][j] = transformed[i];
    }
    return result;
}

fn phaseMajor(x: [6][6]Tensor) Tensor {
    var planes: [36]Tensor = undefined;
    for (0..6) |y| for (0..6) |col| {
        planes[6 * y + col] = x[y][col].convert(.f16);
    };
    return Tensor.stack(&planes, 0, .phase);
}

const Band = struct {
    image: Tensor,
    filter: Tensor,
    bias: Tensor,
    pub const State = struct { first: Tensor, output: Tensor };

    pub fn cond(self: @This(), s: State) Tensor {
        return s.first.cmp(.LT, .scalar(self.image.dim(1), .i32));
    }

    pub fn body(self: @This(), s: State) State {
        const image = self.image.withTags(.{ .n, .h, .w, .c });
        const first = Tensor.arange(.{ .end = tile_rows }, .i32).scale(4).add(s.first);
        var cells: [6][6]Tensor = undefined;
        for (0..6) |y| {
            const indices = first.addConstant(@as(i64, @intCast(y)) - 1);
            const valid = indices.cmp(.GE, .scalar(0, .i32)).logical(.AND, indices.cmp(.LT, .scalar(image.dim(1), .i32)));
            const safe = indices.clamp(.scalar(0, .i32), .scalar(image.dim(1) - 1, .i32)).withTags(.{.row});
            const data = image.gather(.{ .h = safe }, .{ .indices_are_sorted = true });
            const masked = valid.broadcast(data.shape(), &.{1}).select(data, .scalar(0, .f16));
            const extended = masked.withTags(.{ .n, .row, .w, .c }).pad(0, .{ .w = Tensor.Pad{ .low = 1, .high = 1 } });
            for (0..6) |col| {
                const i: i64 = @intCast(col);
                cells[y][col] = extended.slice(2, .{ .start = i, .end = i + 4 * (tile_cols - 1) + 1, .step = 4 }).reshape(.{ tile_rows * tile_cols, channels }).convert(.f32);
            }
        }
        const v = phaseMajor(separable(6, 6, inputTransform, cells));
        const m = v.dotGeneral(self.filter, &.{.{ 2, 2 }}, &.{.{ 0, 0 }});
        var products: [6][6]Tensor = undefined;
        for (0..6) |y| for (0..6) |x| {
            const k: i64 = @intCast(6 * y + x);
            products[y][x] = m.slice(0, .{ .start = k, .end = k + 1 }).reshape(.{ tile_rows, tile_cols, channels }).convert(.f32);
        };
        const tiles = separable(6, 4, outputTransform, products);
        var rows: [4]Tensor = undefined;
        for (&rows, tiles) |*r, tile| {
            r.* = Tensor.stack(&tile, 2, .column).reshape(.{ tile_rows, 4 * tile_cols, channels });
        }
        const result = Tensor.stack(&rows, 1, .row).reshape(.{ 1, rows_per_band, 4 * tile_cols, channels }).convert(.f16);
        const activated = result.add(self.bias.broadcast(result.shape(), &.{3})).relu();
        return .{ .first = s.first.addConstant(rows_per_band), .output = s.output.dynamicUpdateSlice1d(activated, 1, s.first) };
    }
};

pub fn run(image: Tensor, weight: Tensor, bias: Tensor) Tensor {
    var kernel: [3][3]Tensor = undefined;
    for (0..3) |y| for (0..3) |x| {
        const row: i64 = @intCast(y);
        const col: i64 = @intCast(x);
        kernel[y][x] = weight.slice(1, .{ .start = row, .end = row + 1 }).slice(2, .{ .start = col, .end = col + 1 }).reshape(.{ channels, channels }).convert(.f32);
    };
    const filter = phaseMajor(separable(3, 6, weightTransform, kernel));
    return zml.ops.@"while"(Band, .{ .image = image, .filter = filter, .bias = bias }, .{ .first = .scalar(0, .i32), .output = Tensor.zeroes(image.shape()) }).output;
}
