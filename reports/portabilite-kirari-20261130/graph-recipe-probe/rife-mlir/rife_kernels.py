"""Générateurs MLIR des opérations RIFE au contrat Vulkan B2."""

FLOAT_TYPES = ("f32", "f16")
F32 = "f32"
INDEX = "index"


class Kernel:
    def __init__(self, buffers, push_words, local):
        self.buffers = buffers
        self.push_words = push_words
        self.local = local
        self.code = []
        self.writes = set()
        self.level = 3
        self.counter = 0

    def emit(self, line):
        self.code.append("  " * self.level + line)

    def value(self, expression):
        name = f"%v{self.counter}"
        self.counter += 1
        self.emit(f"{name} = {expression}")
        return name

    def constant(self, value, dtype=INDEX):
        return self.value(f"arith.constant {value} : {dtype}")

    def op(self, operation, x, y, dtype=INDEX):
        return self.value(f"arith.{operation} {x}, {y} : {dtype}")

    def compare(self, condition, x, y):
        return self.value(f"arith.cmpi {condition}, {x}, {y} : index")

    def both(self, x, y):
        return self.op("andi", x, y, "i1")

    def select(self, condition, yes, no, dtype=INDEX):
        return self.value(f"arith.select {condition}, {yes}, {no} : {dtype}")

    def cast(self, op, value, before, after):
        return self.value(f"arith.{op} {value} : {before} to {after}")

    def to_float(self, index):
        return self.cast("uitofp", self.cast("index_castui", index, INDEX, "i32"), "i32", F32)

    def from_float(self, value):
        return self.cast("index_castui", self.cast("fptoui", value, F32, "i32"), "i32", INDEX)

    def push(self, slot):
        ptr = self.constant(slot)
        value = self.value(f"memref.load %push[{ptr}] : !params")
        return self.cast("index_castui", value, "i32", INDEX)

    def load(self, slot, index):
        value = self.value(f"memref.load %b{slot}[{index}] : !buffer{slot}")
        if self.buffers[slot] == "f16":
            return self.cast("extf", value, "f16", F32)
        return value

    def store(self, slot, index, value, saturate=False):
        self.writes.add(slot)
        if self.buffers[slot] == "f16":
            if saturate:
                lower = self.constant("-6.5504e+04", F32)
                upper = self.constant("6.5504e+04", F32)
                nan = self.value(f"arith.cmpf uno, {value}, {value} : f32")
                clamped = self.value(f"spirv.GL.FClamp {value}, {lower}, {upper} : f32")
                value = self.select(nan, value, clamped, F32)
            value = self.cast("truncf", value, F32, "f16")
        self.emit(f"memref.store {value}, %b{slot}[{index}] : !buffer{slot}")

    def bounds(self, condition):
        self.emit(f"scf.if {condition} {{")
        self.level += 1

    def end_bounds(self):
        self.level -= 1
        self.emit("}")

    def global_id(self, axis):
        return self.value(f"gpu.global_id {axis}")

    def linear_invocation(self):
        bx = self.value("gpu.block_id x")
        by = self.value("gpu.block_id y")
        gx = self.value("gpu.grid_dim x")
        tx = self.value("gpu.thread_id x")
        group = self.op("addi", self.op("muli", by, gx), bx)
        return self.op("addi", self.op("muli", group, self.constant(self.local[0])), tx)

    def reduce_int(self, op, values):
        result, *remaining = values
        for value in remaining:
            result = self.op(op, result, value)
        return result

    def offset(self, channel, y, x, height, width):
        return self.op("addi", self.op("muli", self.op("addi", self.op("muli", channel, height), y), width), x)

    def description(self, first):
        return tuple(self.push(i) for i in range(first, first + 6))

    def tensor_index(self, desc, coords):
        _, channels, height, width, order, padded = desc
        n, c, y, x = coords
        nchw = self.offset(self.op("addi", self.op("muli", n, channels), c), y, x, height, width)
        nhwc = self.op("addi", self.op("muli", self.offset(n, y, x, height, width), padded), c)
        return self.select(self.compare("eq", order, self.constant(0)), nchw, nhwc)

    def coords(self, index, shape, order):
        _, channels, height, width = shape
        stride = self.op("muli", width, height)
        plane = self.op("divui", index, stride)
        stream = self.op("divui", index, channels)
        nchw = (self.op("divui", plane, channels), self.op("remui", plane, channels),
                self.op("remui", self.op("divui", index, width), height), self.op("remui", index, width))
        nhwc = (self.op("divui", stream, stride), self.op("remui", index, channels),
                self.op("remui", self.op("divui", stream, width), height), self.op("remui", stream, width))
        is_nchw = self.compare("eq", order, self.constant(0))
        return tuple(self.select(is_nchw, a, b) for a, b in zip(nchw, nhwc, strict=True))

    def f(self, operation, x, y):
        return self.op(operation, x, y, F32)

    def round_half(self, value):
        pair = self.value(f"spirv.CompositeConstruct {value}, {value} : (f32, f32) -> vector<2xf32>")
        packed = self.value(f"spirv.GL.PackHalf2x16 {pair} : vector<2xf32> -> i32")
        unpack = self.value(f"spirv.GL.UnpackHalf2x16 {packed} : i32 -> vector<2xf32>")
        return self.value(f"spirv.CompositeExtract {unpack}[0 : i32] : vector<2xf32>")

    def two_coords(self, x_length, y_length):
        x, y = self.global_id("x"), self.global_id("y")
        self.bounds(self.both(self.compare("ult", x, x_length), self.compare("ult", y, y_length)))
        return x, y

    def text(self):
        aliases = [
            f"!buffer{i} = memref<?x{dtype}, #spirv.storage_class<StorageBuffer>>"
            for i, dtype in enumerate(self.buffers)
        ]
        args = [f"%b{i}: !buffer{i}" for i in range(len(self.buffers))]
        if self.push_words:
            aliases.append(f"!params = memref<{self.push_words}xi32, #spirv.storage_class<PushConstant>>")
            args.append("%push: !params")
        caps = "Shader, Float16, StorageBuffer16BitAccess" if "f16" in self.buffers else "Shader"
        exts = "SPV_KHR_16bit_storage" if "f16" in self.buffers else ""
        vce = f"#spirv.vce<v1.3, [{caps}], [{exts}]>"
        group = ", ".join(map(str, self.local))
        code = "\n".join(self.code)
        return "\n".join(aliases) + f"""
module attributes {{gpu.container_module, spirv.target_env = #spirv.target_env<{vce}, #spirv.resource_limits<>>}} {{
  gpu.module @rife {{
    gpu.func @main({", ".join(args)}) kernel
      attributes {{spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [{group}]>}} {{
{code}
      gpu.return
    }}
  }}
}}
""", vce


def copy(types, perm):
    """Copie à pas et décalage. Le perm de concat du programme B2 vaut 0xe4."""
    k = Kernel(types, 29, (256, 1, 1))
    src, dst = k.description(0), k.description(6)
    iteration = tuple(k.push(i) for i in range(12, 16))
    index = k.linear_invocation()
    k.bounds(k.compare("ult", index, k.reduce_int("muli", iteration)))
    coords = k.coords(index, iteration, dst[4])
    source = [None] * 4
    for axis, coord in enumerate(coords):
        source[(perm >> (axis * 2)) & 3] = k.op("addi", k.push(20 + axis), k.op("muli", coord, k.push(24 + axis)))
    target = tuple(k.op("addi", coord, k.push(16 + axis)) for axis, coord in enumerate(coords))
    k.store(1, k.tensor_index(dst, target), k.load(0, k.tensor_index(src, source)), saturate=True)
    k.end_bounds()
    return k


def depth_space(types, mode):
    k = Kernel(types, 13, (256, 1, 1))
    src, dst = k.description(0), k.description(6)
    block = k.push(12)
    index = k.linear_invocation()
    k.bounds(k.compare("ult", index, k.reduce_int("muli", dst[:4])))
    n, c, y, x = k.coords(index, dst[:4], dst[4])
    b2 = k.op("muli", block, block)
    if mode < 2:
        cell = k.op("addi", k.op("muli", k.op("remui", y, block), block), k.op("remui", x, block))
        if mode == 0:
            source_c = k.op("addi", k.op("muli", cell, dst[1]), c)
        else:
            source_c = k.op("addi", k.op("muli", c, b2), cell)
        sy, sx = k.op("divui", y, block), k.op("divui", x, block)
    else:
        divisor = src[1] if mode == 2 else b2
        high, low = k.op("divui", c, divisor), k.op("remui", c, divisor)
        cell, source_c = (high, low) if mode == 2 else (low, high)
        sy = k.op("addi", k.op("muli", y, block), k.op("divui", cell, block))
        sx = k.op("addi", k.op("muli", x, block), k.op("remui", cell, block))
    value = k.load(0, k.tensor_index(src, (n, source_c, sy, sx)))
    k.store(1, k.tensor_index(dst, (n, c, y, x)), value, saturate=True)
    k.end_bounds()
    return k


def cast_input():
    k = Kernel(("f16", "f32"), 1, (256, 1, 1))
    index = k.global_id("x")
    k.bounds(k.compare("ult", index, k.push(0)))
    k.store(1, index, k.load(0, index))
    k.end_bounds()
    return k


def entry():
    k = Kernel(("f16", "f32", "f32"), 5, (16, 16, 1))
    height, width, reduce, oh, ow = (k.push(i) for i in range(5))
    x, y = k.two_coords(ow, oh)
    one, two = k.constant(1), k.constant(2)
    base = k.op("subi", k.op("divui", reduce, two), one)
    sy, sx = (k.op("addi", k.op("muli", reduce, axis), base) for axis in (y, x))
    taps = [(sy, sx), (sy, k.op("addi", sx, one)), (k.op("addi", sy, one), sx),
            (k.op("addi", sy, one), k.op("addi", sx, one))]
    quarter = k.constant("0.25", F32)
    for channel in range(15):
        slot = 1 if 6 <= channel < 14 else 0
        source = k.constant(channel - 6 if slot else 6 if channel == 14 else channel)
        a, b, d, e = (k.load(slot, k.offset(source, yy, xx, height, width)) for yy, xx in taps)
        total = k.f("addf", k.f("addf", k.f("addf", a, b), d), e)
        k.store(2, k.offset(k.constant(channel), y, x, oh, ow), k.f("mulf", total, quarter))
    k.end_bounds()
    return k


def read_z(k, slot, channel, y, x, yh, yw):
    two, four = k.constant(2), k.constant(4)
    cy = k.op("muli", two, k.op("remui", y, two))
    cx = k.op("remui", x, two)
    c = k.reduce_int("addi", (k.op("muli", four, k.constant(channel)), cy, cx))
    index = k.offset(c, k.op("divui", y, two), k.op("divui", x, two), yh, yw)
    return k.load(slot, index)


def motion_finish():
    k = Kernel(("f16", "f16", "f16", "f16", "f16"), 4, (16, 16, 1))
    height, width, yh, yw = (k.push(i) for i in range(4))
    x, y = k.two_coords(width, height)
    for channel in range(4):
        previous = k.load(1, k.offset(k.constant(24 + channel), y, x, height, width))
        flow = k.f("addf", previous, read_z(k, 2, channel, y, x, yh, yw))
        k.store(3, k.offset(k.constant(channel), y, x, height, width), k.round_half(flow))
    one = k.constant("1.0", F32)
    last = read_z(k, 2, 4, y, x, yh, yw)
    negated = k.value(f"arith.negf {last} : f32")
    exponential = k.value(f"spirv.GL.Exp {negated} : f32")
    mask = k.f("divf", one, k.f("addf", one, exponential))
    k.store(4, k.offset(k.constant(0), y, x, height, width), k.round_half(mask))
    k.end_bounds()
    return k


def tap_axis(k, position, size):
    last = k.op("subi", size, k.constant(1))
    upper = k.to_float(last)
    zero = k.constant("0.0", F32)
    clamped = k.value(f"spirv.GL.FClamp {position}, {zero}, {upper} : f32")
    low = k.from_float(clamped)
    next_index = k.op("addi", low, k.constant(1))
    high = k.select(k.compare("ult", next_index, last), next_index, last)
    return low, high, k.f("subf", clamped, k.to_float(low))


def mix4(k, samples, frac_x, frac_y):
    a, b, d, e = samples
    one = k.constant("1.0", F32)
    rem_x, rem_y = k.f("subf", one, frac_x), k.f("subf", one, frac_y)
    top = k.f("addf", k.f("mulf", a, rem_x), k.f("mulf", b, frac_x))
    bottom = k.f("addf", k.f("mulf", d, rem_x), k.f("mulf", e, frac_x))
    return k.f("addf", k.f("mulf", top, rem_y), k.f("mulf", bottom, frac_y))


def bilinear(k, load, taps_x, taps_y):
    x0, x1, fx = taps_x
    y0, y1, fy = taps_y
    return mix4(k, [load(y, x) for y, x in ((y0, x0), (y0, x1), (y1, x0), (y1, x1))], fx, fy)


def glue(block):
    """Colles de B1 à B4, grille ONNX du B2 et arrondis propres à chaque frontière."""
    early = block <= 2
    network_type = "f32" if early else "f16"
    k = Kernel(("f16", "f32", network_type, "f32", "f32", "f32", network_type), 20, (16, 8, 1))
    height, width, reduce, oh, ow = (k.push(i) for i in range(5))
    x, y = k.two_coords(ow, oh)
    count = 1 if block == 4 else 2
    zero, one, two = (k.constant(i) for i in range(3))
    zero_f, one_f, half = (k.constant(v, F32) for v in ("0.0", "1.0", "0.5"))
    flow_scale = k.f("divf", one_f, k.to_float(reduce))
    yw = [k.push(i) for i in range(12, 12 + block)]
    yh = [k.push(i) for i in range(8, 8 + block)]
    scale = [k.push(i) for i in range(16, 16 + block)]

    def round_value(value):
        return value if early else k.round_half(value)

    accumulators = [f"%acc{i}" for i in range(28)]
    iter_args = ", ".join(f"{acc} = {zero_f}" for acc in accumulators)
    f_types = ", ".join(["f32"] * 28)
    k.emit(f"%accs:28 = scf.for %tap = {zero} to {k.constant(count * count)} step {one}"
           f" iter_args({iter_args}) -> ({f_types}) {{")
    k.level += 1
    base = zero if count == 1 else k.op("subi", k.op("divui", reduce, two), one)
    sy, sx = (k.op("addi", k.op("muli", reduce, axis), base) for axis in (y, x))
    sy = k.op("addi", sy, k.op("divui", "%tap", k.constant(count)))
    sx = k.op("addi", sx, k.op("remui", "%tap", k.constant(count)))

    def source(slot, channel, yy=sy, xx=sx):
        return k.load(slot, k.offset(k.constant(channel), yy, xx, height, width))

    def resize_taps(axis, size, inv):
        pos = k.f("subf", k.f("mulf", k.f("addf", k.to_float(axis), half), inv), half)
        return tap_axis(k, pos, k.op("muli", size, two))

    grids = []
    for s in range(block):
        factor = k.to_float(scale[s])
        inv = k.f("divf", one_f, factor)
        grids.append((resize_taps(sx, yw[s], inv), resize_taps(sy, yh[s], inv), factor))

    def enlarged(s, channel):
        tx, ty, _ = grids[s]
        load = lambda yy, xx: read_z(k, 3 + s, channel, yy, xx, yh[s], yw[s])
        return round_value(bilinear(k, load, tx, ty))

    flow = []
    for channel in range(4):
        value = k.f("mulf", enlarged(0, channel), grids[0][2])
        for s in range(1, block):
            value = round_value(k.f("addf", value, k.f("mulf", enlarged(s, channel), grids[s][2])))
        flow.append(value)

    def warped_axis(base, step, flow_component, size):
        grid = k.f("addf", base, k.f("mulf", flow_component, step))
        rescale = k.f("mulf", k.to_float(k.op("subi", size, one)), half)
        return tap_axis(k, k.f("mulf", k.f("addf", grid, one_f), rescale), size)

    bx, by, dx, dy = (source(0, channel) for channel in range(7, 11))
    next_values = [None] * 28
    for image in range(2):
        tx = warped_axis(bx, dx, flow[2 * image], width)
        ty = warped_axis(by, dy, flow[2 * image + 1], height)
        for channel in range(7):
            slot = int(channel >= 3)
            plane = (4 * image + channel - 3) if slot else (3 * image + channel)
            dst = plane + (6 if slot else 0)
            load = lambda yy, xx: source(slot, plane, yy, xx)
            next_values[dst] = round_value(bilinear(k, load, tx, ty))

    next_values[14] = source(0, 6)
    for channel in range(9):
        next_values[15 + channel] = enlarged(block - 1, 4 + channel)
    for channel, component in enumerate(flow):
        next_values[24 + channel] = round_value(k.f("mulf", component, flow_scale))
    sums = [k.f("addf", accum, value) for accum, value in zip(accumulators, next_values, strict=True)]
    k.emit(f"scf.yield {', '.join(sums)} : {f_types}")
    k.end_bounds()
    norm = k.constant("1.0" if count == 1 else "0.25", F32)
    for channel in range(28):
        k.store(2, k.offset(k.constant(channel), y, x, oh, ow), k.f("mulf", f"%accs#{channel}", norm))
    k.end_bounds()
    return k
