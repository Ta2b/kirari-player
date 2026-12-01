"""Convolutions MLIR de référence sur les blobs et les arènes Vulkan B2."""

from math import ceil, prod
import struct

from rife_kernels import FLOAT_TYPES, F32, Kernel


class Convolution:
    def __init__(self, row):
        name = row["shader"]
        cfg = row["constants"]
        self.matrix = name == "net_conv_coopmat_f16"
        self.reducer = name == "net_conv_reduce"
        self.n, self.cin, self.hin, self.win, self.cout, self.hout, self.wout = cfg[9:16]
        self.kh, self.kw, self.sy, self.sx, self.dy, self.dx, self.pt, self.pl = cfg[16:24]
        if cfg[24] != 1 or cfg[25] not in (0, 2) or cfg[29] not in (0, 1):
            raise ValueError(f"Groupe ou épilogue non inventorié : {row['node']}")
        self.activation = cfg[25]
        self.alpha = struct.unpack("<f", struct.pack("<I", cfg[26]))[0]
        self.residual = cfg[29]
        self.lanes = cfg[30] * 4
        self.direct_epilogue = self.matrix and cfg[37] == 1
        self.space, self.crd = cfg[34:36] if self.matrix else cfg[33:35]
        self.split = 1 if self.matrix else cfg[37]
        if not self.matrix and cfg[35:37] != [0, 0]:
            raise ValueError(f"Quantification non inventoriée : {row['node']}")
        self.src_type, self.dst_type, self.res_type = (FLOAT_TYPES[x] for x in cfg[:3])
        self.src = (self.n, self.cin, self.hin, self.win, cfg[3], cfg[6])
        self.dst = (self.n, self.cout, self.hout, self.wout, cfg[4], cfg[7])
        self.res = (self.n, self.cout, self.hout, self.wout, cfg[5], cfg[8])
        self.local = (256, 1, 1) if self.reducer else (128, 1, 1)
        self.total = prod(self.dst[:4])
        self.partial = self.split > 1 and not self.reducer
        self.invocations = self.total * (self.split if self.partial else 1)

    def groups(self):
        groups = ceil(self.invocations / self.local[0])
        width = min(groups, 32768)
        height = ceil(groups / width)
        if height > 65535:
            raise ValueError("Grille MLIR hors des limites Vulkan")
        return [width, height, 1]

    def kernel(self):
        weight_type = "f16" if self.matrix else "f32"
        bindings = (self.src_type, weight_type, "f32", "f32", self.res_type, self.dst_type)
        if not self.matrix and not self.reducer:
            bindings += ("f32",)
        k = Kernel(bindings, 0, self.local)
        index = k.linear_invocation()
        k.bounds(k.compare("ult", index, k.constant(self.invocations)))
        original = k.op("remui", index, k.constant(self.total)) if self.partial else index
        split = k.op("divui", index, k.constant(self.total)) if self.partial else None
        n, c, y, x = k.coords(original, tuple(k.constant(v) for v in self.dst[:4]), k.constant(0))
        v = self.reduce(k, index) if self.reducer else self.convolve(k, n, c, y, x, split)
        if self.partial:
            k.store(6, index, v)
        else:
            self.epilogue(k, n, c, y, x, v)
        k.end_bounds()
        return k

    def reduce(self, k, index):
        v = k.constant("0.0", F32)
        for group in range(self.split):
            i = k.op("addi", index, k.constant(group * self.total))
            v = k.f("addf", v, k.load(1, i))
        return v

    def weights(self, k, tap, ci, co):
        if self.matrix:
            rows = ceil(self.cin / 16) * 16
            cols = ceil(self.cout / 16) * 16
            row = k.op("addi", k.op("muli", tap, k.constant(rows)), ci)
            index = k.op("addi", k.op("muli", row, k.constant(cols)), co)
        else:
            lanes = k.constant(self.lanes)
            block = k.op("divui", co, lanes)
            lane = k.op("remui", co, lanes)
            block_and_tap = k.op("addi", k.op("muli", block, k.constant(self.kh * self.kw)), tap)
            row = k.op("addi", k.op("muli", block_and_tap, k.constant(self.cin)), ci)
            index = k.op("addi", k.op("muli", row, lanes), lane)
        return k.load(1, index)

    def convolve(self, k, n, co, y, x, split):
        zero, one = k.constant(0), k.constant(1)
        cin = k.constant(self.cin)
        count = cin
        ci_base = zero
        if self.partial:
            chunk = k.constant(ceil(ceil(self.cin / self.split) / 8) * 8)
            start = k.op("muli", split, chunk)
            end = k.op("addi", start, chunk)
            ci_base = k.select(k.compare("ult", start, cin), start, cin)
            ci_limit = k.select(k.compare("ult", end, cin), end, cin)
            count = k.op("subi", ci_limit, ci_base)
        length = k.op("muli", count, k.constant(self.kh * self.kw))
        initial = k.load(2, co) if self.direct_epilogue else k.constant("0.0", F32)
        k.emit(f"%sum = scf.for %j = {zero} to {length} step {one} iter_args(%acc = {initial}) -> f32 {{")
        k.level += 1
        tap = k.op("divui", "%j", count)
        ky, kx = k.op("divui", tap, k.constant(self.kw)), k.op("remui", tap, k.constant(self.kw))
        ci = k.op("addi", ci_base, k.op("remui", "%j", count))
        sy = k.op("subi", k.op("addi", k.op("muli", y, k.constant(self.sy)),
                               k.op("muli", ky, k.constant(self.dy))), k.constant(self.pt))
        sx = k.op("subi", k.op("addi", k.op("muli", x, k.constant(self.sx)),
                               k.op("muli", kx, k.constant(self.dx))), k.constant(self.pl))
        valid = k.both(k.compare("ult", sy, k.constant(self.hin)), k.compare("ult", sx, k.constant(self.win)))
        k.emit(f"%next = scf.if {valid} -> f32 {{")
        k.level += 1
        src = tuple(k.constant(size) for size in self.src)
        value = k.load(0, k.tensor_index(src, (n, ci, sy, sx)))
        weight = self.weights(k, tap, ci, co)
        summed = k.value(f"spirv.GL.Fma {value}, {weight}, %acc : f32")
        k.emit(f"scf.yield {summed} : f32")
        k.level -= 1
        k.emit("} else {")
        k.level += 1
        k.emit("scf.yield %acc : f32")
        k.end_bounds()
        k.emit("scf.yield %next : f32")
        k.end_bounds()
        return "%sum"

    def epilogue(self, k, n, co, y, x, v):
        if not self.direct_epilogue:
            v = k.f("addf", v, k.load(2, co))
        if self.residual:
            desc = tuple(k.constant(size) for size in self.res)
            v = k.f("addf", v, k.load(4, k.tensor_index(desc, (n, co, y, x))))
        if self.activation:
            zero = k.constant("0.0", F32)
            negative = k.value(f"arith.cmpf olt, {v}, {zero} : f32")
            scaled = k.f("mulf", v, k.constant(f"{self.alpha:.9e}", F32))
            v = k.select(negative, scaled, v, F32)
        shape = self.dst
        if self.space > 1:
            block = k.constant(self.space)
            channels = self.cout // (self.space * self.space)
            divisor = k.constant(self.space * self.space if self.crd else channels)
            major, minor = k.op("divui", co, divisor), k.op("remui", co, divisor)
            co, cell = (major, minor) if self.crd else (minor, major)
            y = k.op("addi", k.op("muli", y, block), k.op("divui", cell, block))
            x = k.op("addi", k.op("muli", x, block), k.op("remui", cell, block))
            shape = (self.n, channels, self.hout * self.space, self.wout * self.space, *shape[4:])
        desc = tuple(k.constant(size) for size in shape)
        k.store(5, k.tensor_index(desc, (n, co, y, x)), v, saturate=True)
