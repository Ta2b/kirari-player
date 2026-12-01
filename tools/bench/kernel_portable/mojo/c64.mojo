# Convolution C1 de SPAN Balanced. Le lanceur transfère les poids une seule fois.
from layout import TileTensor, row_major, stack_allocation
from layout.tensor_core import TensorCore
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.sync import barrier
from std.math import isnan
from std.utils.index import Index

comptime HalfPtr = Pointer[Float16, MutAnyOrigin]
comptime FloatPtr = Pointer[Float32, MutAnyOrigin]


def c64(image: HalfPtr, weights: HalfPtr, bias: FloatPtr, result: HalfPtr, width: Int32, height: Int32):
    var tid = Int(thread_idx.x)
    var row = tid // 32
    var x0 = Int(block_idx.x) * 16
    var y0 = Int(block_idx.y) * 4
    var w = Int(width)
    var h = Int(height)
    var patch = stack_allocation[DType.float16, address_space=.SHARED](row_major[108, 64]())
    var filt = stack_allocation[DType.float16, address_space=.SHARED](row_major[64, 64]())
    var sums = stack_allocation[DType.float32, address_space=.SHARED](row_major[64, 64]())
    var acc = stack_allocation[DType.float16, address_space=.LOCAL](row_major[1, 32]()).fill(0)
    var unit = TensorCore[DType.float16, DType.float16, Index(16, 8, 8)]()

    for i in range(tid, 108 * 8, 128):
        var p = i // 8
        var x = x0 + p % 18 - 1
        var y = y0 + p // 18 - 1
        var v = SIMD[DType.float16, 8](0)
        if x >= 0 and x < w and y >= 0 and y < h:
            v = image.unsafe_load[width=8, alignment=16]((y*w + x)*64 + i%8*8)
        patch.unsafe_ptr().unsafe_store[width=8, alignment=16](i*8, v)
    barrier()
    for tap in range(9):
        for chunk in range(tid, 64*8, 128):
            var v = weights.unsafe_load[width=8, alignment=16](tap*4096 + chunk*8)
            filt.unsafe_ptr().unsafe_store[width=8, alignment=16](chunk*8, v)
        barrier()
        var base = ((row + tap//3)*18 + tap%3)*64
        var source = TileTensor(patch.unsafe_ptr().unsafe_offset(base), row_major[16, 64]())
        comptime for k in range(8):
            var a = unit.load_a(source.tile[16, 8](0, k))
            comptime for n in range(8):
                var b = unit.load_b(filt.tile[8, 8](k, n))
                var c = acc.tile[1, 4](0, n)
                c.copy_from(unit.mma_op(a, b, c))
        barrier()
    # store_d de MAX 26.7 accepte le fragment élargi en FP32.
    var writer = TensorCore[DType.float32, DType.float16, Index(16, 8, 8)]()
    comptime for n in range(8):
        var widened = stack_allocation[DType.float32, address_space=.LOCAL](row_major[1, 4]())
        comptime for j in range(4):
            widened[0, j] = Float32(acc[0, n*4 + j])
        writer.store_d(sums.tile[16, 8](row, n), widened)
    barrier()
    for i in range(tid, 64*64, 128):
        var p = i // 64
        var x = x0 + p%16
        var y = y0 + p//16
        if x < w and y < h:
            var v = Float32(sums[p, i%64])
            if isnan(v):
                v = 0
            v = max(Float32(-65504), min(Float32(65504), v))
            v = max(Float32(0), min(Float32(65504), v + bias[unsafe_offset=i%64]))
            result[unsafe_offset=(y*w + x)*64 + i%64] = Float16(v)


def main() raises:
    # Le compilateur émet un seul noyau PTX. L'hôte du banc le charge avec le pilote.
    var ctx = DeviceContext()
    var image = ctx.enqueue_create_buffer[DType.float16](64)
    var weights = ctx.enqueue_create_buffer[DType.float16](9*64*64)
    var bias = ctx.enqueue_create_buffer[DType.float32](64)
    var result = ctx.enqueue_create_buffer[DType.float16](64)
    ctx.enqueue_function[c64](image, weights, bias, result, Int32(1), Int32(1), grid_dim=1, block_dim=128)
