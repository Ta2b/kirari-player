"""SPAN Balanced en noyaux Triton. Les activations internes sont contiguës en HWC."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def unshuffle(X, Y, W: tl.constexpr, H: tl.constexpr):
    idx = tl.program_id(0) * 512 + tl.arange(0, 512)
    p, c = idx // 16, idx % 16
    row, col = 2 * (p // W) + c // 2 % 2, 2 * (p % W) + c % 2
    v = tl.load(X + (c // 4 * (2 * H) + row) * (2 * W) + col, (p < W * H) & (c < 12), 0.)
    tl.store(Y + idx, v, p < W * H)


@triton.jit
def stencil_activation(acc, bias, RELU: tl.constexpr):
    value = acc.to(tl.float32)
    value = tl.where(value == value, tl.clamp(value, -65504., 65504.), 0.)
    value += bias[None, :]
    if RELU:
        value = tl.maximum(value, 0.)
    return tl.clamp(value, -65504., 65504.).to(tl.float16)


@triton.jit
def stencil_tile(X, F, B, W: tl.constexpr, H: tl.constexpr, IC: tl.constexpr, OC: tl.constexpr,
                 RELU: tl.constexpr, BM: tl.constexpr, PACKED: tl.constexpr, STAGES: tl.constexpr,
                 start=0, end=None):
    p = start + tl.program_id(0) * BM + tl.arange(0, BM)
    dy, dx = p // W, p % W
    BK: tl.constexpr = triton.next_power_of_2(IC)
    k, n = tl.arange(0, BK), tl.arange(0, 64)
    acc = tl.full((BM, 64), 0, tl.float16)
    for tap in tl.range(0, 9, num_stages=STAGES):
        y, x = dy + tap // 3 - 1, dx + tap % 3 - 1
        valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if end is not None:
            valid &= p < end
        a = tl.load(X + (y * W + x)[:, None] * IC + k[None, :], valid[:, None] & (k < IC)[None, :], 0.)
        weight_mask = (k < IC)[:, None] & (n < OC)[None, :]
        if PACKED:
            b = tl.load(F + (tap * IC + k[:, None]) * OC + n[None, :], weight_mask, 0.)
        else:
            b = tl.load(F + (n[None, :] * 9 + tap) * IC + k[:, None], weight_mask, 0.)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    result = stencil_activation(acc, tl.load(B + n, n < OC, 0.), RELU)
    return result, p, dy, dx, n


@triton.jit
def stencil(X, F, B, Y, W: tl.constexpr, H: tl.constexpr, IC: tl.constexpr, OC: tl.constexpr,
            RELU: tl.constexpr, PIXEL: tl.constexpr, BM: tl.constexpr,
            PACKED: tl.constexpr = False, STAGES: tl.constexpr = 3):
    result, p, dy, dx, n = stencil_tile(X, F, B, W, H, IC, OC, RELU, BM, PACKED, STAGES)
    if PIXEL:
        dest = ((n[None, :] // 16 * (4 * H) + dy[:, None] * 4 + n[None, :] // 4 % 4) *
                (4 * W) + dx[:, None] * 4 + n[None, :] % 4)
    else:
        dest = p[:, None] * OC + n[None, :]
    tl.store(Y + dest, result, (p < W * H)[:, None] & (n < OC)[None, :])


@triton.jit
def stencil_c48_split(X, F, B, W: tl.constexpr, H: tl.constexpr,
                      BM: tl.constexpr, STAGES: tl.constexpr, RELU: tl.constexpr):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    row, col = p // W, p % W
    low = tl.arange(0, 32)
    high = 32 + tl.arange(0, 16)
    acc_low = tl.full((BM, 32), 0, tl.float16)
    acc_high = tl.full((BM, 16), 0, tl.float16)
    for tap in tl.range(0, 9, num_stages=STAGES):
        y, x = row + tap // 3 - 1, col + tap % 3 - 1
        inside = ((x >= 0) & (x < W) & (y >= 0) & (y < H))[:, None]
        activation = X + (y * W + x)[:, None] * 48
        weights = F + tap * 48 * 48
        a_low = tl.load(activation + low[None, :], inside, 0.)
        a_high = tl.load(activation + high[None, :], inside, 0.)
        w_low_low = tl.load(weights + low[:, None] * 48 + low[None, :])
        w_low_high = tl.load(weights + low[:, None] * 48 + high[None, :])
        w_high_low = tl.load(weights + high[:, None] * 48 + low[None, :])
        w_high_high = tl.load(weights + high[:, None] * 48 + high[None, :])
        # Les deux groupes de sorties voient les canaux dans l'ordre 0–31, puis 32–47.
        acc_low = tl.dot(a_low, w_low_low, acc_low, out_dtype=tl.float16)
        acc_high = tl.dot(a_low, w_low_high, acc_high, out_dtype=tl.float16)
        acc_low = tl.dot(a_high, w_high_low, acc_low, out_dtype=tl.float16)
        acc_high = tl.dot(a_high, w_high_high, acc_high, out_dtype=tl.float16)
    output_low = stencil_activation(acc_low, tl.load(B + low), RELU)
    output_high = stencil_activation(acc_high, tl.load(B + high), RELU)
    return output_low, output_high, p, low, high


@triton.jit
def stencil_relu_c48_split(X, F, B, Y, W: tl.constexpr, H: tl.constexpr,
                           BM: tl.constexpr, STAGES: tl.constexpr):
    output_low, output_high, p, low, high = stencil_c48_split(X, F, B, W, H, BM, STAGES, True)
    output = Y + p[:, None] * 48
    mask = (p < W * H)[:, None]
    tl.store(output + low[None, :], output_low, mask)
    tl.store(output + high[None, :], output_high, mask)


@triton.jit(do_not_specialize=["start", "end"])
def stencil_rows(X, F, B, Y, start, end, W: tl.constexpr, H: tl.constexpr, IC: tl.constexpr,
                 RELU: tl.constexpr, BM: tl.constexpr, PACKED: tl.constexpr, STAGES: tl.constexpr,
                 ALIGNED: tl.constexpr):
    if ALIGNED:
        start = tl.multiple_of(start, BM)
        limit = None
    else:
        limit = end
    output, p, _, _, c = stencil_tile(X, F, B, W, H, IC, 64, RELU, BM, PACKED, STAGES, start, limit)
    mask = None if ALIGNED else (p < end)[:, None]
    tl.store(Y + p[:, None] * 64 + c[None, :], output, mask)


@triton.jit
def gate_activation(dot, bias, skip, residual, TANH_APPROX: tl.constexpr):
    logit = dot.to(tl.float32) + bias[None, :]
    if TANH_APPROX:
        attention = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [logit],
                                             dtype=tl.float32, is_pure=True, pack=1)
    else:
        attention = libdevice.tanh(logit)
    return ((skip.to(tl.float32) + residual.to(tl.float32)) * attention).to(tl.float16)


@triton.jit
def stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias, W: tl.constexpr, H: tl.constexpr,
                      BM: tl.constexpr, STAGES: tl.constexpr, TANH_APPROX: tl.constexpr,
                      start=0, end=None, ALIGNED: tl.constexpr = False, CHANNELS: tl.constexpr = 64):
    residual, p, _, _, c = stencil_tile(X, F, B, W, H, CHANNELS, CHANNELS, False, BM, True, STAGES, start, end)
    index = p[:, None] * CHANNELS + c[None, :]
    if ALIGNED:
        valid = tl.full((BM, 1), True, tl.int1)
    elif end is None:
        valid = (p < W * H)[:, None]
    else:
        valid = (p < end)[:, None]
    if CHANNELS < 64:
        valid = valid & (c < CHANNELS)[None, :]
    channel_mask = (c < CHANNELS)[:, None] & (c < CHANNELS)[None, :]
    weights = tl.load(PointWeights + c[:, None] + CHANNELS * c[None, :], channel_mask, 0.)
    dot = tl.dot(residual, weights, out_dtype=tl.float16)
    bias = tl.load(PointBias + c, c < CHANNELS, 0.)
    skip = tl.load(Skip + index, valid, 0.)
    output = gate_activation(dot, bias, skip, residual, TANH_APPROX)
    return output, c, index, valid


@triton.jit
def stencil_gate(X, F, B, Skip, PointWeights, PointBias, Y, W: tl.constexpr, H: tl.constexpr,
                 BM: tl.constexpr, STAGES: tl.constexpr):
    output, _, index, valid = stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias,
                                                 W, H, BM, STAGES, False)
    tl.store(Y + index, output, valid)


@triton.jit
def stencil_gate_fast(X, F, B, Skip, PointWeights, PointBias, Y, W: tl.constexpr, H: tl.constexpr,
                      BM: tl.constexpr, STAGES: tl.constexpr):
    output, _, index, valid = stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias,
                                                 W, H, BM, STAGES, True)
    tl.store(Y + index, output, valid)


@triton.jit
def stencil_gate_project_tile(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                              ProjectWeights, ProjectBias, Y, W: tl.constexpr, H: tl.constexpr,
                              BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr,
                              start=0, end=None, ALIGNED: tl.constexpr = False, CHANNELS: tl.constexpr = 64):
    last, c, index, valid = stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias,
                                              W, H, BM, STAGES, FAST, start, end, ALIGNED, CHANNELS)
    weights = ProjectWeights + c[:, None] + c[None, :] * (4 * CHANNELS)
    channel_mask = (c < CHANNELS)[:, None] & (c < CHANNELS)[None, :]
    acc = tl.dot(tl.load(Stem + index, valid, 0.), tl.load(weights, channel_mask, 0.), out_dtype=tl.float16)
    acc = tl.dot(last, tl.load(weights + CHANNELS, channel_mask, 0.), acc, out_dtype=tl.float16)
    acc = tl.dot(tl.load(First + index, valid, 0.), tl.load(weights + 2 * CHANNELS, channel_mask, 0.), acc, out_dtype=tl.float16)
    acc = tl.dot(tl.load(Relu + index, valid, 0.), tl.load(weights + 3 * CHANNELS, channel_mask, 0.), acc, out_dtype=tl.float16)
    output = (acc.to(tl.float32) + tl.load(ProjectBias + c, c < CHANNELS, 0.)[None, :]).to(tl.float16)
    tl.store(Y + index, output, valid)


@triton.jit
def stencil_gate_project(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                         ProjectWeights, ProjectBias, Y, W: tl.constexpr, H: tl.constexpr,
                         BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    stencil_gate_project_tile(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                              ProjectWeights, ProjectBias, Y, W, H, BM, STAGES, FAST)


@triton.jit
def stencil_gate_c48(X, F, B, Skip, PointWeights, PointBias, Y, W: tl.constexpr, H: tl.constexpr,
                     BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    output, _, index, valid = stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias,
                                                 W, H, BM, STAGES, FAST, CHANNELS=48)
    tl.store(Y + index, output, valid)


@triton.jit
def stencil_gate_project_c48(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                             ProjectWeights, ProjectBias, Y, W: tl.constexpr, H: tl.constexpr,
                             BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    stencil_gate_project_tile(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                              ProjectWeights, ProjectBias, Y, W, H, BM, STAGES, FAST, CHANNELS=48)


@triton.jit
def point_c48_accumulate(activation_low, activation_high, F, acc_low, acc_high,
                         low, high, STRIDE: tl.constexpr):
    # Les coefficients des opérations ponctuelles sont stockés en NK.
    w_low_low = tl.load(F + low[:, None] + low[None, :] * STRIDE)
    w_low_high = tl.load(F + low[:, None] + high[None, :] * STRIDE)
    w_high_low = tl.load(F + high[:, None] + low[None, :] * STRIDE)
    w_high_high = tl.load(F + high[:, None] + high[None, :] * STRIDE)
    acc_low = tl.dot(activation_low, w_low_low, acc_low, out_dtype=tl.float16)
    acc_high = tl.dot(activation_low, w_low_high, acc_high, out_dtype=tl.float16)
    acc_low = tl.dot(activation_high, w_high_low, acc_low, out_dtype=tl.float16)
    acc_high = tl.dot(activation_high, w_high_high, acc_high, out_dtype=tl.float16)
    return acc_low, acc_high


@triton.jit
def gate_c48_split_tile(X, F, B, Skip, PointWeights, PointBias, W: tl.constexpr, H: tl.constexpr,
                        BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    residual_low, residual_high, p, low, high = stencil_c48_split(X, F, B, W, H, BM, STAGES, False)
    acc_low = tl.full((BM, 32), 0, tl.float16)
    acc_high = tl.full((BM, 16), 0, tl.float16)
    dot_low, dot_high = point_c48_accumulate(residual_low, residual_high, PointWeights,
                                             acc_low, acc_high, low, high, 48)
    index = p[:, None] * 48
    valid = (p < W * H)[:, None]
    skip_low = tl.load(Skip + index + low[None, :], valid, 0.)
    skip_high = tl.load(Skip + index + high[None, :], valid, 0.)
    gated_low = gate_activation(dot_low, tl.load(PointBias + low), skip_low, residual_low, FAST)
    gated_high = gate_activation(dot_high, tl.load(PointBias + high), skip_high, residual_high, FAST)
    return gated_low, gated_high, low, high, index, valid


@triton.jit
def stencil_gate_c48_split(X, F, B, Skip, PointWeights, PointBias, Y, W: tl.constexpr, H: tl.constexpr,
                           BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    gated_low, gated_high, low, high, index, valid = gate_c48_split_tile(
        X, F, B, Skip, PointWeights, PointBias, W, H, BM, STAGES, FAST,
    )
    tl.store(Y + index + low[None, :], gated_low, valid)
    tl.store(Y + index + high[None, :], gated_high, valid)


@triton.jit
def stencil_gate_project_c48_split(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                                   ProjectWeights, ProjectBias, Y, W: tl.constexpr, H: tl.constexpr,
                                   BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr):
    last_low, last_high, low, high, index, valid = gate_c48_split_tile(
        X, F, B, Skip, PointWeights, PointBias, W, H, BM, STAGES, FAST,
    )
    index_low = index + low[None, :]
    index_high = index + high[None, :]
    acc_low = tl.full((BM, 32), 0, tl.float16)
    acc_high = tl.full((BM, 16), 0, tl.float16)
    # L'ordre des quatre branches reste stem, dernière porte, premier bloc, ReLU.
    for source in tl.static_range(4):
        if source == 1:
            a_low, a_high = last_low, last_high
        else:
            buffer = (Stem, Stem, First, Relu)[source]
            a_low = tl.load(buffer + index_low, valid, 0.)
            a_high = tl.load(buffer + index_high, valid, 0.)
        acc_low, acc_high = point_c48_accumulate(a_low, a_high, ProjectWeights + source * 48,
                                                acc_low, acc_high, low, high, 192)
    output_low = (acc_low.to(tl.float32) + tl.load(ProjectBias + low)[None, :]).to(tl.float16)
    output_high = (acc_high.to(tl.float32) + tl.load(ProjectBias + high)[None, :]).to(tl.float16)
    tl.store(Y + index_low, output_low, valid)
    tl.store(Y + index_high, output_high, valid)


@triton.jit(do_not_specialize=["start", "end"])
def stencil_gate_rows(X, F, B, Skip, PointWeights, PointBias, Y, start, end, W: tl.constexpr,
                      H: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr, FAST: tl.constexpr,
                      ALIGNED: tl.constexpr):
    if ALIGNED:
        start = tl.multiple_of(start, BM)
    limit = None if ALIGNED else end
    output, _, index, valid = stencil_gate_tile(X, F, B, Skip, PointWeights, PointBias,
                                                 W, H, BM, STAGES, FAST, start, limit, ALIGNED)
    tl.store(Y + index, output, valid)


@triton.jit(do_not_specialize=["start", "end"])
def stencil_gate_project_rows(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                              ProjectWeights, ProjectBias, Y, start, end, W: tl.constexpr,
                              H: tl.constexpr, BM: tl.constexpr, STAGES: tl.constexpr,
                              FAST: tl.constexpr, ALIGNED: tl.constexpr):
    if ALIGNED:
        start = tl.multiple_of(start, BM)
    limit = None if ALIGNED else end
    stencil_gate_project_tile(X, F, B, Skip, PointWeights, PointBias, Stem, First, Relu,
                              ProjectWeights, ProjectBias, Y, W, H, BM, STAGES, FAST, start, limit, ALIGNED)


@triton.jit
def gate(Skip, Residual, F, B, Y, NP: tl.constexpr, BM: tl.constexpr):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, 64)
    index = p[:, None] * 64 + c[None, :]
    residual = tl.load(Residual + index, (p < NP)[:, None], 0.)
    weights = tl.load(F + c[:, None] + 64 * c[None, :])
    dot = tl.dot(residual, weights, out_dtype=tl.float16)
    logit = dot.to(tl.float32) + tl.load(B + c)[None, :]
    skip = tl.load(Skip + index, (p < NP)[:, None], 0.)
    tl.store(Y + index, ((skip.to(tl.float32) + residual.to(tl.float32)) * libdevice.tanh(logit)).to(tl.float16),
             (p < NP)[:, None])


@triton.jit
def project(Stem, Last, First, Relu, F, B, Y, NP: tl.constexpr, BM: tl.constexpr):
    p = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, 64)
    index = p[:, None] * 64 + c[None, :]
    weights = F + c[:, None] + c[None, :] * 256
    acc = tl.full((BM, 64), 0, tl.float16)
    for group in tl.static_range(4):
        source = (Stem, Last, First, Relu)[group]
        a = tl.load(source + index, (p < NP)[:, None], 0.)
        b = tl.load(weights + group * 64)
        acc = tl.dot(a, b, acc, out_dtype=tl.float16)
    tl.store(Y + index, (acc.to(tl.float32) + tl.load(B + c)[None, :]).to(tl.float16), (p < NP)[:, None])
