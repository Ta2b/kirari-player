"""GMFlow of GMFSS Fortuna split as the native one would be (docs/cuda-kernels.md), in PyTorch on the CPU.

Each step is that of a planned kernel: the tensors between two kernels are rounded to the storage format (FP16, or
E4M3 at the input of an FP8 GEMM), the sums are done in f32 or, if the recipe says so, in f16 by packets of k (16 in
FP16, 32 in FP8, like an mma.sync m16n8k16 or m16n8k32 with an f16 accumulator). Window attention, global matching
and global propagation go through key tiles with an online softmax (running maximum and sum, P rounded to FP16
before the product with V), never the whole matrix. The weights are those of flownet.pkl; the "fp32" recipe returns
the original GMFlow up to rounding (checked by gmflow_native_emulate.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

E4M3_MAX = 448.0


@dataclass
class Recipe:
    """The formats of an emulation. storage: fp32 or fp16 between two kernels. conv_acc16, gemm_acc16: sums in
    f16 by packets of k. gemm8: the transformer's projections and MLP in E4M3 (activation scales per tensor,
    weight scales per output channel). conv8: the backbone's and the upsampler's convolutions in E4M3 too. p16: P
    rounded to FP16 before P·V in window attention. flow_pv: "f32" (exact P, flow in f32, CUDA cores) or "f16" (P
    and coordinates in FP16 on the tensor cores) for global matching and propagation. tile: keys per tile of the
    online softmax (0: one-block softmax, like the original)."""

    name: str = "fp32"
    storage: str = "fp32"
    conv_acc16: bool = False
    gemm_acc16: bool = False
    gemm8: bool = False
    conv8: bool = False
    p16: bool = False
    flow_pv: str = "f32"
    tile: int = 0
    scales: dict = field(default_factory=dict)  # GEMM input -> recorded |max| (calibration)
    releve: dict | None = None  # calibration in progress: the |max| values are stored there
    overflows: int = 0  # f16 sums that became infinite
    gemm8_names: tuple = ()  # gemm8 limited to these GEMMs (qkv, merge, mlp1, mlp2); empty: all
    fp8_token: bool = False  # per-token activation scale (and per slice of 128 of K beyond 256)


RECIPES = {
    "fp32": dict(),
    "fp16": dict(storage="fp16", p16=True, tile=64),
    "fp16-acc16": dict(storage="fp16", p16=True, tile=64, conv_acc16=True, gemm_acc16=True),
    "fp16-pv16": dict(storage="fp16", p16=True, tile=64, flow_pv="f16"),
    "fp8-gemm": dict(storage="fp16", p16=True, tile=64, gemm8=True),
    "fp8-gemm-acc16": dict(storage="fp16", p16=True, tile=64, gemm8=True, gemm_acc16=True),
    "fp8-all": dict(storage="fp16", p16=True, tile=64, gemm8=True, conv8=True),
    "fp8-qkv": dict(storage="fp16", p16=True, tile=64, gemm8=True, gemm8_names=("qkv",)),
    "fp8-merge": dict(storage="fp16", p16=True, tile=64, gemm8=True, gemm8_names=("merge",)),
    "fp8-mlp1": dict(storage="fp16", p16=True, tile=64, gemm8=True, gemm8_names=("mlp1",)),
    "fp8-mlp2": dict(storage="fp16", p16=True, tile=64, gemm8=True, gemm8_names=("mlp2",)),
    "fp8-jeton": dict(storage="fp16", p16=True, tile=64, gemm8=True, fp8_token=True),
    "fp8-jeton-mlp": dict(storage="fp16", p16=True, tile=64, gemm8=True, fp8_token=True,
                          gemm8_names=("mlp1", "mlp2")),
}


def recipe(name: str, scales: dict | None = None) -> Recipe:
    return Recipe(name=name, scales=dict(scales or {}), **RECIPES[name])


def stored(x: torch.Tensor, r: Recipe) -> torch.Tensor:
    """The tensor as a kernel writes it to memory."""
    return x.half().float() if r.storage == "fp16" else x


def e4m3(x: torch.Tensor, scale_: torch.Tensor | float) -> torch.Tensor:
    """E4M3 quantisation saturated at 448 (SPAN's kernels clamp before converting), returned as integer values of
    the scale: x ≈ e4m3(x) · scale."""
    return (x / scale_).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _sum_by_packets(a: torch.Tensor, b: torch.Tensor, k: int, r: Recipe) -> torch.Tensor:
    """a [..., K] · b [K, N] with the accumulator in f16, rounded after each packet of k (one mma)."""
    acc = torch.zeros(*a.shape[:-1], b.shape[1])
    for k0 in range(0, a.shape[-1], k):
        acc = (acc + a[..., k0 : k0 + k] @ b[k0 : k0 + k]).half().float()
    r.overflows += int((~torch.isfinite(acc)).sum())
    return acc


def _gemm8_token(x: torch.Tensor, w: torch.Tensor, r: Recipe, acc16: bool) -> torch.Tensor:
    """E4M3 with a per-token scale: the epilogue that writes x holds the whole row (LayerNorm, attention) and knows
    its maximum; in the fused MLP, each slice of 128 of the hidden layer has its own, applied to the slice's
    partial result in f32."""
    step = 128 if x.shape[-1] > 256 else x.shape[-1]
    ceiling = E4M3_MAX / 16 if acc16 else E4M3_MAX
    sw = (w.abs().amax(1).clamp_min(1e-12) / ceiling).view(1, -1)
    wq = e4m3(w, sw.view(-1, 1))
    y = torch.zeros(*x.shape[:-1], w.shape[0])
    for k0 in range(0, x.shape[-1], step):
        xc = x[..., k0 : k0 + step]
        sa = xc.abs().amax(-1, keepdim=True).clamp_min(1e-12) / E4M3_MAX
        part = e4m3(xc, sa)
        part = _sum_by_packets(part, wq[:, k0 : k0 + step].t(), 32, r) if acc16 else part @ wq[:, k0 : k0 + step].t()
        y = y + part * sa
    return y * sw


def gemm(x: torch.Tensor, w: torch.Tensor, r: Recipe, name: str, acc16: bool, fp8: bool) -> torch.Tensor:
    """x [..., K] · w[N, K]ᵀ like a GEMM kernel: inputs in the recipe's format, sum in f32 or in f16."""
    if r.releve is not None:
        r.releve[name] = max(r.releve.get(name, 0.0), float(x.abs().max()))
    if fp8 and r.gemm8_names and not any(name.endswith(n) for n in r.gemm8_names):
        fp8 = False
    if fp8 and r.fp8_token:
        return _gemm8_token(x, w, r, acc16)
    if fp8:
        # Static activation scale (calibration × 1.25 / 448, like SPAN), per-output-channel weights; with an
        # f16 accumulator, weights stored at 448 / 16 at most (SPAN's kAcc16Headroom).
        sa = r.scales.get(name, float(x.abs().max())) * 1.25 / E4M3_MAX
        ceiling = E4M3_MAX / 16 if acc16 else E4M3_MAX
        sw = (w.abs().amax(1).clamp_min(1e-12) / ceiling).view(1, -1)
        xa, wq = e4m3(x, sa), e4m3(w, sw.view(-1, 1))
        y = _sum_by_packets(xa, wq.t(), 32, r) if acc16 else xa @ wq.t()
        return y * sa * sw
    if r.storage == "fp16":
        x, w = x.half().float(), w.half().float()
    return _sum_by_packets(x, w.t(), 16, r) if acc16 else x @ w.t()


def conv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, stride: int, pad: int, r: Recipe,
         name: str) -> torch.Tensor:
    """NCHW convolution by an implicit GEMM: K taken tap by tap (the order of the native slices)."""
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    oh, ow = (h + 2 * pad - kh) // stride + 1, (wd + 2 * pad - kw) // stride + 1
    if not (r.conv_acc16 or r.conv8 or r.releve is not None):
        xs, ws = (x.half().float(), w.half().float()) if r.storage == "fp16" else (x, w)
        y = F.conv2d(xs, ws, None, stride, pad)
    else:
        cols = F.unfold(x, (kh, kw), padding=pad, stride=stride)  # [N, C·kh·kw, L], C first
        cols = cols.view(n, c, kh * kw, -1).permute(0, 3, 2, 1).reshape(n, oh * ow, kh * kw * c)
        wk = w.permute(0, 2, 3, 1).reshape(o, kh * kw * c)
        y = gemm(cols, wk, r, name, r.conv_acc16, r.conv8).permute(0, 2, 1).reshape(n, o, oh, ow)
    return y if b is None else y + b.view(1, -1, 1, 1)


# --- CNN backbone -------------------------------------------------------------------------------------------


def instance_norm(x: torch.Tensor, r: Recipe) -> torch.Tensor:
    """InstanceNorm2d without parameters: the sums Σx and Σx² in f32 (the convolution's epilogue, atomics per
    channel), the normalisation at load by the next kernel."""
    m = x.mean((2, 3), keepdim=True)
    var = (x * x).mean((2, 3), keepdim=True) - m * m
    return (x - m) * torch.rsqrt(var.clamp_min(0) + 1e-5)


def residual_block(x: torch.Tensor, sd: dict, p: str, stride: int, r: Recipe) -> torch.Tensor:
    y = stored(conv(x, sd[p + "conv1.weight"], None, stride, 1, r, p + "conv1"), r)
    y = stored(F.relu(instance_norm(y, r)), r)
    y = stored(conv(y, sd[p + "conv2.weight"], None, 1, 1, r, p + "conv2"), r)
    y = F.relu(instance_norm(y, r))
    if p + "downsample.0.weight" in sd:
        x = stored(conv(x, sd[p + "downsample.0.weight"], sd[p + "downsample.0.bias"], stride, 0, r, p + "ds"), r)
        x = instance_norm(x, r)
    # Block end: an element-wise kernel (norms, sum, Relu), one FP16 write.
    return stored(F.relu(x + y), r)


def backbone(img: torch.Tensor, sd: dict, r: Recipe) -> list[torch.Tensor]:
    """Two-scale CNNEncoder: [1/8, 1/4] (from the coarsest to the finest, like extract_feature)."""
    p = "backbone."
    x = stored(conv(img, sd[p + "conv1.weight"], None, 2, 3, r, p + "conv1"), r)
    x = stored(F.relu(instance_norm(x, r)), r)
    for layer, stride in (("layer1", 1), ("layer2", 2), ("layer3", 1)):
        x = residual_block(x, sd, f"{p}{layer}.0.", stride, r)
        x = residual_block(x, sd, f"{p}{layer}.1.", 1, r)
    x = stored(conv(x, sd[p + "conv2.weight"], sd[p + "conv2.bias"], 1, 0, r, p + "conv2"), r)
    w = sd[p + "trident_conv.weight"]
    return [stored(conv(x, w, None, 2, 1, r, p + "trident2"), r), stored(conv(x, w, None, 1, 1, r, p + "trident1"), r)]


# --- transformer --------------------------------------------------------------------------------------------


def position(h: int, w: int, c: int = 128) -> torch.Tensor:
    """PositionEmbeddingSine normalised over an h × w window: [C, h, w]."""
    y = torch.arange(1, h + 1, dtype=torch.float32).view(h, 1).expand(h, w) / (h + 1e-6) * 2 * math.pi
    x = torch.arange(1, w + 1, dtype=torch.float32).view(1, w).expand(h, w) / (w + 1e-6) * 2 * math.pi
    d = torch.arange(c // 2, dtype=torch.float32)
    d = 10000 ** (2 * (d // 2) / (c // 2))
    px, py = x[..., None] / d, y[..., None] / d
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), -1).flatten(2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), -1).flatten(2)
    return torch.cat((py, px), -1).permute(2, 0, 1)


def add_position(f: torch.Tensor, splits: int, r: Recipe) -> torch.Tensor:
    """The window's position added to each window (epilogue of the kernel that writes f); f [B, C, H, W]."""
    _, c, h, w = f.shape
    pos = stored(position(h // splits, w // splits, c), r).repeat(1, splits, splits)
    return stored(f + pos, r)


def windows(x: torch.Tensor, s: int) -> torch.Tensor:
    """[B, H, W, C] -> [B·s·s, H/s · W/s, C]: what an attention block reads."""
    b, h, w, c = x.shape
    return x.view(b, s, h // s, s, w // s, c).permute(0, 1, 3, 2, 4, 5).reshape(b * s * s, -1, c)


def unwindowed(x: torch.Tensor, s: int, b: int, h: int, w: int) -> torch.Tensor:
    c = x.shape[-1]
    return x.view(b, s, s, h // s, w // s, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


def shifted_mask(h: int, w: int, s: int) -> torch.Tensor:
    """The -100 mask of the shifted windows (Swin): regions compared, once per scale. The native one recomputes it
    on the fly from the row and column indices, without reading it."""
    wh, ww = h // s, w // s
    ry = (torch.arange(h) >= h - wh).long() + (torch.arange(h) >= h - wh // 2).long()
    rx = (torch.arange(w) >= w - ww).long() + (torch.arange(w) >= w - ww // 2).long()
    reg = (ry.view(h, 1) * 3 + rx.view(1, w)).float().view(1, h, w, 1)
    reg = windows(reg, s).squeeze(-1)
    diff = reg.unsqueeze(1) - reg.unsqueeze(2)
    return torch.where(diff != 0, torch.tensor(-100.0), torch.tensor(0.0))


def attention_tiles(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None,
                     r: Recipe, p16: bool) -> torch.Tensor:
    """softmax(q kᵀ / √C + mask) v, FlashAttention style: S of a key tile in f32 (FP16 inputs), running maximum and
    sum, P rounded to FP16 if p16, output divided at the end. q [B, L, C], k [B, M, C], v [B, M, D]."""
    scale_ = q.shape[-1] ** -0.5
    if r.tile <= 0:
        s = q @ k.transpose(1, 2) * scale_
        if mask is not None:
            s = s + mask
        return torch.softmax(s, -1) @ v
    b, n, _ = q.shape
    m = torch.full((b, n, 1), -float("inf"))
    l = torch.zeros(b, n, 1)
    o = torch.zeros(b, n, v.shape[-1])
    for j in range(0, k.shape[1], r.tile):
        s = q @ k[:, j : j + r.tile].transpose(1, 2) * scale_
        if mask is not None:
            s = s + mask[:, :, j : j + r.tile]
        m_new = torch.maximum(m, s.amax(-1, keepdim=True))
        alpha = torch.exp(m - m_new)
        p = torch.exp(s - m_new)
        l = l * alpha + p.sum(-1, keepdim=True)
        pv = p.half().float() if p16 else p
        o = o * alpha + pv @ v[:, j : j + r.tile]
        m = m_new
    return o / l


def layernorm_layer(x: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """LayerNorm over a token's 128 channels, in f32 in the epilogue (the whole row is in the block)."""
    return F.layer_norm(x, (x.shape[-1],), g, b, 1e-5)


def layer(src: torch.Tensor, tgt: torch.Tensor, sd: dict, p: str, splits: int, shifted: bool, h: int, w: int,
           mask: torch.Tensor | None, r: Recipe, ffn: bool) -> torch.Tensor:
    """TransformerLayer: projections (one QKV GEMM), fused window attention, merge + LayerNorm, then fused MLP
    (256 -> 1024 -> 128, GELU, LayerNorm); src, tgt [B, H·W, C]."""
    b, _, c = src.shape
    acc, g8 = r.gemm_acc16, r.gemm8
    q = stored(gemm(src, sd[p + "q_proj.weight"], r, p + "qkv", acc, g8), r)
    k = stored(gemm(tgt, sd[p + "k_proj.weight"], r, p + "qkv", acc, g8), r)
    v = stored(gemm(tgt, sd[p + "v_proj.weight"], r, p + "qkv", acc, g8), r)
    if splits > 1:
        sh, sw = (h // splits // 2, w // splits // 2) if shifted else (0, 0)
        q, k, v = (windows(torch.roll(t.view(b, h, w, c), (-sh, -sw), (1, 2)), splits) for t in (q, k, v))
        mq = mask.repeat(b, 1, 1) if shifted else None
        o = attention_tiles(q, k, v, mq, r, r.p16)
        o = torch.roll(unwindowed(o, splits, b, h, w), (sh, sw), (1, 2)).reshape(b, h * w, c)
    else:
        o = attention_tiles(q, k, v, None, r, r.p16)
    o = stored(o, r)  # attention output, fusion input (in the same kernel if the fusion is there)
    msg = layernorm_layer(gemm(o, sd[p + "merge.weight"], r, p + "merge", acc, g8), sd[p + "norm1.weight"],
                           sd[p + "norm1.bias"])
    msg = stored(msg, r)
    if ffn:
        cat = torch.cat([src, msg], -1)
        hid = stored(F.gelu(gemm(cat, sd[p + "mlp.0.weight"], r, p + "mlp1", acc, g8)), r)
        msg = layernorm_layer(gemm(hid, sd[p + "mlp.2.weight"], r, p + "mlp2", acc, g8), sd[p + "norm2.weight"],
                               sd[p + "norm2.bias"])
    return stored(src + msg, r)


def transformer(f0: torch.Tensor, f1: torch.Tensor, sd: dict, splits: int, r: Recipe):
    b, c, h, w = f0.shape
    a0 = torch.cat([f0, f1], 0).flatten(2).transpose(1, 2)
    mask = shifted_mask(h, w, splits) if splits > 1 else None
    for i in range(6):
        p = f"transformer.layers.{i}."
        shifted = i % 2 == 1
        # The cross-attention's target is the other half of the batch as it entered the block.
        a1 = torch.cat(a0.chunk(2, 0)[::-1], 0)
        a0 = layer(a0, a0, sd, p + "self_attn.", splits, shifted, h, w, mask, r, ffn=False)
        a0 = layer(a0, a1, sd, p + "cross_attn_ffn.", splits, shifted, h, w, mask, r, ffn=True)
    g0, g1 = a0.chunk(2, 0)
    return (g0.transpose(1, 2).reshape(b, c, h, w), g1.transpose(1, 2).reshape(b, c, h, w))


# --- matching, propagation, upsampling ----------------------------------------------------------------


def grid(b: int, h: int, w: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return torch.stack([xs, ys], 0).unsqueeze(0).expand(b, 2, h, w)


def softmax_values(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, r: Recipe) -> torch.Tensor:
    """softmax(q kᵀ/√C) · v when v is a flow or coordinates (2 channels): exact P and v in f32 (CUDA cores) or P and
    v in FP16 (tensor cores, flow_pv = f16)."""
    if r.flow_pv == "f16":
        return attention_tiles(q, k, v.half().float(), None, r, True)
    return attention_tiles(q, k, v, None, r, False)


def global_matching(f0: torch.Tensor, f1: torch.Tensor, r: Recipe) -> torch.Tensor:
    """Bidirectional global_correlation_softmax: the softmax of the rows of f0·f1ᵀ then that of its columns, each by
    a fused pass (the correlation recomputed, never stored); returns [2B, 2, H, W]."""
    b, c, h, w = f0.shape
    t0, t1 = f0.flatten(2).transpose(1, 2), f1.flatten(2).transpose(1, 2)
    coords = grid(b, h, w).flatten(2).transpose(1, 2)
    forward = softmax_values(t0, t1, coords, r)
    backward = softmax_values(t1, t0, coords, r)
    corr = torch.cat([forward, backward], 0).transpose(1, 2).reshape(2 * b, 2, h, w)
    return corr - grid(2 * b, h, w)


def local_matching(f0: torch.Tensor, f1: torch.Tensor, radius: int) -> torch.Tensor:
    """local_correlation_softmax: (2r+1)² products per pixel, masked outside the image; one tile + halo kernel."""
    b, c, h, w = f0.shape
    side = 2 * radius + 1
    pad = F.pad(f1, (radius,) * 4)
    corr = torch.stack([(f0 * pad[:, :, dy : dy + h, dx : dx + w]).sum(1) for dy in range(side) for dx in range(side)],
                       -1) / c**0.5
    dys, dxs = torch.meshgrid(torch.arange(-radius, radius + 1), torch.arange(-radius, radius + 1), indexing="ij")
    ys, xs = torch.arange(h).view(h, 1, 1), torch.arange(w).view(1, w, 1)
    ok = ((ys + dys.reshape(1, 1, -1)) >= 0) & ((ys + dys.reshape(1, 1, -1)) < h)
    ok = ok & ((xs + dxs.reshape(1, 1, -1)) >= 0) & ((xs + dxs.reshape(1, 1, -1)) < w)
    corr = corr.masked_fill(~ok.unsqueeze(0), -1e9)
    p = torch.softmax(corr, -1)
    off = torch.stack([dxs.reshape(-1), dys.reshape(-1)], 0).float()  # [2, 81]
    return torch.einsum("bhwk,ck->bchw", p, off)


def warped(f: torch.Tensor, flow: torch.Tensor, r: Recipe) -> torch.Tensor:
    """flow_warp: bilinear read of f at (pixel + flow), zeros outside the image; grid in f32."""
    b, c, h, w = f.shape
    g = grid(b, h, w) + flow
    gx = 2 * g[:, 0] / (w - 1) - 1
    gy = 2 * g[:, 1] / (h - 1) - 1
    out = F.grid_sample(f, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=True)
    return stored(out, r)


def propagation(f: torch.Tensor, flow: torch.Tensor, sd: dict, radius: int, r: Recipe) -> torch.Tensor:
    """FeatureFlowAttention: global (radius < 0; k = k_proj(q_proj(f)), both matrices fused into one at load) or
    3 × 3 window (k = k_proj(f), zeros outside the image, unmasked)."""
    b, c, h, w = f.shape
    p = "feature_flow_attn."
    t = f.flatten(2).transpose(1, 2)
    wq, bq, wk, bk = (sd[p + n] for n in ("q_proj.weight", "q_proj.bias", "k_proj.weight", "k_proj.bias"))
    q = stored(gemm(t, wq, r, p + "q", r.gemm_acc16, False) + bq, r)
    if radius < 0:
        wkq, bkq = wk @ wq, wk @ bq + bk
        k = stored(gemm(t, wkq, r, p + "kq", r.gemm_acc16, False) + bkq, r)
        v = flow.flatten(2).transpose(1, 2)
        return softmax_values(q, k, v, r).transpose(1, 2).reshape(b, 2, h, w)
    k = stored(gemm(t, wk, r, p + "k", r.gemm_acc16, False) + bk, r).transpose(1, 2).reshape(b, c, h, w)
    side = 2 * radius + 1
    kw = F.unfold(k, side, padding=radius).view(b, c, side * side, h * w)
    fw = F.unfold(flow, side, padding=radius).view(b, 2, side * side, h * w)
    s = torch.einsum("blc,bckl->blk", q, kw) / c**0.5
    pr = torch.softmax(s, -1)
    return torch.einsum("blk,bckl->bcl", pr, fw).reshape(b, 2, h, w)


def upscales(flow: torch.Tensor, f: torch.Tensor, sd: dict, r: Recipe, factor: int = 4) -> torch.Tensor:
    """Convex ×4 upsampling: 3 × 3 conv (130 -> 256, Relu) then 1 × 1 (256 -> 144), softmax over 9 neighbours per
    sub-pixel, weighted sum of the ×4 flow (zeros outside the image). The flow stays in f32 outside the convolution."""
    b, _, h, w = flow.shape
    x = torch.cat([stored(flow, r), f], 1)
    m = stored(F.relu(conv(x, sd["upsampler.0.weight"], sd["upsampler.0.bias"], 1, 1, r, "up0")), r)
    m = conv(m, sd["upsampler.2.weight"], sd["upsampler.2.bias"], 1, 0, r, "up2")
    m = torch.softmax(stored(m, r).view(b, 1, 9, factor, factor, h, w), 2)
    up = F.unfold(factor * flow, [3, 3], padding=1).view(b, 2, 9, 1, 1, h, w)
    up = (m * up).sum(2).permute(0, 1, 4, 2, 5, 3)
    return up.reshape(b, 2, factor * h, factor * w)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
GAP = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.inference_mode()
def gmflow(img0: torch.Tensor, img1: torch.Tensor, sd: dict, r: Recipe) -> torch.Tensor:
    """GMFlow(img0, img1, pred_bidir_flow=True) split: returns [2B, 2, H, W] (0 -> 1 then 1 -> 0), in f32."""
    x = stored((torch.cat([img0, img1], 0) - MEAN) / GAP, r)
    coarse, end = backbone(x, sd, r)
    b = img0.shape[0]
    # Scale 1/8: 2 × 2 windows, global matching, global propagation.
    f0, f1 = coarse[:b], coarse[b:]
    f0, f1 = add_position(f0, 2, r), add_position(f1, 2, r)
    f0, f1 = transformer(f0, f1, sd, 2, r)
    flow = global_matching(f0, f1, r)
    flow = propagation(torch.cat([f0, f1], 0), flow, sd, -1, r)
    # Scale 1/4: both directions in a batch, f1 warped by the ×2 flow, 8 × 8 windows, local matching r = 4.
    f0, f1 = torch.cat([end[:b], end[b:]], 0), torch.cat([end[b:], end[:b]], 0)
    flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2
    f1 = warped(f1, flow, r)
    f0, f1 = add_position(f0, 8, r), add_position(f1, 8, r)
    f0, f1 = transformer(f0, f1, sd, 8, r)
    flow = flow + local_matching(f0, f1, 4)
    flow = propagation(f0, flow, sd, 1, r)
    return upscales(flow, f0, sd, r)
