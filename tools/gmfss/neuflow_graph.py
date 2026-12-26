"""NeuFlow v2 (arXiv 2408.10161, neufieldrobotics/NeuFlow_v2, Apache 2.0) in GMFlow's place in GMFSS, written
for the export (export_gmfss.py, --neuflow): both directions of the motion in one pass, the batch
normalisations folded into the convolutions that they follow, the sizes read in the graph.

What a second pass on the swapped images would compute is already there: the backbone sees one image at a time,
the cross attention is the same for both, and the merges, the refinements and the upsampler see one direction
at a time. The names of the parameters are those of the published weights, which the native kernels read
(src/onnx/neuflow_native.h); a linear layer keeps its weight as the product takes it, [inputs][outputs].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FEATURES, CONTEXT = 128, 64  # of each of the two scales, a sixteenth and an eighth
TOKENS = FEATURES + CONTEXT
RADIUS = 4
CORRELATIONS = (2 * RADIUS + 1) ** 2
ITERATIONS_16, ITERATIONS_8 = 1, 8  # the defaults of the published code
FACTOR = 8  # of the upsampler


def conv(cin, cout, kernel=3, stride=1, padding=1, bias=True):
    return nn.Conv2d(cin, cout, kernel, stride, padding, bias=bias)


class Pair(nn.Module):
    """Two convolutions, each with its LeakyReLU."""

    def __init__(self, cin, cout, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = conv(cin, cout, kernel, stride, padding)
        self.conv2 = conv(cout, cout)

    def forward(self, x):
        return F.leaky_relu(self.conv2(F.leaky_relu(self.conv1(x), 0.1)), 0.1)


class Merge(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = conv(cin, cout, bias=False)
        self.conv2 = conv(cout, cout)

    def forward(self, x):
        return self.conv2(F.gelu(self.conv1(x)))


class Linear(nn.Module):
    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cin, cout))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None

    def forward(self, x):
        x = x @ self.weight
        return x if self.bias is None else x + self.bias


class Attention(nn.Module):
    """A layer of the cross attention: a single head, then the MLP on [token, message]."""

    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = (Linear(TOKENS, TOKENS) for _ in range(3))
        self.merge = Linear(TOKENS, TOKENS)
        self.norm1, self.norm2 = nn.LayerNorm(TOKENS), nn.LayerNorm(TOKENS)
        self.mlp1 = Linear(2 * TOKENS, 2 * TOKENS, bias=False)
        self.mlp2 = Linear(2 * TOKENS, TOKENS, bias=False)

    def forward(self, tokens, others):
        q, k, v = self.q_proj(tokens), self.k_proj(others), self.v_proj(others)
        weights = torch.softmax(q @ k.transpose(1, 2) / TOKENS**0.5, -1)
        message = self.norm1(self.merge(weights @ v))
        return tokens + self.norm2(self.mlp2(F.gelu(self.mlp1(torch.cat([tokens, message], -1)))))


class Refine(nn.Module):
    """One refinement: the correlations around the flow, the context, what the previous one left and the flow."""

    def __init__(self, inner):
        super().__init__()
        self.conv1 = conv(CORRELATIONS + 2 * CONTEXT + 2 + 1, 2 * CONTEXT, bias=False)
        self.conv2 = conv(2 * CONTEXT, inner, bias=False)
        self.layers = nn.ModuleList(conv(inner, inner, bias=False) for _ in range(5))
        self.conv3 = conv(inner, CONTEXT + 2)

    def forward(self, correlations, context, state, flow):
        radius = torch.full_like(flow[:, :1], RADIUS)
        x = torch.cat([correlations, context, state, flow.to(state.dtype), radius.to(state.dtype)], 1)
        for layer in (self.conv1, self.conv2, *self.layers):
            x = F.leaky_relu(layer(x), 0.1)
        x = self.conv3(x)
        return x[:, 2:].clamp(-4.0, 4.0), flow + x[:, :2].float()


def pixels(like):
    """[1, 2, H, W] FP32: the column, then the row of each pixel."""
    h, w = like.shape[2], like.shape[3]
    # Counted in integers: the Vulkan engine reads the sizes of an image as such.
    x = torch.arange(w, device=like.device).float().view(1, 1, 1, -1).repeat(1, 1, h, 1)
    y = torch.arange(h, device=like.device).float().view(1, 1, -1, 1).repeat(1, 1, 1, w)
    return torch.cat([x, y], 1)


def swapped(both):
    first, second = both.chunk(2, 0)
    return torch.cat([second, first], 0)


def tokens_of(planes):
    return planes.flatten(2).transpose(1, 2)


def correlations_of(first, second):
    """Every pixel of the one against every pixel of the other: [B · HW, 1, H, W] FP32."""
    b, c, h, w = first.shape
    volume = tokens_of(first).float() @ second.flatten(2).float() / c**0.5
    return volume.reshape(b * h * w, 1, h, w)


def look_up(volume, flow):
    """The 81 correlations around where the flow leads, bilinear, zero outside the image. The first index is the
    column's shift, the second the row's, as in the published code. The grid is in FP32."""
    b, _, h, w = flow.shape
    centre = (pixels(flow) + flow).permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
    shift = torch.arange(-RADIUS, RADIUS + 1, device=flow.device, dtype=torch.float32)
    side = 2 * RADIUS + 1
    shifts = torch.stack([shift.view(-1, 1).repeat(1, side), shift.view(1, -1).repeat(side, 1)], -1)
    at = centre + shifts[None]
    grid = torch.stack([2 * at[..., 0] / (w - 1) - 1, 2 * at[..., 1] / (h - 1) - 1], -1)
    out = F.grid_sample(volume, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return out.reshape(b, h, w, side * side).permute(0, 3, 1, 2)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_8_1 = Pair(3, 2 * FEATURES, 8, 4, 2)
        self.block_8_2 = Pair(3, FEATURES, 6, 2, 2)
        self.block_cat_8 = Pair(3 * FEATURES, TOKENS)
        self.block_16_1 = Pair(3, FEATURES, 6, 2, 2)
        self.block_8_16 = Pair(TOKENS, FEATURES, 6, 2, 2)
        self.block_cat_16 = Pair(2 * FEATURES, TOKENS - 2)

    def forward(self, image):
        half = F.avg_pool2d(image, 2)
        quarter = F.avg_pool2d(half, 2)
        eighth = self.block_cat_8(torch.cat([self.block_8_1(half), self.block_8_2(quarter)], 1))
        sixteenth = self.block_cat_16(
            torch.cat([self.block_16_1(F.avg_pool2d(quarter, 2)), self.block_8_16(eighth)], 1))
        h, w = sixteenth.shape[2], sixteenth.shape[3]
        at = pixels(sixteenth)
        place = torch.cat([at[:, 1:] - h / 2, at[:, :1] - w / 2], 1).to(image.dtype).repeat(image.shape[0], 1, 1, 1)
        return torch.cat([sixteenth, place], 1), eighth


class Upsampler(nn.Module):
    """The flow at the size of the images: each pixel mixes the nine flows around its cell."""

    def __init__(self):
        super().__init__()
        self.conv1 = conv(2 + FEATURES, 256)
        self.conv2 = conv(256, 512)
        self.conv3 = conv(512, FACTOR * FACTOR * 9, 1, 1, 0)

    def forward(self, features, flow):
        x = F.relu(self.conv1(torch.cat([flow.to(features.dtype), features], 1)))
        mask = self.conv3(F.relu(self.conv2(x))).float()
        b, _, h, w = flow.shape
        mask = torch.softmax(mask.view(b, 1, 9, FACTOR, FACTOR, h, w), 2)
        padded = F.pad(flow, (1, 1, 1, 1))
        around = torch.stack([padded[:, :, y : y + h, x : x + w] for y in range(3) for x in range(3)], 2)
        out = (mask * around.view(b, 2, 9, 1, 1, h, w)).sum(2)
        return out.permute(0, 1, 4, 2, 5, 3).reshape(b, 2, FACTOR * h, FACTOR * w) * FACTOR


class NeuFlow(nn.Module):
    def __init__(self, iterations=ITERATIONS_8):
        super().__init__()
        self.iterations = iterations
        self.backbone = Backbone()
        self.attention = nn.ModuleList(Attention() for _ in range(2))
        self.scale = nn.Parameter(torch.ones(1, TOKENS, 1, 1))  # the normalisation after the attention
        self.offset = nn.Parameter(torch.zeros(1, TOKENS, 1, 1))
        self.merge_s8 = Merge(2 * FEATURES, FEATURES)
        self.context_merge_s8 = Merge(2 * CONTEXT, CONTEXT)
        self.refine_s16 = Refine(128)
        self.refine_s8 = Refine(96)
        self.conv_s8 = Pair(3, FEATURES, 8, 8, 0)
        self.upsample_s8 = Upsampler()

    def forward(self, img0, img1, pred_bidir_flow=False):
        """The images in [0, 1]; the flow from the first to the second in pixels, with pred_bidir_flow the one back too."""
        images = torch.cat([img0, img1], 0)
        coarse, fine = self.backbone(images)
        b, c, h, w = coarse.shape
        tokens = tokens_of(coarse)
        for layer in self.attention:
            tokens = layer(tokens, swapped(tokens))
        coarse = tokens.transpose(1, 2).reshape(b, c, h, w) * self.scale + self.offset
        context, coarse = F.relu(coarse[:, :CONTEXT]), coarse[:, CONTEXT:]
        volume = correlations_of(coarse, swapped(coarse))
        chosen = torch.softmax(volume.reshape(b, h * w, h * w), -1)
        at = pixels(coarse)
        flow = (chosen @ tokens_of(at)).transpose(1, 2).reshape(b, 2, h, w) - at
        state = torch.zeros_like(context)
        for _ in range(ITERATIONS_16):
            found = look_up(volume, flow).to(state.dtype)
            state, flow = self.refine_s16(found, context, state, flow)

        def twice(x):
            return F.interpolate(x, scale_factor=2, mode="nearest")

        flow = twice(flow) * 2
        fine_context = F.relu(fine[:, :CONTEXT])
        fine = self.merge_s8(torch.cat([fine[:, CONTEXT:], twice(coarse)], 1))
        context = self.context_merge_s8(torch.cat([fine_context, twice(context)], 1))
        volume = correlations_of(fine, swapped(fine))
        state = torch.zeros_like(context)
        for _ in range(self.iterations):
            found = look_up(volume, flow).to(state.dtype)
            state, flow = self.refine_s8(found, context, state, flow)
        both = self.upsample_s8(self.conv_s8(images), flow).to(img0.dtype)
        return both if pred_bidir_flow else both[:1]


# --- Published weights ---


def folded(weights, conv_name, norm_name):
    """A convolution without bias and the batch normalisation behind it, as one: weight, bias."""
    gain = weights[f"{norm_name}.weight"] / torch.sqrt(weights[f"{norm_name}.running_var"] + 1e-5)
    weight = weights[f"{conv_name}.weight"] * gain.view(-1, 1, 1, 1)
    return weight, weights[f"{norm_name}.bias"] - weights[f"{norm_name}.running_mean"] * gain


def load_neuflow(weights, iterations=ITERATIONS_8):
    """The network from the state of the published one ("neuflow_sintel.pth")."""
    state = {}
    for name in ("backbone.block_8_1", "backbone.block_8_2", "backbone.block_cat_8", "backbone.block_16_1",
                 "backbone.block_8_16", "backbone.block_cat_16", "conv_s8"):
        for i in (1, 2):
            state[f"{name}.conv{i}.weight"], state[f"{name}.conv{i}.bias"] = folded(
                weights, f"{name}.conv{i}", f"{name}.norm{i}")
    for name in ("merge_s8", "context_merge_s8"):
        state[f"{name}.conv1.weight"] = weights[f"{name}.0.weight"]
        state[f"{name}.conv2.weight"], state[f"{name}.conv2.bias"] = folded(weights, f"{name}.2", f"{name}.3")
    for i in range(2):
        old, new = f"cross_attn_s16.layers.{i}", f"attention.{i}"
        for name, source in (("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"), ("merge", "merge"),
                             ("mlp1", "mlp.0"), ("mlp2", "mlp.2")):
            state[f"{new}.{name}.weight"] = weights[f"{old}.{source}.weight"].T.contiguous()
            if not name.startswith("mlp"):
                state[f"{new}.{name}.bias"] = weights[f"{old}.{source}.bias"]
        for name in ("norm1", "norm2"):
            for part in ("weight", "bias"):
                state[f"{new}.{name}.{part}"] = weights[f"{old}.{name}.{part}"]
    gain = weights["cross_attn_s16.norm.weight"] / torch.sqrt(weights["cross_attn_s16.norm.running_var"] + 1e-5)
    state["scale"] = gain.view(1, -1, 1, 1)
    state["offset"] = (weights["cross_attn_s16.norm.bias"]
                       - weights["cross_attn_s16.norm.running_mean"] * gain).view(1, -1, 1, 1)
    for scale in ("s16", "s8"):
        for new, old in (("conv1", "conv1.conv"), ("conv2", "conv2.conv"), ("conv3", "conv3"),
                         *((f"layers.{i}", f"conv_layers.{i}.conv") for i in range(5))):
            state[f"refine_{scale}.{new}.weight"] = weights[f"refine_{scale}.{old}.weight"]
        state[f"refine_{scale}.conv3.bias"] = weights[f"refine_{scale}.conv3.bias"]
    for i in (1, 2, 3):
        for part in ("weight", "bias"):
            state[f"upsample_s8.conv{i}.{part}"] = weights[f"upsample_s8.conv{i}.{part}"]
    net = NeuFlow(iterations)
    net.load_state_dict(state)
    return net.eval()
