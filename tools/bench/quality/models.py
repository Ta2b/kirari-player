"""The player's networks under ONNX Runtime, fed the way the player feeds them.

  SPAN (×2 upscaling)        one RGB input 1 × 3 × H × W;
  RIFE                       one input of 11 planes (v1) or 7 (v2): src/kernels/spec/rife.h;
  DistilDRBA                 two inputs of 7 planes, pair01 and pair12: src/kernels/spec/distil_drba.h.

A network is opened as shipped (FP16) or as the FP32 reference (fp32.py). On the processor, ONNX Runtime stores
FP16 tensors in half precision but does each layer's sums in FP32: the "shipped against FP32" measurement is
therefore a floor of what an engine that also sums in FP16 (CUDA, Vulkan) loses. RIFE's warp grid enters in FP32,
as the player's kernels compute it (fp32.split_grid).
"""
import os
import time

import numpy as np

RIFE_ALIGN = 32  # kRifeAlign
DRBA_ALIGN = 64  # kDrbaAlign; twice as much for an export at scale 0.5 ("_s05")


def _session(model, provider):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
    return ort.InferenceSession(model, so, providers=providers)


def session(path, provider="cpu"):
    """The file as is (also used by span_flicker.py)."""
    return _session(path, provider)


def pad(img, align):
    """The image centred in a tensor at a multiple of align, black edges: rife_window (left and top edges even).
    Returns the tensor and the window (top, left)."""
    _, h, w = img.shape
    ph, pw = (h + align - 1) // align * align, (w + align - 1) // align * align
    top, left = ((ph - h) // 2) & ~1, ((pw - w) // 2) & ~1
    out = np.zeros((3, ph, pw), np.float32)
    out[:, top:top + h, left:left + w] = img
    return out, (top, left)


def rife_input(a, b, t, planes):
    """The player's rife_input on two already padded frames: 7 planes, or 11 with v1's grid."""
    _, h, w = a.shape
    x = np.empty((1, planes, h, w), np.float32)
    x[0, 0:3], x[0, 3:6], x[0, 6] = a, b, t
    if planes == 11:
        xs = 2.0 * np.arange(w, dtype=np.float32) / (w - 1) - 1.0
        ys = 2.0 * np.arange(h, dtype=np.float32) / (h - 1) - 1.0
        x[0, 7], x[0, 8] = xs[None, :], ys[:, None]
        x[0, 9], x[0, 10] = 2.0 / (w - 1), 2.0 / (h - 1)
    return x


def rife_feeds(sess, x):
    """The inputs of an FP16 RIFE for x (rife_input): the frames in FP16, the grid in FP32 where the graph takes it
    apart (fp32.split_grid)."""
    first, *grid = [i.name for i in sess.get_inputs()]
    return {first: x.astype(np.float16), **dict(zip(grid, (x[:, 7:9], x[:, 9:11])))}


class Network:
    """An open network: kind is "span", "rife" or "drba"; seconds accumulates ONNX Runtime's time."""

    def __init__(self, path, reference=False, provider="cpu"):
        self.name = os.path.basename(path)
        if reference:
            import fp32  # here only: span_flicker.py opens a network without the onnx package

            self.sess = _session(fp32.promoted_bytes(path), provider)
        else:
            self.sess = _session(path, provider)
        self.inputs = self.sess.get_inputs()
        self.dtype = np.float16 if "float16" in self.inputs[0].type else np.float32
        planes = self.inputs[0].shape[1]
        if planes == 11 and self.dtype == np.float16:
            import fp32
            import onnx

            self.sess = _session(fp32.split_grid(onnx.load(path)).SerializeToString(), provider)
        if len(self.inputs) == 2 and planes == 7:
            self.kind = "drba"
        elif len(self.inputs) == 1 and planes in (7, 11):
            self.kind = "rife"
        elif len(self.inputs) == 1 and planes == 3:
            self.kind = "span"
        else:
            raise SystemExit(f"{path}: neither SPAN (3 planes), nor RIFE (7 or 11), nor DistilDRBA (two inputs of 7)")
        self.planes = planes
        self.align = RIFE_ALIGN if self.kind == "rife" else DRBA_ALIGN * (2 if "_s05" in self.name else 1)
        self.seconds, self.runs = 0.0, 0

    def _run(self, feeds):
        if self.kind == "rife" and self.planes == 11 and self.dtype == np.float16:
            feeds = rife_feeds(self.sess, next(iter(feeds.values())))
        else:
            feeds = {k: v.astype(self.dtype) for k, v in feeds.items()}
        start = time.perf_counter()
        out = self.sess.run(None, feeds)[0]
        self.seconds += time.perf_counter() - start
        self.runs += 1
        return np.clip(out[0].astype(np.float32), 0.0, 1.0)

    def upscale(self, img):
        return self._run({self.inputs[0].name: img[None]})

    def middle(self, win):
        """The middle frame of win[0] and win[2] (the real one is win[1]). DistilDRBA also receives win[4],
        centred on win[2] like drba_call(0.5): u = 0.25."""
        _, h, w = win[0].shape
        (a, (top, left)), (b, _), (c, _) = (pad(win[i], self.align) for i in (0, 2, 4))
        if self.kind == "drba":
            feeds = {self.inputs[0].name: rife_input(a, b, 0.25, 7), self.inputs[1].name: rife_input(b, c, 0.25, 7)}
        else:
            feeds = {self.inputs[0].name: rife_input(a, b, 0.5, self.planes)}
        return self._run(feeds)[:3, top:top + h, left:left + w]

    def ms(self):
        return 1000.0 * self.seconds / max(1, self.runs)
