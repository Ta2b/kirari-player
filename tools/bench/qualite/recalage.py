"""Alignment of a pair of frames by a flow, for the flicker measurement (scintillement.py).

  luma      BT.709 luminance in 8-bit levels;
  Sampler   bilinear read at the same points of several images (indices and weights computed once);
  scale     bilinear upscaling of a field (a flow, the NVOF grid), axis by axis;
  Aligned   a pair aligned towards its middle, its "inside the image" mask, and the overall sub-pixel correction
            (global Lucas-Kanade) that catches a slow pan the flow did not see.
"""
import functools

import numpy as np


def luma(rgb):
    """BT.709 luminance in 8-bit levels, from an H × W × 3 image in uint8 or uint16 or 3 × H × W in [0, 1]."""
    if rgb.ndim == 3 and rgb.shape[-1] == 3:
        y = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        return y / 257.0 if rgb.dtype == np.uint16 else y
    return 255.0 * (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def box(img, r=1):
    """(2r + 1) × (2r + 1) mean, edges repeated."""
    p = np.pad(img, r, mode="edge").astype(np.float64)
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = 2 * r + 1
    h, w = img.shape
    return ((c[n:n + h, n:n + w] - c[:h, n:n + w] - c[n:n + h, :w] + c[:h, :w]) / (n * n)).astype(np.float32)


class Sampler:
    """Bilinear read at points (x, y) of H × W images, edges repeated. Indices and weights are computed once, then
    serve each image read at the same points (the source and all the outputs)."""

    def __init__(self, x, y, h, w):
        x, y = np.clip(x, 0, w - 1).astype(np.float32), np.clip(y, 0, h - 1).astype(np.float32)
        x0, y0 = np.minimum(x.astype(np.int32), max(w - 2, 0)), np.minimum(y.astype(np.int32), max(h - 2, 0))
        self.ax = (x - x0.astype(np.float32)).ravel()
        self.ay = (y - y0.astype(np.float32)).ravel()
        self.idx = (y0.astype(np.intp) * w + x0).ravel()
        self.shape, self.dx, self.dy = x.shape, int(w > 1), w if h > 1 else 0

    def __call__(self, img):
        f = np.ascontiguousarray(img, np.float32).ravel()
        # The four neighbours: the same index array in the image shifted by one pixel, one line, or both.
        p00, p01 = f.take(self.idx), f[self.dx:].take(self.idx)
        p10, p11 = f[self.dy:].take(self.idx), f[self.dy + self.dx:].take(self.idx)
        top = p00 + (p01 - p00) * self.ax
        return (top + (p10 + (p11 - p10) * self.ax - top) * self.ay).reshape(self.shape)


def sample(img, x, y):
    """Bilinear read of img (H × W) at points (x, y), edges repeated."""
    return Sampler(x, y, *img.shape)(img)


@functools.lru_cache(maxsize=4)
def grid(h, w):
    """The (x, y) coordinates of each pixel, read-only (shared between pairs)."""
    g = np.mgrid[0:h, 0:w].astype(np.float32)[::-1]
    g.setflags(write=False)
    return g


def _axis(n_out, n_in, step):
    pos = (np.arange(n_out, dtype=np.float64) + 0.5) * (1.0 / step if step else n_in / n_out) - 0.5
    pos = np.clip(pos, 0, n_in - 1)
    i0 = np.minimum(pos.astype(np.intp), max(n_in - 2, 0))
    return i0, np.minimum(i0 + 1, n_in - 1), (pos - i0).astype(np.float32)


def scale(field, w, h, step=None):
    """A C × h0 × w0 field bilinearly to C × h × w (half-pixel centres), axis by axis. A flow keeps its units: to be
    multiplied. step: one field point per step × step pixels (the NVOF grid, whose last block, for a size that is
    not a multiple of it, overflows the image); otherwise the field covers the image."""
    _, h0, w0 = field.shape
    x0, x1, fx = _axis(w, w0, step)
    y0, y1, fy = _axis(h, h0, step)
    rows = field[:, :, x0] * (1 - fx) + field[:, :, x1] * fx
    return (rows[:, y0, :] * (1 - fy)[:, None] + rows[:, y1, :] * fy[:, None]).astype(np.float32)


class Aligned:
    """An aligned pair: warp(N, fa) against warp(N + 1, fb); a missing fb is the identity."""

    def __init__(self, fa, fb, coherent=None):
        _, h, w = fa.shape
        gx, gy = grid(h, w)
        self.a = (gx + fa[0], gy + fa[1])
        self.b = (gx + fb[0], gy + fb[1]) if fb is not None else None
        self.coherent = coherent
        self.readers = None
        self._bounds()

    def _bounds(self):
        h, w = self.a[0].shape
        inside = np.ones((h, w), bool)
        for x, y in (self.a, self.b) if self.b else (self.a,):
            inside &= (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        self.inside = inside if self.coherent is None else inside & self.coherent

    def pair(self, ya, yb):
        if self.readers is None:
            h, w = self.a[0].shape
            self.readers = (Sampler(*self.a, h, w), Sampler(*self.b, h, w) if self.b else None)
        sa, sb = self.readers
        return sa(ya), (sb(yb) if sb else yb)

    def refine(self, ya, yb, steps=4, step=2):
        """Corrects the flow by an overall sub-pixel translation, through global Lucas-Kanade on the source (one
        point per step × step), each frame taking half of the correction. RIFE ignores motions of less than one
        pixel per frame and NVOF works at a quarter of a pixel: on a slow pan, the rest of the offset would
        otherwise count as flicker. Returns the added translation (x, y)."""
        total = np.zeros(2)
        for _ in range(steps):
            sub = (slice(None, None, step), slice(None, None, step))
            ra = sample(ya, self.a[0][sub], self.a[1][sub])
            rb = sample(yb, self.b[0][sub], self.b[1][sub]) if self.b else yb[sub]
            r = ra - rb
            gy, gx = np.gradient(0.5 * (ra + rb), step)
            m = self.inside[sub] & (np.abs(r) < 30.0)  # occlusions and cuts do not pull the solution
            gx, gy, r = gx[m], gy[m], r[m]
            mat = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]], np.float64)
            if r.size < 64 or np.linalg.det(mat) < 1e-6 * max(1.0, np.trace(mat)) ** 2:
                break  # flat image or strokes in a single direction: the translation is not determined
            d = np.clip(-np.linalg.solve(mat, np.array([gx @ r, gy @ r], np.float64)), -2.0, 2.0)
            self.a = (self.a[0] + 0.5 * d[0], self.a[1] + 0.5 * d[1])
            gxf, gyf = (self.b if self.b else grid(*ya.shape))
            self.b = (gxf - 0.5 * d[0], gyf - 0.5 * d[1])
            total += d
            if np.hypot(*d) < 0.01:
                break
        self.readers = None
        self._bounds()
        return tuple(total)
