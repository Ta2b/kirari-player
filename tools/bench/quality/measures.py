"""Measurements of the quality bench: a test image against its reference, both RGB 3 × H × W in [0, 1].

  psnr          dB over the three planes; 200 when the images are identical;
  ssim          BT.709 luminance, disjoint 8 × 8 windows;
  ecarts        absolute difference in 8-bit codes (255 × |a − b|): mean, 99.9th percentile, worst;
  delta_itp     ΔE_ITP (BT.2124) of an SDR image shown at 203 cd/m² (BT.2408): mean and 99.9th percentile;
                1 is the threshold of a just visible difference.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
from hdr import BT2020_TO_LMS, BT709_TO_2020, LMS_TO_ICTCP, nits_to_pq  # noqa: E402

SDR_WHITE = 203.0  # cd/m², reference white of an SDR image (BT.2408)


def psnr(ref, test):
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    return 200.0 if mse == 0 else float(10 * np.log10(1.0 / mse))


def luma(x):
    x = x.astype(np.float64)
    return x[0] * 0.2126 + x[1] * 0.7152 + x[2] * 0.0722


def ssim(ref, test):
    """SSIM over disjoint 8×8 blocks of the BT.709 luminance. Four definitions coexist: 8×8 blocks (measures.py,
    interp_fp8.py), Gaussian 11 σ 1.5 (quantize_span.py), 7×7 uniform per channel (commun.py); each threshold was
    set with its own, do not compare them from one tool to another."""
    a, b = luma(ref), luma(test)
    h, w = (a.shape[0] // 8) * 8, (a.shape[1] // 8) * 8

    def blocks(x):
        return x[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)

    a, b = blocks(a), blocks(b)
    ma, mb, va, vb = a.mean(1), b.mean(1), a.var(1), b.var(1)
    cov = ((a - ma[:, None]) * (b - mb[:, None])).mean(1)
    c1, c2 = 0.01**2, 0.03**2
    return float(np.mean(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))))


def ecarts(ref, test):
    d = 255.0 * np.abs(ref.astype(np.float64) - test.astype(np.float64))
    return {"moyen": float(d.mean()), "p999": float(np.percentile(d, 99.9)), "pire": float(d.max())}


def ictcp(rgb):
    """BT.709 RGB gamma 2.4 (3 × H × W) to ICtCp, white at SDR_WHITE."""
    linear = np.clip(rgb.astype(np.float64), 0.0, 1.0) ** 2.4 * SDR_WHITE
    lms = np.einsum("ij,jhw->ihw", BT2020_TO_LMS @ BT709_TO_2020, linear)
    return np.einsum("ij,jhw->ihw", LMS_TO_ICTCP, nits_to_pq(lms))


def delta_itp(ref, test):
    a, b = ictcp(ref), ictcp(test)
    d = 720.0 * np.sqrt((a[0] - b[0]) ** 2 + 0.25 * (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
    return {"moyen": float(d.mean()), "p999": float(np.percentile(d, 99.9))}


def compare(ref, test):
    """All the measurements of an image against its reference, flattened."""
    e, d = ecarts(ref, test), delta_itp(ref, test)
    return {"psnr": psnr(ref, test), "ssim": ssim(ref, test), "ecart_moyen": e["moyen"], "ecart_p999": e["p999"],
            "ecart_pire": e["pire"], "itp_moyen": d["moyen"], "itp_p999": d["p999"]}
