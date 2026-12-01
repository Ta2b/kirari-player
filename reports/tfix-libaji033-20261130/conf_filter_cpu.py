"""Émulation CPU du prototype confidence. Tous les accumulateurs de filtre sont FP32."""
import numpy as np

TILE = 16
SIDE = 2 * TILE + 4
WEIGHTS = np.asarray([1, 5, 10, 10, 5, 1], dtype=np.float32) / np.float32(32)


def valid(source):
    return (source.dtype == np.float16 and source.ndim == 3 and source.shape[0] == 6 and
            all(n >= 16 and n % 2 == 0 for n in source.shape[-2:]))


def tiled_downsample(source):
    if not valid(source):
        raise ValueError('six plans FP16, dimensions paires >=16 requis')
    _, h, w = source.shape
    oh, ow = h // 2, w // 2
    # Les tuiles partielles de sortie chargent quand même un halo complet (zéros dehors).
    ph = 2 * ((oh + TILE - 1) // TILE) * TILE + 4
    pw = 2 * ((ow + TILE - 1) // TILE) * TILE + 4
    padded = np.pad(source, ((0, 0), (2, ph-h-2), (2, pw-w-2)))
    out = np.empty((6, oh, ow), dtype=np.float32)
    for y in range(0, oh, TILE):
        for x in range(0, ow, TILE):
            full = padded[:, 2*y:2*y+SIDE, 2*x:2*x+SIDE]
            # Emulation arrondi FMA FP32 avec produit et somme FP64 (poids dyadiques, entrée FP16).
            horizontal = np.zeros((6, SIDE, TILE), np.float32)
            for k, weight in enumerate(WEIGHTS):
                a = full[:, :, k:k+2*TILE:2].astype(np.float64)
                horizontal = (a * float(weight) + horizontal.astype(np.float64)).astype(np.float32)
            vertical = np.zeros((6, TILE, TILE), np.float32)
            for k, weight in enumerate(WEIGHTS):
                a = horizontal[:, k:k+2*TILE:2, :].astype(np.float64)
                vertical = (a * float(weight) + vertical.astype(np.float64)).astype(np.float32)
            th, tw = min(TILE, oh-y), min(TILE, ow-x)
            out[:, y:y+th, x:x+tw] = vertical[:, :th, :tw]
    return out
