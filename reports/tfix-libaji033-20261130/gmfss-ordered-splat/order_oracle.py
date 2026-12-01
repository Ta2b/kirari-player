"""Témoin CPU de l'ordre des additions, à projection GMFSS fixée."""

import argparse
import json
import math

import numpy as np


def reductions(dst, keys, weights, values, pixels):
    """Compare l'ordre reçu, l'ordre coin-source canonique et une somme FP64.

    Retourne les canaux normalisés FP16 et la couverture dans le dernier canal.
    Le dernier mot n'est pas une comparaison du format de stockage GPU.
    """
    n = len(dst)
    if (not 0 < pixels <= 131072 or n > 524288 or dst.shape != (n,) or keys.shape != (n,)
            or weights.shape != (n,) or values.ndim != 2 or values.shape[0] != n
            or not 0 < values.shape[1] <= 192 or pixels * values.shape[1] > 16 * 1024**2):
        raise ValueError('formes hors contrat de la sonde')
    if (dst.dtype != np.int64 or keys.dtype != np.uint64 or weights.dtype != np.float32
            or values.dtype != np.float16 or np.any((dst < 0) | (dst >= pixels))):
        raise ValueError('formats ou destinations invalides')
    if np.unique(keys).size != n:
        raise ValueError('identifiant de coin non unique')
    if not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 22027)):
        raise ValueError('poids de projection invalide')
    if not np.isfinite(values).all():
        raise ValueError('valeur source non finie')
    channels = values.shape[1]
    eps = np.float32(1e-7)

    def fp32(order):
        sums = np.zeros((pixels, channels + 1), dtype=np.float32)
        for i in order:
            row = sums[dst[i]]
            row[:-1] += values[i].astype(np.float32) * weights[i]
            row[-1] += weights[i]
        return (sums / (sums[:, -1:] + eps)).astype(np.float16)

    order = np.lexsort((keys, dst))
    reference = np.zeros((pixels, channels + 1), dtype=np.float16)
    ranks = np.bincount(dst, minlength=pixels)
    ends = np.cumsum(ranks)
    for k in np.nonzero(ranks)[0]:
        ids = order[ends[k] - ranks[k]:ends[k]]
        weight = math.fsum(float(weights[i]) for i in ids)
        den = weight + float(eps)
        for c in range(channels):
            reference[k, c] = math.fsum(float(values[i, c]) * float(weights[i]) for i in ids) / den
        reference[k, -1] = weight / den
    return fp32(np.arange(n)), fp32(order), reference


def audit(dst, keys, weights, values, pixels):
    got, ordered, fp64 = reductions(dst, keys, weights, values, pixels)
    counts = np.bincount(dst, minlength=pixels)
    return {
        'changed_words': int(np.count_nonzero(got.view(np.uint16) != ordered.view(np.uint16))),
        'ordered_words_vs_fp64': int(np.count_nonzero(ordered.view(np.uint16) != fp64.view(np.uint16))),
        'max_absolute_order_delta': float(np.max(np.abs(got.astype(np.float64) - ordered))),
        'destinations': {'empty': int(np.count_nonzero(counts == 0)),
                         'slots': int(np.count_nonzero((counts > 0) & (counts <= 12))),
                         'overflow': int(np.count_nonzero((counts > 12) & (counts <= 128))),
                         'dense': int(np.count_nonzero(counts > 128))},
    }


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('contributions', help='NPZ local : dst, key, weights, values')
    cli.add_argument('--pixels', required=True, type=int)
    args = cli.parse_args()
    with np.load(args.contributions, allow_pickle=False) as x:
        print(json.dumps(audit(x['dst'], x['key'], x['weights'], x['values'], args.pixels), indent=2))
