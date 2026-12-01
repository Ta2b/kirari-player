"""Oracle indépendant : convolution 5x5 en pleine taille, suivie du Resize demi-pixel exact."""
import argparse
import json
from pathlib import Path
import unittest

import numpy as np

from conf_filter_cpu import tiled_downsample


def reference(source, dtype):
    # Ce filtre est la définition du graphe, pas les six taps ni l'indexation du candidat.
    x = source.astype(dtype)
    _, h, w = x.shape
    padded = np.pad(x, ((0, 0), (2, 2), (2, 2)))
    bw = np.asarray([1, 4, 6, 4, 1], dtype=dtype) / dtype(16)
    blurred = np.zeros_like(x)
    for y in range(5):
        for x in range(5):
            blurred += (bw[y] * bw[x]) * padded[:, y:y+h, x:x+w]
    # Source paire : Resize demi-pixel 1/2 = moyenne des quatre points 2p,2p+1.
    return dtype(0.25) * (blurred[:, 0::2, 0::2] + blurred[:, 0::2, 1::2] +
                          blurred[:, 1::2, 0::2] + blurred[:, 1::2, 1::2])


def direct_current(source):
    # Émule l'ordre du témoin CUDA actuel : somme ligne-major 36 produits dyadiques, avec FMA.
    x = np.pad(source, ((0, 0), (2, 2), (2, 2)))
    _, h, w = source.shape
    k = np.array([1, 5, 10, 10, 5, 1], np.float32) / np.float32(32)
    total = np.zeros((6, h//2, w//2), np.float32)
    for row in range(6):
        for col in range(6):
            a = x[:, row:row+h:2, col:col+w:2].astype(np.float64)
            total = (float(k[row] * k[col]) * a + total.astype(np.float64)).astype(np.float32)
    return total


def cases():
    rng = np.random.default_rng(11423)
    for h, w in ((16, 16), (16, 34), (30, 32), (32, 32), (34, 34), (34, 62), (70, 130), (540, 960)):
        source = np.empty((6, h, w), np.float16)
        source[:2] = rng.normal(0, 6, (2, h, w)).astype(np.float16)
        source[2] = rng.uniform(-8, 8, (h, w)).astype(np.float16)
        source[3:] = rng.uniform(0, 1, (3, h, w)).astype(np.float16)
        yield f'random-{h}x{w}', source
    h, w = 34, 50
    source = np.zeros((6, h, w), np.float16)
    yield 'zero', source.copy()
    source[:, 0, 0] = [3, -5, 9, 1, 0.5, 1]
    source[:, -1, -1] = [7, -2, -8, 0.4, 1, 0.9]
    source[:, 31, 31] = [13, 17, -7, 1, 1, 0.5]
    yield 'impulsions-bords-et-tuile', source
    source = np.broadcast_to(np.array([1, -2, 3, 0.5, 1, 0], np.float16)[:, None, None], (6, h, w)).copy()
    yield 'constant', source
    yy, xx = np.indices((h, w))
    pattern = np.where((yy + xx) % 2 == 0, 1, -1).astype(np.float32)
    source = (np.array([65504, 32768, 8, 1, 2**-14, 2**-24], np.float32)[:, None, None] * pattern).astype(np.float16)
    yield 'annulation-et-sous-normaux', source


def report_metrics(source, actual, baseline, fp32, exact):
    # Deux sommes de six termes FMA : gamma_12 < 8 eps32, borne absolue prudente, par canal.
    maxamp = np.max(np.abs(source.astype(np.float64)), axis=(1, 2))[:, None, None]
    bound = 8 * np.finfo(np.float32).eps * maxamp
    candidate_error = np.abs(actual.astype(np.float64) - exact)
    assert actual.shape == exact.shape and np.isfinite(actual).all()
    assert np.all(candidate_error <= bound), 'erreur séparée supérieure à la borne FP32'
    nearest = exact.astype(np.float16)
    half = actual.astype(np.float16)
    base_half = baseline.astype(np.float16)
    assert np.isfinite(half).all(), 'sortie FP16 non finie malgré source finie'
    # Le changement d'arrondi au seuil d'un bin FP16 ne peut accroître l'erreur que de deux fois
    # l'écart de l'accumulation FP32 à la vraie valeur ; aucune tolérance vidéo n'est changée ici.
    assert np.all(np.abs(half.astype(np.float64) - exact) <=
                  np.abs(nearest.astype(np.float64) - exact) + 2*bound), 'arrondi FP16 hors borne'
    abs32 = np.abs(actual.astype(np.float64) - fp32.astype(np.float64))
    abs16 = np.abs(half.astype(np.float64) - base_half.astype(np.float64))
    half_diff = half.view(np.uint16) != base_half.view(np.uint16)
    return {
        'samples': int(actual.size),
        'max_abs_vs_independent_fp32': np.max(abs32, axis=(1, 2)).tolist(),
        'max_abs_vs_exact_fp64': np.max(candidate_error, axis=(1, 2)).tolist(),
        'max_abs_current_vs_exact_fp64': np.max(np.abs(baseline.astype(np.float64)-exact), axis=(1, 2)).tolist(),
        'candidate_half_words_different_from_current': int(np.count_nonzero(half_diff)),
        'candidate_half_words_different_from_exact_nearest': int(np.count_nonzero(half.view(np.uint16) != nearest.view(np.uint16))),
        'current_half_words_different_from_exact_nearest': int(np.count_nonzero(base_half.view(np.uint16) != nearest.view(np.uint16))),
        'max_abs_half_change_per_channel': np.max(abs16, axis=(1, 2)).tolist(),
        'p99_abs_half_change_per_channel': np.quantile(abs16, .99, axis=(1, 2)).tolist(),
        'flow_after_epilogue_half_words_changed': int(np.count_nonzero(
            (half[:2].astype(np.float32)*np.float32(.5)).astype(np.float16).view(np.uint16) !=
            (base_half[:2].astype(np.float32)*np.float32(.5)).astype(np.float16).view(np.uint16))),
    }


class ConfFilterTests(unittest.TestCase):
    def test_contract(self):
        for shape in ((6, 15, 16), (6, 16, 17), (5, 16, 16)):
            with self.assertRaises(ValueError):
                tiled_downsample(np.zeros(shape, np.float16))

    def test_constant_reference(self):
        source = np.ones((6, 16, 16), np.float16)
        expected = reference(source, np.float32)
        np.testing.assert_array_equal(tiled_downsample(source), expected)

    def test_nonfinite_classification(self):
        source = np.zeros((6, 16, 34), np.float16)
        source[0, 4, 5] = np.nan
        source[1, 3, 5] = np.inf
        source[2, 14, 33] = -np.inf
        source[3, 7, 7:9] = (np.inf, -np.inf)
        with np.errstate(invalid='ignore'):
            got = tiled_downsample(source)
            expected = reference(source, np.float32)
        for check in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(check(got), check(expected))

    def test_cases(self):
        for name, source in cases():
            if name == 'random-540x960':
                continue
            with self.subTest(name):
                report_metrics(source, tiled_downsample(source), direct_current(source),
                               reference(source, np.float32), reference(source, np.float64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ConfFilterTests))
    if not result.wasSuccessful():
        return 1
    if args.report:
        report = {}
        for name, source in cases():
            report[name] = report_metrics(source, tiled_downsample(source), direct_current(source),
                                          reference(source, np.float32), reference(source, np.float64))
        args.report.write_text(json.dumps(report, indent=2) + '\n')
        print(f'{len(report)} cas, {sum(x["samples"] for x in report.values())} échantillons de filtre')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
