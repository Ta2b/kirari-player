#!/usr/bin/env python3
"""Oracle de durée de vie (CPU uniquement). Les codes identifient les producteurs/coordonnées.

Ce ne sont pas les poids SPAN, ni une simulation CUDA. La référence est un DAG à
tenseurs immuables ; chaque lecture de la version aliasée vérifie le producteur et
la coordonnée attendus indépendamment des slots. Les lectures d'un lancement
précèdent ses écritures (cas d'alias ponctuel prouvé séparément dans README).
"""
from itertools import product
from math import ceil


def check(h, band, blocks, vertical=False, second_direct=False, *, alias=True,
          fused=False, bad_halo=False, bad_k1=False):
    # Codes: 0 conv_1, 1..3B blocs, 3B+1 concat ; -1 = jamais écrit.
    physical = {i: [-1] * h for i in range(6)}
    s0, k1, x0, x1, t1, t2 = range(6)
    x = (k1 if bad_k1 else x0, k1 if bad_k1 else x0 if alias else x1)
    done = [0] * (3 * blocks + 2)
    checks = 0

    def read(slot, producer, a, z):
        nonlocal checks
        a, z = max(0, a), min(h, z)
        expected = [producer] * (z - a)
        got = physical[slot][a:z]
        if got != expected:
            row = a + next(i for i, (l, r) in enumerate(zip(got, expected)) if l != r)
            raise AssertionError(f'{h=} {band=} {blocks=} {vertical=} {alias=} '
                                 f'{slot=} {producer=} {row=} got={physical[slot][row]}')
        checks += z - a

    def write(slot, producer, a, z):
        physical[slot][a:z] = [producer] * (z - a)

    for end in range(band, h + band, band):
        front = min(h, end)
        layer = 0

        def advance(radius, q=1):
            nonlocal front, layer
            a = done[layer]
            z = h if front >= h else max(a, max(0, front - radius) // q * q)
            done[layer], front = z, z
            layer += 1
            return a, z

        a, z = advance(0)
        write(s0, 0, a, z)
        for b in range(blocks):
            c1, c2, c3 = 3*b+1, 3*b+2, 3*b+3
            src = s0 if b == 0 else k1 if b == 1 else x[b % 2]
            dst = k1 if b == 0 else x[(b+1) % 2]
            q = 2 if vertical else 1
            for stage, ins, outs in [(c1, src, t1), (c2, t1, t2), (c3, t2, dst)]:
                a, z = advance(0 if bad_halo and stage == c1 else 1, q)
                if a == z:
                    continue
                v = vertical and not (stage == c2 and second_direct)
                # Winograd F(2,3): pair(y,y+1) uses rows y-1..y+2. At EOF
                # the synthetic final partner is zero, never a valid row.
                lo = a//2*2-1 if v else a-1
                hi = ceil(z/2)*2+1 if v else z+1
                read(ins, stage-1, lo, hi)
                if stage == c3:
                    read(src, c1-1, a, z)
                    if fused and b == blocks-1:
                        # Projection lit gate fraîche en partagé, pas dst global.
                        continue
                write(outs, stage, a, z)
        a, z = advance(0)
        if a != z:
            read(s0, 0, a, z)
            read(k1, 3, a, z)
            read(t1, 3*blocks-2, a, z)
            if not fused:
                read(x[blocks % 2], 3*blocks, a, z)
            write(s0, 3*blocks+1, a, z)
    read(s0, 3*blocks+1, 0, h)  # to_pixel après dernière vague
    return checks


def main():
    configs = 0
    reads = 0
    for h, b, k, mode, f in product(
            [1, 2, 3, 5, 7, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 145, 270, 539, 540],
            [1, 2, 3, 5, 7, 16, 32, 63, 64, 127, 128, 192, 540, 1000],
            range(2, 9), [(False, False), (True, False), (True, True)], [False, True]):
        for alias in (False, True):
            reads += check(h, b, k, *mode, alias=alias, fused=f)
        configs += 1
    print(f'OK: {configs} configurations × 2 dispositions, {reads} lectures de lignes validées')
    try:
        check(17, 3, 5, alias=True, bad_halo=True)
    except AssertionError as err:
        print('Contrôle négatif (C1 sans halo de front): rejet correct:', err)
    else:
        raise AssertionError('contrôle négatif non détecté')
    try:
        check(17, 7, 5, alias=True, bad_k1=True)
    except AssertionError as err:
        print('Contrôle négatif (alias X/K1, conservé pour concat): rejet correct:', err)
    else:
        raise AssertionError('contrôle négatif K1 non détecté')
    for c in (48, 64):
        one = ((960*540*c*2+255)//256)*256
        print(f'C{c}: pleine arène {one*6/2**20:.2f} -> {one*5/2**20:.2f} Mio ; '
              f'-{one/2**20:.2f} Mio (16,67 %)')


if __name__ == '__main__':
    main()
