#!/usr/bin/env python3
"""Contrats d'arrondi (CPU seulement) qui distinguent les vrais blocs FP16."""
import numpy as np


def main():
    # RIFE effectue deux arrondis f16. Fusionner LeakyReLU dans l'accumulateur f32 ne donne pas le même code.
    z = np.float32(-3.9978004)
    slope = np.float32(0.2)
    two_rounds = np.float16(np.float32(np.float16(z))*slope)
    one_round = np.float16(z*slope)
    assert two_rounds.view(np.uint16) == 47718
    assert one_round.view(np.uint16) == 47717
    print(f"RIFE: arrondis doubles/simples = {int(two_rounds.view(np.uint16))}/{int(one_round.view(np.uint16))}")

    # Avec somme f16, précharger le biais dans l'accumulateur peut changer fortement le résultat.
    b, a, c = np.float16(1), np.float16(4096), np.float16(-4096)
    before = np.float16(np.float16(b+a)+c)
    after = np.float16(np.float16(a+c)+b)
    assert before == 0 and after == 1
    print(f"SPAN: biais avant/après deux contributions f16 = {float(before)}/{float(after)}")

    # Poids OHWI : chaque colonne B (CO) contient consécutivement K=(tap,CI), même stride que la sonde.
    for channels in (16,48,64):
        oihw = np.arange(channels*channels*9, dtype=np.uint32).reshape(channels,channels,3,3)
        ohwi = np.ascontiguousarray(oihw.transpose(0,2,3,1)).ravel()
        for co in range(0,channels,16):
            for tap in range(9):
                for k in range(0,channels,16):
                    indices = (co+np.arange(16)[:,None])*9*channels+tap*channels+k+np.arange(16)[None,:]
                    ref = oihw[co:co+16, k:k+16, tap//3, tap%3]
                    np.testing.assert_array_equal(ohwi[indices], ref)
        print(f"Poids OHWI / tuiles B: C{channels} PASS")


if __name__ == "__main__":
    main()
