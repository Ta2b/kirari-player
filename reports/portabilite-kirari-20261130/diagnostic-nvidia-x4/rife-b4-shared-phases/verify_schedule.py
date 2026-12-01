#!/usr/bin/env python3
"""Vérifie l’ordre des produits de chaque phase et les adresses de fragments."""

import json


def original(warp):
    phases = [[] for _ in range(4)]
    reads = 0
    for phase in range(4):
        py, px = divmod(phase, 2)
        for tap in range(4):
            dy, dx = divmod(tap, 2)
            for sub in range(2):
                for fragment in range(2):
                    key = (warp + py + dy, px + dx + 16 * fragment, 16 * sub)
                    phases[phase].append((tap, sub, fragment, key))
                    reads += 1
    return phases, reads


def grouped(warp):
    phases = [[] for _ in range(4)]
    reads = 0
    for py in range(2):
        for dy in range(2):
            for column in range(3):
                for sub in range(2):
                    for fragment in range(2):
                        key = (warp + py + dy, column + 16 * fragment, 16 * sub)
                        if column < 2:
                            phases[2 * py].append((2 * dy + column, sub, fragment, key))
                        if column > 0:
                            phases[2 * py + 1].append((2 * dy + column - 1, sub, fragment, key))
                        reads += 1
    return phases, reads


def main():
    checked = 0
    for warp in range(4):
        flattened, original_count = original(warp)
        packed, new_count = grouped(warp)
        assert flattened == packed and original_count == 64 and new_count == 48
        for phase in packed:
            for _, _, _, (row, column, channel) in phase:
                # ldmatrix lit un fragment contigu de 16 colonnes et 16 canaux.
                assert 0 <= row < 6 and 0 <= column <= 34 - 16 and channel in (0, 16)
        checked += sum(map(len, packed))
    print(json.dumps({"phase_order_and_addresses_exact": True, "fragments_per_cta_checked": checked,
                      "ldmatrix_calls_needed_per_warp": {"original": 64, "grouped": 48}}, indent=2))


if __name__ == "__main__":
    main()
