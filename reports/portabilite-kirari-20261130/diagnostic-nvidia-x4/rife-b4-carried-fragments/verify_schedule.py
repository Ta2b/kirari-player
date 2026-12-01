#!/usr/bin/env python3
"""Compare les fragments transportés à la séquence spatiale CUDA de référence."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rife-b4-shared-phases"))
from verify_schedule import grouped, original


def carried(warp):
    phases = [[] for _ in range(4)]
    reads = 0
    saved = [None, None]
    for phase in range(4):
        py, px = divmod(phase, 2)
        for tap in range(4):
            dy, dx = divmod(tap, 2)
            for sub in range(2):
                for frag in range(2):
                    key = (warp + py + dy, px + dx + 16 * frag, 16 * sub)
                    if sub == 1 and px == 1 and tap == 2:
                        assert saved[frag] == key
                        key = saved[frag]
                        saved[frag] = None
                    else:
                        reads += 1
                        if sub == 1 and px == 0 and tap == 3:
                            assert saved[frag] is None
                            saved[frag] = key
                    phases[phase].append((tap, sub, frag, key))
    assert saved == [None, None]
    return phases, reads


def main():
    checked = 0
    for warp in range(4):
        a, a_reads = original(warp)
        b, b_reads = grouped(warp)
        c, c_reads = carried(warp)
        assert a == b == c
        assert (a_reads, b_reads, c_reads) == (64, 48, 60)
        checked += sum(map(len, c))
    print(json.dumps({"phase_order_and_addresses_exact": True, "fragments_per_cta_checked": checked,
                      "ldmatrix_executed_per_warp": {"A": a_reads, "B": b_reads, "C": c_reads}}, indent=2))


if __name__ == "__main__":
    main()
