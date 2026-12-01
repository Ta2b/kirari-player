"""Audit des adresses logiques du HALO direct, indépendant du shader."""
import json


def verify_tile():
    seen_halo = set()
    seen_b = set()
    per_tap = 0
    for ky in range(3):
        for kx in range(3):
            tap = ky * 3 + kx
            for row in range(32):
                for pixel in range(16):
                    for vector in range(2):
                        address = ((row + ky) * 18 + kx + pixel) * 2 + vector
                        x, y = address // 2 % 18 - 1, address // 36 - 1
                        assert (x, y, address % 2) == (pixel + kx - 1, row + ky - 1, vector)
                        seen_halo.add(address)
            for k0 in (0, 16, 32, 48):
                for j0 in (0, 16, 32, 48):
                    for k in range(16):
                        for j in range(16):
                            address = ((tap * 64 + k0) * 64 + j0) + k * 64 + j
                            assert (address // 4096, address // 64 % 64, address % 64) == (tap, k0 + k, j0 + j)
                            assert address not in seen_b
                            seen_b.add(address)
            per_tap += 1
    assert per_tap == 9
    assert seen_halo == set(range(1224))
    assert seen_b == set(range(9 * 64 * 64))


def coverage(w, h):
    covered = set()
    for y0 in range(0, h, 32):
        for x0 in range(0, w, 16):
            for subgroup in range(8):
                for row in range(4):
                    y = y0 + subgroup * 4 + row
                    for pixel in range(16):
                        x = x0 + pixel
                        if x >= w or y >= h:
                            continue
                        address = y * w + x
                        assert address not in covered
                        covered.add(address)
    assert covered == set(range(w * h))
    assert {j * 16 + lane for j in range(4) for lane in range(16)} == set(range(64))
    return {"size_wh": [w, h], "groups": [(w + 15) // 16, (h + 31) // 32, 1],
            "unique_fp16_output_words": 64 * len(covered)}


if __name__ == "__main__":
    verify_tile()
    print(json.dumps({"shared_a_vectors": 1224, "packed_b_half_words": 36864,
                      "profiles": [coverage(17, 13), coverage(960, 540)]}, indent=2))
