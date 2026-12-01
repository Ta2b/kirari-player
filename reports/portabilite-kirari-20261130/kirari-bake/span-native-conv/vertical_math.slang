#if CPU_REPLAY
static float transformed[3][4][Channels];
#else
groupshared float transformed[3][4][Channels];
#endif

#include "packed_half.slang"

uint at(uint x, uint y, uint ch) {
    return (y * params.width + x) * Channels + ch;
}

float load_halo(int x, int y, uint ch) {
    if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
        return 0.0;
    return float(stem[at(uint(x), uint(y), ch)]);
}

void transform(uint x, uint y, uint ci) {
    [unroll]
    for (uint dx = 0; dx < 3; ++dx) {
        int col = int(x) + int(dx) - 1;
        float a = load_halo(col, int(y) - 1, ci);
        float b = load_halo(col, int(y), ci);
        float c = load_halo(col, int(y) + 1, ci);
        float d = load_halo(col, int(y) + 2, ci);
        transformed[dx][0][ci] = half_rte(a - c);
        transformed[dx][1][ci] = half_rte(b + c);
        transformed[dx][2][ci] = half_rte(c - b);
        transformed[dx][3][ci] = half_rte(b - d);
    }
}

float sum_point(uint point, uint co) {
    precise float acc = 0.0;
    for (uint dx = 0; dx < 3; ++dx) {
        for (uint kc = 0; kc < 4; ++kc) {
            uint stage = (dx * 4 + point) * 4 + kc;
            precise float work = acc;
            for (uint k = 0; k < 16; ++k)
                work += transformed[dx][point][kc * 16 + k] * weight(stage, co, k);
            acc = half_rte(work);
        }
    }
    return isnan(acc) ? 0.0 : clamp(acc, -65504.0, 65504.0);
}

bool active(uint3 group, out uint x, out uint y, out uint end) {
    x = group.x;
    y = (params.row_begin & ~1u) + group.y * 2;
    end = params.row_end;
    if (group.z != 0 || x >= params.width || y >= end) return false;
    if (params.use_mask != 0) {
        uint tile = (y / 8) * ((params.width + 31) / 32) + x / 32;
        return ((mask[tile / 32] >> (tile % 32)) & 1) != 0;
    }
    return true;
}

