// Port du tactique GLSL HALO C64, B3/C1 SPAN Balanced sur RC11.
using namespace linalg;

static const uint Channels = 64;
static const uint Threads = 256;
static const uint Subgroups = 8;
static const uint RowsPerSubgroup = 4;
static const uint Columns = 16;
static const uint HaloRows = RowsPerSubgroup * Subgroups + 2;
static const uint HaloColumns = Columns + 2;
static const uint ChannelTaps = 16;
static const uint VectorsPerPixel = ChannelTaps / 8;
static const uint HaloVectors = HaloRows * HaloColumns * VectorsPerPixel;
static const uint TileElements = 16 * 16;
static const uint OutputTiles = Channels / 16;

typealias A = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(0, 0)]] StructuredBuffer<uint4> image;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(5, 0)]] RWStructuredBuffer<half> output;

struct Size {
    uint width;
    uint height;
};
[[vk::push_constant]] ConstantBuffer<Size> size;

groupshared uint4 halo[2 * HaloVectors];
groupshared float tile[Subgroups * TileElements];

void stage(uint thread, uint buffer, uint row0, uint x0, uint chunk) {
    for (uint i = thread; i < HaloVectors; i += Threads) {
        uint p = i / VectorsPerPixel;
        int y = int(row0 + p / HaloColumns) - 1;
        int x = int(x0 + p % HaloColumns) - 1;
        uint4 value = uint4(0);
        if (x >= 0 && y >= 0 && x < int(size.width) && y < int(size.height)) {
            uint address = ((uint(y) * size.width + uint(x)) * Channels + chunk * ChannelTaps) / 8;
            value = image[address + i % VectorsPerPixel];
        }
        halo[buffer * HaloVectors + i] = value;
    }
}

void sync_result() {
    // Seules les 32 voies du sous-groupe lisent et réécrivent cette fenêtre disjointe.
    // 0x108 = AcquireRelease | WorkgroupMemory.
    const uint scope = 3;
    const uint semantics = 0x108;
    spirv_asm {
        OpControlBarrier $scope $scope $semantics;
    };
}

void store_result(uint index, float value) {
    let dst = &output[index];
    float result = clamp(value > 0.0 ? value : 0.0, 0.0, 65504.0);
    spirv_asm {
        %half_value : $$half = OpFConvert $result;
        OpDecorate %half_value FPRoundingMode 0;
        OpStore $dst %half_value;
    };
}

[shader("compute")]
[numthreads(Threads, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    uint x0 = group.x * Columns;
    uint row0 = group.y * (HaloRows - 2);
    uint sg = WaveGetWaveIndex();
    C accum[RowsPerSubgroup * OutputTiles];
    [ForceUnroll] for (uint i = 0; i < RowsPerSubgroup * OutputTiles; ++i)
        accum[i] = C(0.0);

    stage(thread, 0, row0, x0, 0);
    GroupMemoryBarrierWithGroupSync();
    for (uint chunk = 0; chunk < Channels / ChannelTaps; ++chunk) {
        uint buffer = chunk & 1;
        if (chunk + 1 < Channels / ChannelTaps) stage(thread, buffer ^ 1, row0, x0, chunk + 1);
        for (uint tap = 0; tap < 9; ++tap) {
            A a[RowsPerSubgroup];
            [ForceUnroll] for (uint r = 0; r < RowsPerSubgroup; ++r) {
                uint p = (sg * RowsPerSubgroup + r + tap / 3) * HaloColumns + tap % 3;
                a[r] = A.Load<CoopMatMatrixLayout.RowMajor>(halo,
                    buffer * HaloVectors + p * VectorsPerPixel, VectorsPerPixel);
            }
            [ForceUnroll] for (uint j = 0; j < OutputTiles; ++j) {
                B b = B.Load<CoopMatMatrixLayout.RowMajor>(weights,
                    (tap * Channels + chunk * ChannelTaps) * Channels + j * 16, Channels);
                [ForceUnroll] for (uint r = 0; r < RowsPerSubgroup; ++r)
                    accum[r * OutputTiles + j] = coopMatMulAdd<float, false>(a[r], b, accum[r * OutputTiles + j]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint lane = WaveGetLaneIndex();
    [ForceUnroll] for (uint r = 0; r < RowsPerSubgroup; ++r) {
        uint y = row0 + sg * RowsPerSubgroup + r;
        [ForceUnroll] for (uint j = 0; j < OutputTiles; ++j) {
            accum[r * OutputTiles + j].Store<CoopMatMatrixLayout.RowMajor>(tile, sg * TileElements, 16);
            sync_result();
            for (uint i = lane; i < TileElements; i += 32) {
                uint x = x0 + i / 16;
                uint co = j * 16 + i % 16;
                if (y < size.height && x < size.width) {
                    precise float result = tile[sg * TileElements + i] + bias[co];
                    store_result((y * size.width + x) * Channels + co, result);
                }
            }
            sync_result();
        }
    }
}
