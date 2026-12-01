[[vk::binding(0, 0)]] RWStructuredBuffer<uint16_t> pair;

struct TimeParams
{
    uint pair_cstep;
    uint time_half;
};
[[vk::push_constant]] ConstantBuffer<TimeParams> constants;

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    // L'entrée fusionnée et la colle lisent l'instant au premier mot du plan 6.
    pair[6 * constants.pair_cstep] = uint16_t(constants.time_half);
}
