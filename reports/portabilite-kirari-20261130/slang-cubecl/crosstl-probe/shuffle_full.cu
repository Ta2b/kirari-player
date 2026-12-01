// Un warp complet, tous ses lanes atteignent le shuffle.
__global__ void shuffle_full(const float* input, float* output) {
    unsigned int lane = threadIdx.x;
    output[lane] = __shfl_xor_sync(0xffffffffu, input[lane], 1, 32);
}
