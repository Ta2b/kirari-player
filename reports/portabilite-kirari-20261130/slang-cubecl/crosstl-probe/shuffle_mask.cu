// Le masque est volontairement partiel ; seules les 16 lanes actives participent.
__global__ void shuffle_mask(const float* input, float* output) {
    unsigned int lane = threadIdx.x;
    if (lane < 16) {
        output[lane] = __shfl_xor_sync(0x0000ffffu, input[lane], 1, 16);
    }
}
