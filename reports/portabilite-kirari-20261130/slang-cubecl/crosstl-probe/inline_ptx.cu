// Sonde de limite : une instruction PTX volontairement spécifique à NVIDIA.
__global__ void inline_ptx(const unsigned int* input, unsigned int* output) {
    unsigned int i = threadIdx.x;
    unsigned int y;
    asm volatile("brev.b32 %0, %1;" : "=r"(y) : "r"(input[i]));
    output[i] = y;
}
