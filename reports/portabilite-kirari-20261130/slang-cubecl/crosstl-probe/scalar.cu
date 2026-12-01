// Sonde indépendante : aucun code Kirari, aucun appel à l'hôte CUDA.
__global__ void scalar(const float* input, float* output, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = input[i] * 0.75f - 0.125f;
        output[i] = x > 0.0f ? x : x * 0.125f;
    }
}
