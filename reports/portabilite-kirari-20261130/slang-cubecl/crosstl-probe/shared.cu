// Une somme des voisins par bloc de 64, barrière avant lecture.
__global__ void shared_probe(const float* input, float* output) {
    __shared__ float tile[64];
    unsigned int lane = threadIdx.x;
    tile[lane] = input[blockIdx.x * blockDim.x + lane];
    __syncthreads();
    output[blockIdx.x * blockDim.x + lane] = tile[lane] + tile[(lane + 1) % 64];
}
