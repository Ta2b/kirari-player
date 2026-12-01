// Sonde d'AST uniquement, sans dépendance à un SDK, sans code machine GPU.
struct Dim {
  unsigned x, y, z;
};
extern const __attribute__((device)) Dim threadIdx, blockIdx, blockDim;
extern __attribute__((device)) void __syncthreads();
extern __attribute__((device)) float __shfl_sync(unsigned mask, float x, int lane);

__attribute__((global)) void blend(const float* src, float* dst, unsigned count) {
  auto i = blockIdx.x * blockDim.x + threadIdx.x;
  __attribute__((shared)) float tile[32];
  if (i < count) tile[threadIdx.x] = src[i];
  __syncthreads();
  if (i < count) dst[i] = __shfl_sync(0xffffffffu, tile[threadIdx.x], 0);
}
