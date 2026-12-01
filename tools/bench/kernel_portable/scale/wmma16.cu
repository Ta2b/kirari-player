// Sonde de la formulation WMMA 16×16×16 documentée par SCALE, sommes FP16.
#include <cuda_fp16.h>
#include <stdint.h>
#include <mma.h>

extern "C" __global__ void wmma16(const __half* a, const __half* b, const __half* c, __half* out) {
  using namespace nvcuda::wmma;
  fragment<matrix_a, 16, 16, 16, __half, row_major> x;
  fragment<matrix_b, 16, 16, 16, __half, col_major> y;
  fragment<accumulator, 16, 16, 16, __half> sum;
  load_matrix_sync(x, a, 16);
  load_matrix_sync(y, b, 16);
  load_matrix_sync(sum, c, 16, mem_row_major);
  mma_sync(sum, x, y, sum);
  store_matrix_sync(out, sum, 16, mem_row_major);
}
