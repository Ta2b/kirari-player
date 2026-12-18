// Network weights stored for the kernels (blobs of the program), once, at lowering time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lower/ir.h"

namespace kirari::gpu::vk::net {

enum class BlobType : std::uint8_t { F32, F16 };

// Weights of a direct Conv: ONNX [cout][cin / groups][kh][kw] to [groups × blocks][kh][kw][cin /
// groups][lanes], one block carrying lanes output channels of the same group, padded with zeros
// (net_conv.comp).
std::vector<std::byte> conv_weights(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes,
                                    BlobType type);

// The conv_weights layout in float16, each pair of input channels (even ci, ci + 1) interleaved: the half of
// output l of channel ci + c at place 2l + c of their 2 × lanes halves; cin / groups padded to an even number
// with a zero channel (net_conv.glsl, KIRARI_CONV_DOT2).
std::vector<std::byte> conv_weights_pairs(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes);

// Same layout from the ONNX weights of a ConvTranspose [cin][cout / groups][kh][kw].
std::vector<std::byte> conv_transpose_weights(const lower::Tensor& w, std::uint32_t groups,
                                              std::uint32_t lanes);

// Weights of a Conv on cooperative matrices: the B matrix of the implicit product, K × Np in float16, row k =
// (ky × kw + kx) × cinp + ci (cinp: cin rounded up to 16, zero padding rows), column = output channel (Np:
// cout rounded up to 16, zero columns). Single group.
std::vector<std::byte> matrix_weights(const lower::Tensor& w, std::uint32_t cin_padded,
                                      std::uint32_t cout_padded);

// The same B matrix stored by contiguous 16 × 16 tiles, in the order the kernel reads them: tile (k / 16, j)
// from half (k / 16 × Np / 16 + j) × 256, its 16 rows of 16 output channels in a row (modules
// net_conv_coopmat_tb_*, KIRARI_COOPMAT_TILED_B). Same values as matrix_weights, another order.
std::vector<std::byte> matrix_weights_tiled(const lower::Tensor& w, std::uint32_t cin_padded,
                                            std::uint32_t cout_padded);

// The same tiles, in the same order, each stored in columns: element (r, c) of the tile at half c × 16 + r
// (net_conv_coopmat.glsl and net_conv_cn_wino_f16.comp with B_COLS, trial --vk-weights-columns). On RDNA 3
// and 4, each lane of a WMMA reads one column of B: its halves are then contiguous. Same values, another
// order.
std::vector<std::byte> matrix_weights_columns(const lower::Tensor& w, std::uint32_t cin_padded,
                                              std::uint32_t cout_padded);

// Weights of an INT8 Conv (cooperative matrices, dot4): the same B matrix as INT8 bytes
// (lower::recover_int8_weights), K × Np bytes, zero padding rows and columns.
std::vector<std::byte> matrix_weights_bytes(const lower::Dims& dims, const std::vector<std::uint8_t>& bytes,
                                            std::uint32_t cin_padded, std::uint32_t cout_padded);

// Weights of a 3 × 3 Conv through Winograd F(2×2, 3×3): U = G g Gᵀ of each (cout, cin) pair, 4 × 4 values,
// stored [block][cin][position][lanes] (in float or float16), one block carrying lanes output channels padded
// with zeros (net_conv_wino.glsl). Single group.
std::vector<std::byte> winograd_weights(const lower::Tensor& w, std::uint32_t lanes, BlobType type);

// One vector per output channel in float (bias, PRelu slope), padded with zeros up to count; absent
// (nullptr): zeros.
std::vector<std::byte> channel_floats(const lower::Tensor* values, std::uint32_t count);

// Biases then scales of the INT8 kernels, 2 × count floats: the biases padded with zeros, then in_scale ×
// scale of each output channel (net_conv_coopmat_int8.glsl, bias.v[count + channel]).
std::vector<std::byte> int8_bias_and_scales(const lower::Tensor* bias,
                                            const std::vector<float>& channel_scale, float in_scale,
                                            std::uint32_t count);

// A constant read as a tensor by a kernel: its values in its type, in row order.
std::vector<std::byte> constant_blob(const lower::Tensor& constant);

}  // namespace kirari::gpu::vk::net
