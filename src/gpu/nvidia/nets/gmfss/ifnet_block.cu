// The launches of a block of GMFSS's IFNet (nets/gmfss/ifnet_block.h).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <span>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/gmfss/ifnet_block.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

// A layer on the common kernels, by slices of 16 inputs and tiles of 16 outputs: 3 × 3 of stride 2, or
// transposed.
class Common {
 public:
  // height × width: of the input. pitch: channels per pixel of the output. gap: the pixels of the input
  // between a row and the next.
  cudaError_t create(const RifeNativeConv& conv, int height, int width, int pitch, int gap,
                     cudaStream_t stream) {
    const cn::Kind kind = conv.transposed ? cn::Kind::kPhase : cn::Kind::kHalf;
    const int rows = conv.transposed ? 2 : 1;
    const cn::Dense dense = cn::dense_weights(conv, kind, pad16(conv.cin));
    launch_ = cn::pick_for(kind, kTile, kTile, rows);
    if (launch_ == nullptr) return cudaErrorInvalidValue;

    p_.ih = height;
    p_.iw = width;
    p_.in_ld = p_.cin = dense.cin;
    p_.in_gap = gap;
    p_.oh = conv.transposed ? height : height / 2;
    p_.ow = conv.transposed ? width : width / 2;
    p_.out_ld = p_.out_ch = pitch;
    p_.tiles = dense.cout / kTile;
    const int tall = cn::kWarps * rows;
    grid_ = dim3(static_cast<unsigned>((p_.ow + cn::kTW - 1) / cn::kTW),
                 static_cast<unsigned>((p_.oh + tall - 1) / tall),
                 static_cast<unsigned>(dense.phases * p_.tiles));
    shared_ = cn::smem_bytes(kTile, kTile, cn::kernel_size(kind), cn::stride_of(kind), rows);
    return upload(conv, dense, stream);
  }

  cudaError_t run(cudaStream_t stream, const void* in, void* out) const {
    cn::Params p = p_;
    p.in = static_cast<const __half*>(in);
    p.out = static_cast<__half*>(out);
    launch_(grid_, shared_, stream, p);
    return cudaGetLastError();
  }

 private:
  static constexpr int kTile = 16;

  cudaError_t upload(const RifeNativeConv& conv, const cn::Dense& dense, cudaStream_t stream) {
    const std::vector<std::uint32_t> packed = cn::packed_weights(dense, kTile);
    cudaError_t error = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    if (error == cudaSuccess)
      error = bias_.upload(dense.bias.data(), dense.bias.size() * sizeof(float), stream);
    if (error == cudaSuccess && !conv.slope.empty()) {
      std::vector<float> slope(static_cast<std::size_t>(dense.cout), 0.F);
      std::copy(conv.slope.begin(), conv.slope.end(), slope.begin());
      error = slope_.upload(slope.data(), slope.size() * sizeof(float), stream);
      p_.slope = slope_.as<const float>();
    }
    p_.w = weights_.as<const uint4>();
    p_.bias = bias_.as<const float>();
    return error;
  }

  cn::Params p_;
  cn::Launch launch_ = nullptr;
  dim3 grid_;
  int shared_ = 0;
  DeviceBuffer weights_, bias_, slope_;
};

class Block final : public GmfssIfnetBlock {
 public:
  cudaError_t create(const RifeNativePiece& piece, int height, int width, cudaStream_t stream) {
    const RifeNativeConv& first = piece.front();
    work_bytes_ = static_cast<std::size_t>(height / 2) * static_cast<std::size_t>(width / 2) *
                  static_cast<std::size_t>(first.cout) * sizeof(__half);
    cudaError_t error = first_.create(first, height, width, first.cout, 0, stream);
    if (error == cudaSuccess) second_ = Down::create(piece[1], height / 2, width / 2, 1, stream, error);
    if (second_ == nullptr) return error;
    chain_ = residual::Chain::create(residuals(piece), height / 4, width / 4, 1, stream, error);
    if (chain_ == nullptr) return error;
    return last_.create(piece.back(), height / 4, width / 4, kPitchOut, chain_->gaps().pixels, stream);
  }

  // Of a piece of at least three layers, those between the second and the last.
  static std::span<const RifeNativeConv> residuals(const RifeNativePiece& piece) {
    return std::span(piece).subspan(2, piece.size() - 3);
  }

  std::size_t work_bytes() const override { return work_bytes_; }

  cudaError_t run(cudaStream_t stream, const void* in, void* work, void* out) const override {
    cudaError_t error = first_.run(stream, in, work);
    if (error == cudaSuccess) error = second_->run(stream, work, chain_->input(), chain_->gaps(), {});
    if (error == cudaSuccess)
      error = chain_->run(stream, dead_bytes(work, static_cast<std::int64_t>(work_bytes_)));
    return error == cudaSuccess ? last_.run(stream, chain_->output(), out) : error;
  }

 private:
  Common first_, last_;
  std::unique_ptr<Down> second_;
  std::unique_ptr<residual::Chain> chain_;
  std::size_t work_bytes_ = 0;
};

// Whether the layers are those of a block, each at the channels of the one before.
bool fits(const RifeNativePiece& piece) {
  if (piece.size() < 4) return false;
  const RifeNativeConv &first = piece.front(), &second = piece[1], &last = piece.back();
  const auto alike = [&](const RifeNativeConv& layer) {
    return residual::takes(layer) && layer.cin == second.cout;
  };
  const auto plain = [](const RifeNativeConv& layer) { return layer.stride == 2 && layer.scale.empty(); };
  return plain(first) && !first.transposed && pad16(first.cin) == GmfssIfnetBlock::kPitchIn &&
         Down::takes(second) && second.cin == first.cout && second.cin % 16 == 0 &&
         std::ranges::all_of(Block::residuals(piece), alike) && plain(last) && last.transposed &&
         last.cin == second.cout && last.cout == GmfssIfnetBlock::kPitchOut;
}

}  // namespace

std::unique_ptr<GmfssIfnetBlock> GmfssIfnetBlock::create(const RifeNativePiece& piece, int height, int width,
                                                         cudaStream_t stream, std::string& error) {
  if (height <= 0 || width <= 0 || height % 4 != 0 || width % 4 != 0 || !fits(piece)) {
    error = "layers outside the kernels";
    return nullptr;
  }
  auto block = std::make_unique<Block>();
  if (const cudaError_t result = block->create(piece, height, width, stream); result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = cudaGetErrorString(result);
    return nullptr;
  }
  return block;
}

}  // namespace kirari::gpu::cuda
