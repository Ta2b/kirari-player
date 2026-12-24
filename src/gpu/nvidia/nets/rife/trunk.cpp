#include "gpu/nvidia/nets/rife/trunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>

#include "gpu/nvidia/cuda_status.h"

namespace kirari::gpu::cuda::rife {

std::expected<Trunk, Refusal> Trunk::create(std::string_view name, const RifeNativePiece& piece,
                                            Head::Gives gives, int height, int width, cudaStream_t loading) {
  const auto refused = [name](cudaError_t error, std::string_view part) {
    return not_made(error, std::format("{}, {}", name, part));
  };
  constexpr std::size_t kAround = 3;  // the first two layers and the last one
  const auto broken = [](const RifeNativeConv& a, const RifeNativeConv& b) { return a.cout != b.cin; };
  if (piece.size() <= kAround || std::ranges::adjacent_find(piece, broken) != piece.end())
    return refused(cudaErrorInvalidValue, "layers");
  Trunk trunk;
  trunk.in_bytes_ = std::int64_t{4} * height * width * piece[1].cin * static_cast<int>(sizeof(std::uint16_t));
  cudaError_t error = cudaSuccess;
  trunk.down_ = Down::create(piece[1], 2 * height, 2 * width, 1, loading, error);
  if (!trunk.down_) return refused(error, "second convolution");
  trunk.chain_ = residual::Chain::create(std::span(piece).subspan(2, piece.size() - kAround), height, width,
                                         1, loading, error);
  if (!trunk.chain_) return refused(error, "residual layers");
  trunk.head_ = Head::create(piece.back(), gives, height, width, loading, error);
  if (!trunk.head_) return refused(error, "last layer");
  return trunk;
}

std::expected<void, Refusal> Trunk::run(cudaStream_t stream, void* in, const Dead& dead, const Tables& tables,
                                        const Motion& motion) const {
  if (auto ok = cuda_check(down_->run(stream, in, chain_->input(), chain_->gaps(), asked(dead)),
                           "second convolution");
      !ok)
    return ok;
  if (auto ok = cuda_check(chain_->run(stream, asked(dead_bytes(in, in_bytes_))), "residual layers"); !ok)
    return ok;
  return cuda_check(head_->run(stream, *chain_, asked(chain_->aside()), tables, motion), "end of a block");
}

}  // namespace kirari::gpu::cuda::rife
