// The IFNet of GMFSS Fortuna Union under CUDA (net.h, GmfssIfnetNative): the blocks of RIFE (nets/rife), here
// without encodings nor features, whose masks add up as the flows do. Reference: the IFNet of RIFE (arXiv
// 2011.06294) as GMFSS Fortuna Union exports it (tools/gmfss/export_gmfss.py).
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/gmfss/ifnet_image.h"
#include "gpu/nvidia/nets/gmfss/net.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/trunk.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::int64_t kHalf = 2;  // bytes

class Ifnet final : public GmfssIfnetNative {
 public:
  Ifnet(int height, int width) : height_(height), width_(width) {}

  std::expected<void, Refusal> create(const std::array<RifeNativePiece, kIfnetBlocks>& pieces,
                                      cudaStream_t stream) {
    blocks_.reserve(pieces.size());
    for (const RifeNativePiece& piece : pieces)
      if (auto ok = add(piece, stream); !ok) return ok;
    // The uploads on stream finished before another lane launches the network.
    if (auto ok = cuda_check(cudaStreamSynchronize(stream), "weights"); !ok) return ok;
    if (auto ok = cuda_check(allocate(), "tensors"); !ok) return ok;
    return spare_memory();
  }

  cudaError_t run(cudaStream_t stream, const void* a, const void* b, const void* time,
                  void* out) const override {
    if (a == nullptr || b == nullptr || time == nullptr || out == nullptr) return cudaErrorInvalidValue;
    const IfnetPair pair{.images = {a, b}, .height = height_, .width = width_};
    cudaError_t error = keep_pair(pair, frames_[0].texels, frames_[1].texels, stream);
    rife::Glue::Inputs in{.a = frames_.data(), .b = &frames_[1], .time = time};
    for (std::size_t k = 0; k + 1 < blocks_.size(); ++k) {
      in.tables.flow[k] = motion_.flow[k];
      in.masks[k] = motion_.mask[k];
    }
    void* const work = work_.as<void>();
    for (std::size_t k = 0; k < blocks_.size() && error == cudaSuccess; ++k) {
      const Block& block = blocks_[k];
      const rife::Tables leaves{
          .flow = {motion_.flow[k]}, .features = nullptr, .mask = block.mask.as<void>()};
      error = block.glue->run(stream, in, height_, width_, work);
      if (error == cudaSuccess) error = block.trunk.run(stream, work, {}, leaves, {});
      in.dead = block.trunk.spent();
    }
    return error == cudaSuccess ? warp_pair(pair, motion_, out, stream) : error;
  }

 private:
  struct Block {
    std::unique_ptr<rife::Glue> glue;
    rife::Trunk trunk;
    DeviceBuffer flow, mask;  // the tables where it leaves them
  };

  std::int64_t pixels() const { return std::int64_t{height_} * width_; }

  std::expected<void, Refusal> add(const RifeNativePiece& piece, cudaStream_t stream) {
    const std::size_t k = blocks_.size();
    const int reduce = 8 >> k;
    const std::string name = std::format("block {}", k);
    auto trunk = rife::Trunk::create(name, piece, rife::Head::Gives::kFlow, height_ / (4 * reduce),
                                     width_ / (4 * reduce), stream);
    if (!trunk) return std::unexpected(std::move(trunk.error()));
    cudaError_t error = cudaSuccess;
    auto glue = rife::Glue::create(piece.front(), reduce, k == 0 ? 0 : 2 * reduce, stream, error);
    if (!glue) return not_made(error, name + ", input");
    work_bytes_ =
        std::max(work_bytes_, pixels() / (std::int64_t{4} * reduce * reduce) * piece.front().cout * kHalf);
    blocks_.push_back({.glue = std::move(glue), .trunk = std::move(*trunk), .flow = {}, .mask = {}});
    return {};
  }

  cudaError_t allocate() {
    cudaError_t error = work_.allocate(static_cast<std::size_t>(work_bytes_));
    for (std::size_t k = 0; k < blocks_.size() && error == cudaSuccess; ++k) {
      Block& block = blocks_[k];
      rife::FlowTable& table = motion_.flow[k];
      table.height = height_ / (8 >> k);
      table.width = width_ / (8 >> k);
      const std::size_t mask = static_cast<std::size_t>(table.height) *
                               static_cast<std::size_t>(table.width) * static_cast<std::size_t>(kHalf);
      error = block.flow.allocate(4 * mask);
      if (error == cudaSuccess) error = block.mask.allocate(mask);
      table.data = block.flow.as<void>();
      motion_.mask[k] = block.mask.as<void>();
    }
    std::array<TexelImage, 2> images;
    images.fill({.height = height_, .width = width_, .texels = Texels::kColoursInHalves});
    if (error == cudaSuccess) error = textures_.create(images);
    if (error != cudaSuccess) return error;
    for (std::size_t i = 0; i < frames_.size(); ++i) {
      frames_[i].texels.colours[0] = textures_.texels(i);
      frames_[i].textures[0] = textures_.texture(i);
    }
    return cudaSuccess;
  }

  // As RIFE's (RifeFusedEngine::spare_memory).
  std::expected<void, Refusal> spare_memory() {
    Card card;
    if (auto ok = cuda_check(read_card(card), "card"); !ok) return ok;
    // The texels of the pair, the image, the flows and the masks of four sizes.
    std::int64_t written = pixels() * 2 * 4 * kHalf + pixels() * 3 * kHalf + pixels() * 5 * kHalf * 85 / 64;
    for (const Block& block : blocks_) written += block.trunk.written();
    if (written <= card.cache) return {};
    for (Block& block : blocks_)
      if (still_held(block.trunk.written(), card.cache)) block.trunk.throw_away();
    return {};
  }

  int height_, width_;
  std::vector<Block> blocks_;
  Textures textures_;
  DeviceBuffer work_;  // what a first convolution leaves to the second
  std::int64_t work_bytes_ = 0;
  std::array<rife::Frame, 2> frames_;
  IfnetMotion motion_;
};

}  // namespace

std::unique_ptr<GmfssIfnetNative> GmfssIfnetNative::create(
    const std::array<RifeNativePiece, kIfnetBlocks>& pieces, int height, int width, cudaStream_t stream,
    std::string& error) {
  // Three halvings in the blocks, from the coarsest scale.
  if (height <= 0 || width <= 0 || height % 32 != 0 || width % 32 != 0) {
    error = "expected IFNet size: multiples of 32";
    return nullptr;
  }
  auto ifnet = std::make_unique<Ifnet>(height, width);
  if (auto ok = ifnet->create(pieces, stream); !ok) {
    error = std::move(ok.error().detail);
    return nullptr;
  }
  return ifnet;
}

}  // namespace kirari::gpu::cuda
