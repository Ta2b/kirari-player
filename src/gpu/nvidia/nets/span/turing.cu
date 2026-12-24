// The native SPAN of an RTX 20 (docs/cuda-kernels.md, "SPAN on an RTX 20"), behind SpanFp8Body like
// nets/span/resident.cu: the blocks by nets/span/turing_block.cuh, in f16, the linear layers around them by
// nets/span/turing_linear.cuh, in f32.
//
// Layer after layer, each on the whole image. The bands of the cards that came after keep three tensors in
// their L2; the few rows that fit in the 3 to 6 MB of these ones would take thousands of launches.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/span/joined.h"
#include "gpu/nvidia/nets/span/lines.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/shares.h"
#include "gpu/nvidia/nets/span/turing_block.cuh"
#include "gpu/nvidia/nets/span/turing_linear.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace sn = span_native;
namespace st = span_native::turing;

using span_lines::Layout;
using st::Layer;

// The first block's output, which waits for conv_cat; what a block gives the next one; the two ReLUs of a
// block. conv_cat's output takes the place of the second one.
enum Tensor : std::uint8_t { kS, kX, kT1, kT2, kTensors };

// The zeros around the tensors: other networks have written in the work area since the last image. The rows
// next to the image; then, in each row, the pixels that a cell across its edge reads, and the last one of
// all, which is on the left of the next row.
template <int C>
__global__ void surround(char* const tensors, const std::int64_t apart, const Layout image) {
  constexpr int kPiece = 16, kPieces = C / 8;  // bytes of eight channels of a pixel
  const int row = static_cast<int>(image.row()) / kPiece, after = (-image.width & 3) + 1;
  const int end = (after + 1) * kPieces, all = 2 * row + (span_lines::kAbove + image.height) * end;
  const int threads = static_cast<int>(gridDim.x * blockDim.x);
#pragma unroll 1
  for (int n = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); n < kTensors * all; n += threads) {
    const int tensor = n / all, i = n - tensor * all, v = i - 2 * row, pixel = v % end / kPieces;
    const std::int64_t at =
        v < 0 ? image.at(i < row ? -1 : image.height, 0, 0) + i % row * kPiece
              : image.at(v / end - span_lines::kAbove,
                         pixel < after ? image.width + pixel : (image.blocks() + 1) * span_lines::kSpan - 1,
                         v % kPieces * 8);
    *reinterpret_cast<uint4*>(tensors + tensor * apart + at) = make_uint4(0U, 0U, 0U, 0U);
  }
}

template <int C>
class TuringBody final : public SpanFp8Body {
  static constexpr int kBlocks = SpanFp8Weights::kBlocks;

 public:
  // The most that a block of its kernels takes.
  static constexpr int kShared = std::max(st::Shape<C>::kShared, st::LinearShape<C, Layer::kPixel>::kShared);

  TuringBody(int height, int width) : image_{height / 2, width / 2, C} {}

  bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) override {
    used_ = weights.blocks;
    const auto sent = [&](cudaError_t result) {
      if (result == cudaSuccess) return true;
      static_cast<void>(cudaGetLastError());
      status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
      error = std::string("resident SPAN weights: ") + cudaGetErrorString(result);
      return false;
    };
    const auto put = [&](DeviceBuffer& to, const std::vector<std::uint32_t>& packed) {
      return sent(to.upload(packed.data(), packed.size() * sizeof(std::uint32_t)));
    };
    if (!sent(prepare())) return false;
    const std::vector<float> image = sn::image_weights(weights.first, C);
    const sn::Joined joined = sn::join(weights.concat, weights.first, C);
    std::vector<float> pixel(static_cast<std::size_t>(st::LinearShape<C, Layer::kPixel>::kOut) * 9 * C);
    for (std::size_t i = 0; i < pixel.size(); ++i) pixel[i] = sn::weight(weights.pixel.weights[i]);
    if (!put(first_, st::pack_linear<C, Layer::kFirst>(nullptr, image.data(), weights.first.bias)) ||
        !put(concat_, st::pack_linear<C, Layer::kConcat>(joined.tensors.data(), joined.image.data(),
                                                         joined.bias.data())) ||
        !put(pixel_, st::pack_linear<C, Layer::kPixel>(pixel.data(), nullptr, weights.pixel.bias)))
      return false;
    for (int b = 0; b < used_; ++b)
      for (int i = 0; i < 3; ++i) {
        const SpanFp8ConvView &conv = weights.conv[b][i], &gate = weights.attention[b];
        conv_[b][i].back = (b * 3 + i) % 2 != 0;
        if (!put(conv_[b][i].w, st::pack<C>(conv.weights, conv_[b][i].back)) ||
            !put(conv_[b][i].fixed, st::pack_fixed<C>(conv.bias, i == 2 ? gate.weights : nullptr, gate.bias)))
          return false;
      }
    status = SpanFp8Status::Ok;
    return true;
  }

  std::int64_t workspace_bytes() const override { return kTensors * image_.bytes(); }

  void bind(void* workspace) override { tensors_ = static_cast<char*>(workspace); }

  bool launch_body(cudaStream_t stream, const void* input, std::string& error) override {
    if (tensors_ == nullptr) {
      error = "work area missing";
      return false;
    }
    static_cast<void>(cudaGetLastError());
    surround<C><<<sms_, st::kLinearThreads, 0, stream>>>(tensors_, image_.bytes(), image_);
    const auto* const image = static_cast<const char*>(input);
    // Each launch takes the way of the one before back: the first block goes down.
    linear<Layer::kFirst>(stream, first_, {.image = image, .out = tensor(kX), .back = true});
    for (int b = 0; b < used_; ++b) {
      const Tensor from = b == 1 ? kS : kX;
      block<false>(stream, conv_[b][0], from, kT1);
      block<false>(stream, conv_[b][1], kT1, kT2);
      block<true>(stream, conv_[b][2], kT2, b == 0 ? kS : kX, from);
    }
    linear<Layer::kConcat>(stream, concat_,
                           {.image = image,
                            .in = {tensor(kS), tensor(kX), tensor(kT1)},
                            .out = tensor(kT2),
                            .back = used_ % 2 != 0});
    return !failed(error);
  }

  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error) override {
    if (tensors_ == nullptr) {
      error = "work area missing";
      return false;
    }
    if (output == nullptr && ring.surface.object == 0) {
      error = "neither output nor surface";
      return false;
    }
    linear<Layer::kPixel>(stream, pixel_,
                          {.in = {tensor(kT2)},
                           .out = static_cast<char*>(output),
                           .back = used_ % 2 == 0,
                           .surface = ring.surface,
                           .surf_w = ring.width,
                           .surf_h = ring.height});
    return !failed(error);
  }

 private:
  struct Conv {
    DeviceBuffer w, fixed;
    bool back = false;
  };

  char* tensor(Tensor i) const { return tensors_ + i * image_.bytes(); }

  // One block takes the shared memory of a whole SM.
  cudaError_t prepare() {
    Card card;
    cudaError_t result = read_card(card);
    sms_ = static_cast<unsigned>(card.sms);
    shares_ = span_lines::share_out(image_.blocks(), image_.height, card.sms, st::kRows);
    tiles_ = span_lines::share_out(image_.blocks(), (image_.height + st::kHigh - 1) / st::kHigh, card.sms, 1);
    const auto allow = [&](auto* kernel, int shared) {
      if (result == cudaSuccess) result = allow_shared(kernel, shared);
    };
    allow(st::convolution<C, false>, st::Shape<C>::kShared);
    allow(st::convolution<C, true>, st::Shape<C>::kShared);
    allow(st::linear<C, Layer::kFirst>, st::LinearShape<C, Layer::kFirst>::kShared);
    allow(st::linear<C, Layer::kConcat>, st::LinearShape<C, Layer::kConcat>::kShared);
    allow(st::linear<C, Layer::kPixel>, st::LinearShape<C, Layer::kPixel>::kShared);
    return result;
  }

  template <Layer L>
  void linear(cudaStream_t stream, const DeviceBuffer& weights, st::LinearParams p) const {
    p.w = weights.as<uint4>();
    p.fh = image_.height;
    p.fw = image_.width;
    p.row = image_.row();
    p.shares = tiles_;
    st::linear<C, L><<<sms_, st::kLinearThreads, st::LinearShape<C, L>::kShared, stream>>>(p);
  }

  // A convolution of a block; Gate: the third one, with the end of the block, whose x is skip.
  template <bool Gate>
  void block(cudaStream_t stream, const Conv& conv, Tensor from, Tensor to, Tensor skip = kX) const {
    st::Params p;
    p.in = tensor(from);
    if constexpr (Gate) p.skip = tensor(skip);
    p.out = tensor(to);
    p.w = conv.w.template as<uint4>();
    p.fixed = conv.fixed.template as<uint4>();
    p.fh = image_.height;
    p.fw = image_.width;
    p.row = image_.row();
    p.shares = shares_;
    p.back = conv.back;
    st::convolution<C, Gate><<<sms_, st::Team<C, Gate>::kThreads, st::Shape<C>::kShared, stream>>>(p);
  }

  static bool failed(std::string& error) {
    const cudaError_t result = cudaGetLastError();
    if (result == cudaSuccess) return false;
    error = std::string("launch of the resident SPAN: ") + cudaGetErrorString(result);
    return true;
  }

  Layout image_;
  int used_ = kBlocks;
  unsigned sms_ = 1;
  span_lines::Shares shares_, tiles_;  // rows for the blocks, tiles for the linear layers
  DeviceBuffer first_, concat_, pixel_;
  std::array<std::array<Conv, 3>, kBlocks> conv_;
  char* tensors_ = nullptr;
};

}  // namespace

std::unique_ptr<SpanFp8Body> make_span_turing_body(int height, int width, int channels) {
  if (channels == 48) return std::make_unique<TuringBody<48>>(height, width);
  return std::make_unique<TuringBody<64>>(height, width);
}

int span_turing_shared(int channels) {
  return channels == 48 ? TuringBody<48>::kShared : TuringBody<64>::kShared;
}

}  // namespace kirari::gpu::cuda
