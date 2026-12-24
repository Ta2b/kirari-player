// Facade of the native FP16 SPAN kernels: choice of the body, weights and launches.
#include "gpu/nvidia/nets/span/net.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/kernels/card.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kStored = 64;  // channels of the package (gpu/span_fp8/package.h)

// Packed weights [outs][taps][groups × kStored] (the package) -> [outs][taps][groups × ch]: the first ch
// inputs of each group. The kept outputs are the first outs, which already follow each other.
std::vector<std::uint16_t> narrow(const std::uint16_t* from, std::size_t outs, std::size_t taps,
                                  std::size_t groups, std::size_t ch) {
  std::vector<std::uint16_t> out(outs * taps * groups * ch);
  std::size_t at = 0;
  for (std::size_t o = 0; o < outs; ++o)
    for (std::size_t t = 0; t < taps; ++t)
      for (std::size_t g = 0; g < groups; ++g)
        for (std::size_t c = 0; c < ch; ++c) out[at++] = from[((o * taps + t) * groups + g) * kStored + c];
  return out;
}

// The weights of a model with ch real channels stored in 64 with zeros, reduced to ch. The biases and conv_1
// (16 inputs) are already read at the start of their arrays: their views stay those of the package.
struct Narrowed {
  std::vector<std::vector<std::uint16_t>> store;
  SpanFp8Weights weights;

  Narrowed(const SpanFp8Weights& from, std::size_t ch) : weights(from) {
    const auto keep = [&](SpanFp8ConvView& view, std::size_t outs, std::size_t taps, std::size_t groups) {
      store.push_back(narrow(view.weights, outs, taps, groups, ch));
      view.weights = store.back().data();
    };
    store.reserve(4 * SpanFp8Weights::kBlocks + 2);
    for (int b = 0; b < from.blocks; ++b) {
      for (auto& conv : weights.conv[b]) keep(conv, ch, 9, 1);
      keep(weights.attention[b], ch, 1, 1);
    }
    keep(weights.concat, ch, 1, 4);
    keep(weights.pixel, 48, 9, 1);
  }
};

}  // namespace

struct SpanFp8Net::Impl {
  std::unique_ptr<SpanFp8Body> body;
};

SpanFp8Net::SpanFp8Net(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SpanFp8Net::~SpanFp8Net() = default;

// Ampere (sm 8.6 and 8.7, RTX 30): its code passes every test on an L4, which runs it too, but no RTX 30 has
// been measured; parity at load time judges. The 8.6 binary does not run on sm 8.0 (A100). Turing (sm 7.5) is
// measured on a T4: its own kernels (turing.cu), and for the f32 sums the direct ones, by two m16n8k8 mma and
// synchronous copies.
bool SpanFp8Net::supported_fp16_device(int major, int minor) {
  return ((major == 7 && minor == 5) || (major == 8 && (minor == 6 || minor == 7 || minor == 9)) ||
          (major == 12 && minor == 0));
}

bool SpanFp8Net::resident_winograd(int channels) {
  Card card;
  int device = 0, shared = 0;
  if (read_card(card) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return shared >= (card.turing ? span_turing_shared(channels) : span_resident_shared(channels));
}

bool SpanFp8Net::resident_runs() {
  Card card;
  if (read_card(card) == cudaSuccess) return !card.turing;
  static_cast<void>(cudaGetLastError());
  return false;
}

std::int64_t SpanFp8Net::workspace_bytes() const {
  return impl_->body->workspace_bytes();
}

void SpanFp8Net::bind(void* workspace) {
  impl_->body->bind(workspace);
}

std::unique_ptr<SpanFp8Net> SpanFp8Net::create(const SpanFp8Weights& weights, int height, int width,
                                               SpanFp8Status& status, std::string& error) {
  // At least two blocks: the first and the last each write their slice of the concatenation.
  if (weights.blocks < 2 || weights.blocks > SpanFp8Weights::kBlocks) {
    status = SpanFp8Status::Failed;
    error = "number of blocks outside 2 to 8";
    return nullptr;
  }
  if (weights.channels != 48 && weights.channels != kStored) {
    status = SpanFp8Status::Failed;
    error = "real channels outside 48 and 64";
    return nullptr;
  }
  const bool narrow48 = weights.channels == 48;
  auto impl = std::make_unique<Impl>();
  const bool runs = weights.winograd == SpanWinograd::ResidentRuns;
  if (weights.winograd != SpanWinograd::Resident && !runs) {
    impl->body = make_span_fp8_body16(height, width, weights.channels, weights.sums);
  } else if (Card card; resident_winograd(weights.channels) && read_card(card) == cudaSuccess) {
    impl->body = card.turing ? make_span_turing_body(height, width, weights.channels)
                             : make_span_resident_body(height, width, weights.channels, runs);
  } else {
    status = SpanFp8Status::Failed;
    error = "the resident Winograd needs more shared memory than a block has on this card";
    return nullptr;
  }
  bool sent = false;
  if (narrow48) {
    const Narrowed narrowed(weights, 48);
    sent = impl->body->upload(narrowed.weights, status, error);
  } else {
    sent = impl->body->upload(weights, status, error);
  }
  if (!sent) return nullptr;
  // The pageable weights go out on the default stream. The first inference may be queued on a non-blocking
  // stream that does not automatically join the transfer.
  if (const auto e = cudaStreamSynchronize(nullptr); e != cudaSuccess) {
    status = e == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
    error = cudaGetErrorString(e);
    return nullptr;
  }
  return std::unique_ptr<SpanFp8Net>(new SpanFp8Net(std::move(impl)));
}

bool SpanFp8Net::launch(cudaStream_t stream, const void* input, void* output, std::string& error) {
  return launch_body(stream, input, error) && launch_tail(stream, output, {}, error);
}

bool SpanFp8Net::launch_body(cudaStream_t stream, const void* input, std::string& error) {
  return impl_->body->launch_body(stream, input, error);
}

bool SpanFp8Net::launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error) {
  return impl_->body->launch_tail(stream, output, ring, error);
}

kernels::SpanTileGrid SpanFp8Net::tile_grid() const {
  return impl_->body->tile_grid();
}

void SpanFp8Net::pack_tile_layers(std::span<const std::uint8_t> core, std::uint32_t* body) const {
  impl_->body->pack_tile_layers(core, body);
}

void SpanFp8Net::set_tile_masks(const std::uint32_t* region, const std::uint32_t* core, bool layered) {
  impl_->body->set_tile_masks(region, core, layered);
}

bool SpanFp8Net::shift_output(cudaStream_t stream, const void* from, void* to, int dx, int dy,
                              std::string& error) {
  return impl_->body->shift_output(stream, from, to, dx, dy, error);
}

}  // namespace kirari::gpu::cuda
