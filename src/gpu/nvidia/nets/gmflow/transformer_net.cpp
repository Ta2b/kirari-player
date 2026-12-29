// GMFlow's transformer under CUDA (net.h): the plan and the regions checked, for resident_transformer.cu.
// Reference: GMFlow (arXiv 2111.13680).
#include <cstdint>
#include <limits>
#include <utility>

#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_mlp.h"

namespace kirari::gpu::cuda {
namespace {

constexpr auto kBlocks = static_cast<std::size_t>(onnx::kGmflowBlocks);

bool aligned(const void* p) {
  return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}

bool overlaps(const void* a, std::size_t na, const void* b, std::size_t nb) {
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x < na : x - y < nb;
}

bool check_plans(const onnx::GmflowAttention& attention, const onnx::GmflowMlp& mlp, std::string& error) {
  if (attention.tensors != 1 + 3 * onnx::kGmflowBlocks || mlp.layers.size() != kBlocks ||
      mlp.uses.size() != 2 * kBlocks) {
    error = "GMFlow transformer: six blocks expected at both scales";
    return false;
  }
  if (auto checked = onnx::gmflow_attention_check(attention); !checked) {
    error = std::move(checked.error().detail);
    return false;
  }
  if (auto checked = onnx::gmflow_mlp_check(mlp); !checked) {
    error = std::move(checked.error().detail);
    return false;
  }
  int in = attention.input;
  for (std::size_t block = 0; block < kBlocks; ++block) {
    if (attention.ops[3 * block].query != in) {
      error = "GMFlow transformer: a block does not read the previous one's output";
      return false;
    }
    in = attention.ops[3 * block + 2].out;
  }
  return true;
}

}  // namespace

std::unique_ptr<GmflowTransformerNet> GmflowTransformerNet::create(const onnx::GmflowAttention& attention,
                                                                   const onnx::GmflowMlp& mlp, int scale,
                                                                   int height, int width,
                                                                   std::string& error) {
  const std::uint64_t batch = scale == 0 ? 2 : 4;
  const auto area = static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width);
  // The tokens of a launch are ints, and its launches round them.
  if (scale < 0 || scale > 1 || height < 1 || width < 1 ||
      area > (std::numeric_limits<int>::max() - 128) / batch) {
    error = "GMFlow transformer: invalid scale or token grid";
    return nullptr;
  }
  if (!check_plans(attention, mlp, error)) return nullptr;
  bands::Card card;
  if (!resident::read_card(card, error)) return nullptr;
  return make_resident_transformer(attention, mlp, scale, height, width, card, error);
}

cudaError_t GmflowTransformerNet::run(cudaStream_t stream, const void* in, void* out, void* scratch) const {
  if (!aligned(in) || !aligned(out) || !aligned(scratch) || overlaps(in, token_bytes_, out, token_bytes_) ||
      overlaps(scratch, scratch_bytes_, in, token_bytes_) ||
      overlaps(scratch, scratch_bytes_, out, token_bytes_))
    return cudaErrorInvalidValue;
  return launch_blocks(stream, in, out, scratch);
}

}  // namespace kirari::gpu::cuda
