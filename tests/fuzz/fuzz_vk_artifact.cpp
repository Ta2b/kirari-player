// The artifact of the Vulkan engine, read back from the cache folder: the input as its body, then a valid
// artifact it damages, both with the checksum redone, which would otherwise refuse everything before the
// fields. An artifact read is written back and read the same.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <vector>

#include "core/xxh64.h"
#include "fuzz_check.h"
#include "fuzz_damage.h"
#include "fuzz_targets.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "lower/ir.h"

namespace net = kirari::gpu::vk::net;
namespace lower = kirari::lower;

namespace {

constexpr std::size_t kHeader = 12;  // the magic and the version
constexpr std::size_t kSum = 8;

// One node of each shape of attributes that holds vectors, a constant and a dispatch.
std::vector<std::byte> valid_artifact() {
  net::ArtifactData data;
  data.lowering = 1;
  data.model_id = "model";
  data.device_key = "device";
  data.graph.tensors = {{.name = "in", .kind = lower::TensorKind::Input, .dims = {1, 3, 8, 8}, .known = true},
                        {.name = "w",
                         .kind = lower::TensorKind::Constant,
                         .dims = {2},
                         .known = true,
                         .value = {.dims = {2}, .f = {0.5F, -1.0F}}},
                        {.name = "out", .dims = {1, 3, 8, 8}, .known = true}};
  data.graph.nodes = {
      {.name = "conv",
       .op = lower::OpKind::Conv,
       .attrs = lower::ConvAttrs{},
       .inputs = {0, 1},
       .outputs = {2}},
      {.name = "fill", .attrs = lower::FillAttrs{}, .outputs = {2}},
      {.name = "perm", .attrs = lower::TransposeAttrs{.perm = {0, 2, 3, 1}}, .inputs = {0}, .outputs = {2}}};
  data.graph.inputs = {0};
  data.graph.outputs = {2};
  data.graph.opset = 17;
  data.choices = {{.variant = "direct", .tuning = {4, 8}}, {}, {}};
  data.dispatches = {{.shader = "net_conv",
                      .constants = {1, 2},
                      .bindings = {{.kind = net::BindingKind::Tensor, .index = 0}},
                      .push = {3}}};
  data.shaders = {{.shader = "net_conv", .hash = 42}};
  return net::serialize(data);
}

void seal(std::vector<std::byte>& artifact) {
  const std::uint64_t sum = kirari::core::xxh64(std::span<const std::byte>(artifact));
  for (unsigned i = 0; i < kSum; ++i) artifact.push_back(static_cast<std::byte>((sum >> (8U * i)) & 0xFFU));
}

void check(const std::vector<std::byte>& artifact) {
  const auto stamp = net::read_stamp(artifact);
  const auto data = net::deserialize(artifact);
  if (!data) return;
  kirari::fuzz::require(stamp && stamp->version == net::kArtifactVersion &&
                            stamp->lowering == data->lowering && stamp->device_key == data->device_key,
                        "the stamp says what the artifact holds");
  const std::vector<std::byte> written = net::serialize(*data);
  const auto again = net::deserialize(written);
  kirari::fuzz::require(again && net::serialize(*again) == written,
                        "an artifact written back reads the same");
}

}  // namespace

int kirari::fuzz::vk_artifact(const std::uint8_t* data, std::size_t size) {
  static const std::vector<std::byte> valid = valid_artifact();
  std::vector<std::byte> artifact(valid.begin(), valid.begin() + kHeader);
  std::transform(data, data + size, std::back_inserter(artifact),
                 [](std::uint8_t byte) { return static_cast<std::byte>(byte); });
  // As received first: the sum refuses it, except the one the reader itself would take.
  check(artifact);
  seal(artifact);
  check(artifact);
  artifact.assign(valid.begin(), valid.end() - kSum);
  damage(std::span(artifact).subspan(kHeader), data, size);
  seal(artifact);
  check(artifact);
  return 0;
}
