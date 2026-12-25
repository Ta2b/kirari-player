// The kernels that reach their buffers by the addresses of their push block (Recorder::dispatch_reaching):
// the views that they declare order them among themselves and with those that have bindings.
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kirari_vk_compute_tests_spirv.h"
#include "rig.h"

namespace kirari::gpu::vk::test {
namespace {

constexpr std::uint32_t kWords = 1000;
constexpr VkDeviceSize kBytes = VkDeviceSize{kWords} * 4;

struct Push {
  VkDeviceAddress from;
  VkDeviceAddress to;
  std::uint32_t count;
  std::uint32_t unused = 0;
};

const Pipeline& reaching(Rig& rig) {
  return *require_value(rig.pipelines->get(
      {.shader = "reaching", .push_bytes = sizeof(Push), .spirv = test_shaders::words("reaching")}));
}

// to = from + 1, word by word.
Done one_more(Rig& rig, Recorder& recorder, const BufferView& from, const BufferView& to) {
  const Push push{
      .from = address_of(*rig.context, from), .to = address_of(*rig.context, to), .count = kWords};
  return recorder.dispatch_reaching(reaching(rig),
                                    {.reads = std::span(&from, 1), .writes = std::span(&to, 1)},
                                    detail::bytes_of(push), {(kWords + 63) / 64, 1, 1});
}

Rig make_reaching_rig() {
  Rig rig = make_rig();
  if (!rig.context->caps().enabled.buffer_device_address) SKIP("no buffer addresses on this device");
  return rig;
}

}  // namespace

TEST_CASE("execution: buffers reached by address, ordered by what is declared", "[vk_compute][execution]") {
  Rig rig = make_reaching_rig();
  // Views in one buffer, their addresses counting their offsets.
  const Buffer all = make_buffer(rig, 4 * 4096);
  std::array<BufferView, 4> parts;
  for (std::size_t i = 0; i < parts.size(); ++i) parts[i] = require_value(all.view(i * 4096, kBytes));
  const auto& [a, b, c, d] = parts;
  CHECK(address_of(*rig.context, b) == address_of(*rig.context, a) + 4096);
  std::vector<std::uint32_t> values(kWords);
  std::iota(values.begin(), values.end(), 5U);
  write_bytes(rig, all, std::as_bytes(std::span(values)));

  const std::unique_ptr<Recording> recording = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = one_more(rig, r, a, b); !ok) return ok;
    if (auto ok = one_more(rig, r, b, c); !ok) return ok;
    return one_more(rig, r, a, d);
  });
  CHECK(recording->dispatches() == 3);
  // The second one reads what the first one writes; the third one depends on neither.
  CHECK(recording->barriers() == 1);
  for (int replay = 0; replay < 2; ++replay) run(rig, *recording);
  const auto left = read_as<std::uint32_t>(rig, all, 4 * 1024);
  for (std::size_t i = 0; i < kWords; ++i) {
    INFO(i);
    REQUIRE(left[i] == values[i]);
    REQUIRE(left[1024 + i] == values[i] + 1);
    REQUIRE(left[2048 + i] == values[i] + 2);
    REQUIRE(left[3072 + i] == values[i] + 1);
  }

  // A command that has its own way to name a buffer waits for them all the same.
  const std::unique_ptr<Recording> after = record(rig, [&](Recorder& r) -> Done {
    if (auto ok = r.fill(a, 7); !ok) return ok;
    if (auto ok = one_more(rig, r, a, b); !ok) return ok;
    return r.fill(b, 9);
  });
  CHECK(after->barriers() == 2);
}

TEST_CASE("execution: refusals of a dispatch by address", "[vk_compute][execution]") {
  Rig rig = make_reaching_rig();
  const Buffer buffer = make_buffer(rig, 2 * 4096);
  const BufferView from = require_value(buffer.view(0, kBytes)),
                   to = require_value(buffer.view(4096, kBytes));
  CHECK(address_of(*rig.context, {}) == 0);
  Recorder recorder = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_refusal(one_more(rig, recorder, {}, to), RefusalCode::InputMismatch);
  const std::array<std::byte, 8> little{};
  require_refusal(recorder.dispatch_reaching(reaching(rig), {.reads = std::span(&from, 1), .writes = {}},
                                             little, {1, 1, 1}),
                  RefusalCode::InputMismatch);
  const Push push{};
  require_refusal(recorder.dispatch_reaching(reaching(rig), {}, detail::bytes_of(push), {0, 1, 1}),
                  RefusalCode::FeatureUnavailable);
}

}  // namespace kirari::gpu::vk::test
