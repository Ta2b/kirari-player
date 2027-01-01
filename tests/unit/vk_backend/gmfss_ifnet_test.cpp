// The kernels of GMFSS's IFNet between its blocks of convolutions on the Vulkan backend
// (nets/gmfss/ifnet_kernels.h), against the CPU reference in double (kernels/ref/gmfss_ifnet.h), on random
// images, layers and features: the input of each block, alone and with its first Conv, what the block found,
// from its output and from the features before its last layer, then the image. The colours are sampled at
// weights in 256ths: on noise, the worst there is for them, the inputs of the blocks stay above 70 dB under
// lavapipe.
#include "kernels/ref/gmfss_ifnet.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../vk_compute/storage_image.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/nets/gmfss/ifnet_kernels.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk::test {
namespace {

using kernels::gmfss_ifnet_inputs;
using kernels::gmfss_ifnet_reduce;
using kernels::kGmfssIfnetBlocks;
using kernels::kGmfssIfnetRead;
using kernels::ref::GmfssIfnetState;

constexpr double kLeastDb = 55.0;

// Of each block: the outputs of its first Conv, and the features before its last layer.
constexpr std::array<int, kGmfssIfnetBlocks> kFirst{96, 64, 48, 32};
constexpr std::array<int, kGmfssIfnetBlocks> kFeatures{192, 128, 96, 64};

class Draw {
 public:
  explicit Draw(std::uint32_t seed) : rng_(seed) {}
  std::vector<double> halves(std::size_t count, double least, double most) {
    std::uniform_real_distribution<double> value(least, most);
    std::vector<double> out(count);
    for (double& v : out) v = half_of(value(rng_));
    return out;
  }
  std::vector<float> weights(int count, double most) {
    std::vector<float> out;
    for (const double v : halves(static_cast<std::size_t>(count), -most, most))
      out.push_back(static_cast<float>(v));
    return out;
  }

 private:
  std::mt19937 rng_;
};

// Planes of `size` values each, one value of each at a time for a pixel, then zeros up to `pitch`.
std::vector<double> by_pixel(const std::vector<double>& planes, std::size_t size, std::size_t pitch) {
  std::vector<double> out(size * pitch, 0.0);
  for (std::size_t c = 0; c < planes.size() / size; ++c)
    for (std::size_t i = 0; i < size; ++i) out[(i * pitch) + c] = planes[(c * size) + i];
  return out;
}

// The output of a block, planes of h × w, as its network writes it (net::output_by_phase): for each feature
// its four pixels, then the four phases of the PixelShuffle, kIfnetPhaseGroup values each.
std::vector<double> by_phase_of(const std::vector<double>& y, int h, int w) {
  constexpr std::size_t kGroup = kIfnetPhaseGroup;
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::vector<double> out(4 * kGroup * area, 0.0);
  for (int row = 0; row < h; ++row)
    for (int column = 0; column < w; ++column)
      for (std::size_t o = 0; o < static_cast<std::size_t>(kGmfssIfnetRead); ++o) {
        const int feature = ((row / 2) * (w / 2)) + (column / 2);
        const int pixel = (2 * (row % 2)) + (column % 2);
        const std::size_t first = static_cast<std::size_t>((feature * 4) + pixel) * 4 * kGroup;
        const std::size_t from = (o * area) + static_cast<std::size_t>((row * w) + column);
        out[first + ((o % 4) * kGroup) + (o / 4)] = y[from];
      }
  return out;
}

// What a block found as its tables hold it: the four flows and the mask of each pixel of its input.
std::vector<double> tables_of(const std::vector<double>& y, int h, int w) {
  std::vector<double> out;
  for (int row = 0; row < 2 * h; ++row)
    for (int column = 0; column < 2 * w; ++column)
      for (int value = 0; value < 5; ++value) {
        const int channel = (4 * value) + (2 * (row % 2)) + (column % 2);
        out.push_back(y.at(static_cast<std::size_t>((((channel * h) + (row / 2)) * w) + (column / 2))));
      }
  return out;
}

std::vector<double> read_tables(NetRig& rig, const IfnetTextures& textures, int block) {
  const auto height = static_cast<std::uint32_t>(textures.height() / gmfss_ifnet_reduce(block));
  const auto width = static_cast<std::uint32_t>(textures.width() / gmfss_ifnet_reduce(block));
  const std::size_t flows = IfnetTextures::kImages + static_cast<std::size_t>(block);
  const auto texels = [&](std::size_t image, std::size_t bytes) {
    return require_value(
        read_image(*rig.context, *rig.memory, textures.set().image(image), width, height, bytes));
  };
  const std::vector<std::byte> flow = texels(flows, 8), mask = texels(flows + IfnetTextures::kBlocks, 4);
  std::vector<double> out;
  for (std::size_t i = 0; i < std::size_t{height} * width; ++i) {
    std::array<std::uint16_t, 5> halves{};
    std::memcpy(halves.data(), flow.data() + (8 * i), 8);
    std::memcpy(halves.data() + 4, mask.data() + (4 * i), 2);
    for (const std::uint16_t half : halves) out.push_back(kernels::ref::half_to_float(half));
  }
  return out;
}

// The kernels on half images of height × width, the blocks one after the other: each reads what the last
// kernel tried left of the one before it.
class Chain {
 public:
  Chain(NetRig& rig, int height, int width, std::uint32_t seed)
      : rig_(rig),
        draw_(seed),
        state_(kernels::ref::gmfss_ifnet_start(height, width, {image(height, width), image(height, width)},
                                               half_of(0.3))),
        textures_(require_value(IfnetTextures::create(*rig.context, *rig.memory, height, width))),
        time_(upload_half(rig, {state_.time})) {
    const Buffer a = upload_half(rig, state_.images[0]), b = upload_half(rig, state_.images[1]);
    run_recorded(rig, [&](Recorder& r) {
      return record_ifnet_texels(*rig.pipelines, r, textures_, a.view(), b.view());
    });
  }

  void check_entry(int block) {
    const auto [height, width] = size_of(block);
    const auto area = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const std::vector<double> want = kernels::ref::gmfss_ifnet_input(state_, block);
    REQUIRE(want.size() == area * static_cast<std::size_t>(gmfss_ifnet_inputs(block)));
    for (const bool pixels : {false, true}) {
      const std::vector<double> stored = pixels ? by_pixel(want, area, 16) : want;
      const Buffer x = half_buffer(rig_, stored.size());
      run_recorded(rig_, [&](Recorder& r) {
        return record_ifnet_entry(*rig_.pipelines, r, textures_, block, time_.view(), x.view(), pixels);
      });
      judge(x, stored, std::format("input of block {}{}", block, pixels ? " by pixel" : ""));
    }
    const int channels = kFirst[static_cast<std::size_t>(block)];
    const int inputs = gmfss_ifnet_inputs(block);
    const net::ConvHead head{.out_channels = channels,
                             .in_channels = inputs,
                             .weights = draw_.weights(channels * inputs * 9, 0.2),
                             .bias = draw_.weights(channels, 0.2),
                             .alpha = 0.2F};
    const std::vector<double> made = head_conv_of(head, want, height, width);
    const Buffer out = half_buffer(rig_, made.size());
    for (const net::MatrixForm form : matrix_forms(rig_)) {
      EntryCut cut = ifnet_entry_cut(rig_.target, block, channels);
      cut.form = form;
      for (const std::uint32_t groups : {1U, 7U, cut.groups}) {
        cut.groups = groups;
        cut.weights_columns = groups == 7;
        const TakenWeights weights = uploaded(rig_, ifnet_entry_weights(head, cut.weights_columns), channels);
        run_recorded(rig_, [&](Recorder& r) {
          return record_ifnet_entry_matrix(*rig_.pipelines, r, textures_, block, time_.view(), weights,
                                           out.view(), cut);
        });
        judge(out, made,
              std::format("first Conv of block {}, {}, {} groups", block, form_name(form), groups));
      }
    }
  }

  void check_found(int block) {
    const auto [height, width] = size_of(block);
    const int h = height / 4, w = width / 4;  // of the features
    const int channels = kFeatures[static_cast<std::size_t>(block)];
    const net::ConvTail tail{.in_channels = channels,
                             .out_channels = kGmfssIfnetRead,
                             .weights = draw_.weights(channels * kGmfssIfnetRead * 16, 0.05),
                             .bias = draw_.weights(kGmfssIfnetRead, 0.1)};
    const std::vector<double> features = draw_.halves(static_cast<std::size_t>(channels * h * w), -1.0, 1.0);
    const Buffer left = upload_half(rig_, features);
    const std::vector<double> y = conv_transpose_of(tail, features, h, w);
    const std::vector<double> want = tables_of(y, 2 * h, 2 * w);
    // Of each kernel in turn, the texels of the one before must go.
    const Buffer nothing = upload_half(rig_, std::vector<double>(static_cast<std::size_t>(128 * h * w), 9.0));
    const auto check = [&](std::string_view kernel, const std::function<Done(Recorder&)>& record) {
      run_recorded(rig_, [&](Recorder& r) {
        return record_ifnet_found(*rig_.pipelines, r, textures_, block, nothing.view());
      });
      run_recorded(rig_, record);
      double worst = 0.0;
      const double score = psnr_of(read_tables(rig_, textures_, block), want, worst);
      INFO("what block " << block << " found, " << kernel << ": PSNR " << score << " dB, maximal deviation "
                         << worst);
      CHECK(score >= kLeastDb);
    };
    for (const net::MatrixForm form : matrix_forms(rig_)) {
      for (RifeEndCut cut :
           {RifeEndCut{.outs = 3, .split = 1, .shares = 1, .groups = 7, .weights_columns = true},
            RifeEndCut{.outs = 1, .split = 2, .shares = 2, .groups = 500, .weights_columns = false},
            rife_end_cut(rig_.target, channels, true)}) {
        cut.form = form;
        const TakenWeights weights =
            uploaded(rig_, rife_end_weights(tail, true, cut.weights_columns), channels);
        check(std::format("{}, {} tiles by subgroup, split {}", form_name(form), cut.outs, cut.split),
              [&](Recorder& r) {
                return record_ifnet_found_matrix(*rig_.pipelines, r, textures_, block, left.view(), weights,
                                                 cut);
              });
      }
    }
    if (rig_.target.matrix_lanes) {
      net::Target holding = rig_.target;
      holding.resident = holding.nvidia_tiles = true;
      const std::optional<RifeHeldEndCut> own = rife_held_end_cut(holding, channels);
      if (own && rig_.target.f16_math && rig_.context->caps().subgroup_shuffle) {
        const TakenWeights weights = uploaded(rig_, rife_held_end_weights(tail), channels);
        for (const std::uint32_t groups : {1U, 7U, 500U, own->fives})
          check(std::format("weights in registers, {} groups", groups), [&](Recorder& r) {
            return record_ifnet_found_held(*rig_.pipelines, r, textures_, block, left.view(), weights,
                                           {.fours = 0, .fives = groups});
          });
      }
    }
    // The one of the other devices last, whose texels are exact.
    const std::vector<double> exact = halves_of(y);
    const Buffer stored = upload_half(rig_, by_phase_of(exact, 2 * h, 2 * w));
    run_recorded(rig_, [&](Recorder& r) {
      return record_ifnet_found(*rig_.pipelines, r, textures_, block, stored.view());
    });
    CHECK(read_tables(rig_, textures_, block) == tables_of(exact, 2 * h, 2 * w));
    kernels::ref::gmfss_ifnet_find(state_, block, exact);
  }

  void check_image() {
    const std::vector<double> want = kernels::ref::gmfss_ifnet_image(state_);
    const Buffer made = half_buffer(rig_, want.size());
    run_recorded(rig_,
                 [&](Recorder& r) { return record_ifnet_image(*rig_.pipelines, r, textures_, made.view()); });
    judge(made, want, "image");
  }

 private:
  std::vector<double> image(int height, int width) {
    return draw_.halves(3 * static_cast<std::size_t>(height) * static_cast<std::size_t>(width), 0.0, 1.0);
  }
  std::pair<int, int> size_of(int block) const {
    return {state_.height / gmfss_ifnet_reduce(block), state_.width / gmfss_ifnet_reduce(block)};
  }
  void judge(const Buffer& got, const std::vector<double>& want, const std::string& what) {
    double worst = 0.0;
    const double score = psnr_of(download_half(rig_, got, want.size()), want, worst);
    INFO(what << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= kLeastDb);
  }

  NetRig& rig_;
  Draw draw_;
  GmfssIfnetState state_;
  IfnetTextures textures_;
  Buffer time_;
};

}  // namespace

TEST_CASE("GMFSS's IFNet: the Vulkan kernels between its blocks follow the reference in double",
          "[vk_backend][gmfss][gmfss_ifnet][parity]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  // The features of the first block: 2 × 3, 3 × 5, then 4 × 7.
  const auto [height, width] = GENERATE(std::pair{64, 96}, std::pair{96, 160}, std::pair{128, 224});
  INFO(width << "x" << height);
  Chain chain(rig, height, width, static_cast<std::uint32_t>(height));
  for (int block = 0; block < kGmfssIfnetBlocks; ++block) {
    dirty_shared_memory(rig);
    chain.check_entry(block);
    chain.check_found(block);
  }
  chain.check_image();
}

TEST_CASE("GMFSS's IFNet: half images that its blocks do not divide are refused",
          "[vk_backend][gmfss][gmfss_ifnet]") {
  NetRig rig = make_net_rig();
  const auto textures = IfnetTextures::create(*rig.context, *rig.memory, 64, 112);
  REQUIRE_FALSE(textures);
  CHECK(textures.error().code == RefusalCode::ShapeInvalid);
}

}  // namespace kirari::gpu::vk::test
