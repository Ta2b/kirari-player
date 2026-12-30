#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <tuple>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/backend/nets/tfix/encoder.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kTfixFrames;
using kernels::kTfixLevels;
using kernels::kTfixSupports;

constexpr VkDeviceSize kHalf = 2;
constexpr std::string_view kKeyPrefix = "tfix-fused-vk:";

std::array<std::int64_t, 4> dims_of(const kernels::TfixDims& d, int batch) {
  return {batch, d.channels, d.height, d.width};
}

// How many pieces an engine joins: the encoder's, or the blocks and the head; without those that are its own.
std::size_t pieces_of(const TfixFusedKey& key) {
  if (!key.window) return key.own_encoder() ? 0 : 1;
  return static_cast<std::size_t>(kTfixLevels) + (key.own_head() ? 0U : 1U);
}

}  // namespace

// --- Key and contract of the pieces ---

std::string tfix_fused_artifact_key(const TfixFusedKey& key) {
  const std::string_view role = !key.window ? "encoder" : key.own_entries ? "window-entries" : "window";
  std::string text =
      std::format("{}{}:{}x{}:{}:", kKeyPrefix, role, key.width, key.height, key.half ? "half" : "full");
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) {
    if (i > 0) text += '|';
    text += key.artifacts[i];
  }
  return text;
}

std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text) {
  if (!text.starts_with(kKeyPrefix)) return std::nullopt;
  text.remove_prefix(kKeyPrefix.size());
  TfixFusedKey key;
  const auto field = [&text]() -> std::optional<std::string_view> {
    const std::size_t colon = text.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    const std::string_view f = text.substr(0, colon);
    text.remove_prefix(colon + 1);
    return f;
  };
  const auto role = field();
  const auto size = field();
  const auto half = field();
  if (!role || !size || !half || (*role != "window" && *role != "window-entries" && *role != "encoder") ||
      (*half != "half" && *half != "full"))
    return std::nullopt;
  key.window = *role != "encoder";
  key.own_entries = *role == "window-entries";
  key.half = *half == "half";
  const std::size_t x = size->find('x');
  if (x == std::string_view::npos) return std::nullopt;
  const std::string_view ws = size->substr(0, x);
  const std::string_view hs = size->substr(x + 1);
  if (std::from_chars(ws.data(), ws.data() + ws.size(), key.width).ec != std::errc{} ||
      std::from_chars(hs.data(), hs.data() + hs.size(), key.height).ec != std::errc{} ||
      !kernels::tfix_size_valid(key.height, key.width))
    return std::nullopt;
  while (!text.empty()) {
    const std::size_t bar = text.find('|');
    key.artifacts.emplace_back(text.substr(0, bar));
    if (bar == std::string_view::npos) break;
    text.remove_prefix(bar + 1);
  }
  if (key.artifacts.size() != pieces_of(key)) return std::nullopt;
  return key;
}

TfixPieceDims tfix_piece_dims(bool window, int piece, int height, int width, bool own_entries) {
  if (!window)
    return {.input = {1, kernels::kTfixImage, height, width},
            .output = {1, kernels::kTfixTraits, height / 2, width / 2}};
  if (piece < kTfixLevels) {
    const unsigned hwc = own_entries ? kernels::kTfixOwnEntries : 0;
    return {.input = dims_of(kernels::tfix_block_in(piece, height, width, hwc), kTfixSupports),
            .output = dims_of(kernels::tfix_block_y(piece, height, width), kTfixSupports)};
  }
  const kernels::TfixDims half_level = kernels::tfix_level(2, height, width, 1);
  return {.input = {1, kernels::kTfixConf, half_level.height, half_level.width},
          .output = {1, 1, half_level.height, half_level.width}};
}

// --- Creation ---

std::expected<std::unique_ptr<TfixFusedEngine>, Refusal> TfixFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, TfixFrames& frames,
    const TfixFusedKey& key, std::vector<std::unique_ptr<VulkanEngine>> pieces, const TfixFusedLayers& layers,
    const net::Target& target) {
  if (!kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused TemporalFix: network {}×{} outside the kernels", key.width, key.height));
  if (pieces.size() != pieces_of(key))
    return refuse(RefusalCode::InputMismatch, "fused TemporalFix: wrong number of pieces");
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const lower::Graph& g = pieces[i]->net().graph();
    const TfixPieceDims want =
        tfix_piece_dims(key.window, static_cast<int>(i), key.height, key.width, key.own_entries);
    if (g.inputs.size() != 1 || g.outputs.size() != 1)
      return refuse(RefusalCode::InputMismatch, "fused TemporalFix: piece without one input and one output");
    const lower::Tensor& x = g.tensors[g.inputs[0]];
    const lower::Tensor& y = g.tensors[g.outputs[0]];
    const lower::Dims in(want.input.begin(), want.input.end());
    const lower::Dims out(want.output.begin(), want.output.end());
    if (x.type != lower::DataType::F16 || y.type != lower::DataType::F16 || x.dims != in || y.dims != out)
      return refuse(
          RefusalCode::InputMismatch,
          std::format("fused TemporalFix: piece {} {} → {}, {} → {} expected", i, lower::format_dims(x.dims),
                      lower::format_dims(y.dims), lower::format_dims(in), lower::format_dims(out)));
  }
  std::unique_ptr<TfixFusedEngine> engine(new TfixFusedEngine(context, memory, pipelines, frames));
  engine->pieces_ = std::move(pieces);
  engine->window_ = key.window;
  engine->size_ = {.height = key.height, .width = key.width, .half = key.half};
  if (key.window) {
    for (int r = 0; r < kTfixFrames; ++r) engine->inputs_.push_back(std::format("input_{}", r));
    for (int r = 0; r < kTfixFrames; ++r) engine->inputs_.push_back(std::format("features_{}", r));
    engine->outputs_ = {"output"};
    // The inputs that the build took in Nhwc16 (net/build.h, nhwc_input), written that way by the steps.
    for (std::size_t i = 0; i < engine->pieces_.size(); ++i) {
      const lower::Graph& g = engine->pieces_[i]->net().graph();
      if (g.tensors[g.inputs[0]].layout == lower::Layout::Nhwc16) engine->hwc_ |= 1U << i;
    }
  } else {
    engine->inputs_ = {"input"};
    engine->outputs_ = {"features"};
  }
  if (auto ok = engine->take_layers(key, layers, target); !ok) return std::unexpected(std::move(ok.error()));
  if (auto ok = engine->allocate(); !ok) return std::unexpected(std::move(ok.error()));
  // The first frame would ask the driver for the pipelines of its steps one after the other.
  pipelines.rehearse([&] {
    const std::array<BufferView, 15> none{};
    std::ignore = engine->make_steps(none);
  });
  return engine;
}

TfixFusedEngine::~TfixFusedEngine() = default;

Done TfixFusedEngine::take_layers(const TfixFusedKey& key, const TfixFusedLayers& layers,
                                  const net::Target& target) {
  if (key.own_encoder()) {
    const auto cut = tfix_encoder_cut(target, layers.encoder);
    if (!cut) return refuse(RefusalCode::InputMismatch, "fused TemporalFix: no kernel for the encoder");
    auto weights = take_weights(context_, memory_, tfix_encoder_weights(layers.encoder, cut->weights_columns),
                                kernels::kTfixTraits);
    if (!weights) return std::unexpected(std::move(weights.error()));
    encoder_ = std::move(*weights);
    encoder_cut_ = *cut;
  }
  if (key.own_head()) {
    const auto cut = tfix_head_cut(target, layers.head);
    if (!cut) return refuse(RefusalCode::InputMismatch, "fused TemporalFix: no kernel for the head");
    auto weights = take_weights(context_, memory_, tfix_head_weights(layers.head, *cut), 1);
    if (!weights) return std::unexpected(std::move(weights.error()));
    head_ = std::move(*weights);
    head_cut_ = *cut;
    hwc_ |= kernels::kTfixOwnHead;
  }
  if (!key.own_entries) return {};
  for (std::size_t i = 0; i < kTfixEntries; ++i) {
    const net::ConvHead& conv = layers.entries[i];
    const auto cut = tfix_entry_cut(target, static_cast<int>(i) + 1, conv);
    if (!cut || !kernels::tfix_hwc(hwc_, 2U << i))
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused TemporalFix: no kernel for the entry of block {}", i + 1));
    auto weights = take_weights(context_, memory_, tfix_entry_weights(conv, *cut), conv.out_channels);
    if (!weights) return std::unexpected(std::move(weights.error()));
    entries_[i] = std::move(*weights);
    entry_cuts_[i] = *cut;
  }
  hwc_ |= kernels::kTfixOwnEntries;
  auto found = TfixFound::create(context_, memory_, size_.height, size_.width);
  if (!found) return std::unexpected(std::move(found.error()));
  found_.emplace(std::move(*found));
  return {};
}

Done TfixFusedEngine::allocate() {
  const std::int64_t network = std::int64_t{size_.height} * size_.width;
  std::size_t bytes = 0;
  if (window_) {
    layout_ = kernels::tfix_layout(size_.height, size_.width, hwc_);
    bytes = layout_.bytes();
  } else if (!encoder_.buffer) {
    layout_.elements = kernels::tfix_align(static_cast<std::size_t>(kernels::kTfixTraits * network / 4));
    bytes =
        kHalf * (layout_.elements + static_cast<std::size_t>(size_.half ? kernels::kTfixImage * network : 0));
  }
  if (bytes != 0) {
    auto zone = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!zone) return std::unexpected(std::move(zone.error()));
    zone_.emplace(std::move(*zone));
  }
  if (window_ && !size_.half) return {};
  const auto side = [&](int of) { return static_cast<std::uint32_t>(window_ ? of : of / 2); };
  const std::array texels{ImageSpec{.width = side(size_.width),
                                    .height = side(size_.height),
                                    .sampled = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .stored = VK_FORMAT_R16G16B16A16_SFLOAT}};
  auto images = ImageSet::create(context_, memory_, texels);
  if (!images) return std::unexpected(std::move(images.error()));
  texels_.emplace(std::move(*images));
  return {};
}

BufferView TfixFusedEngine::zone(std::size_t offset, std::int64_t elements) const {
  if (!zone_) return {};  // an encoder without a piece
  return {.buffer = zone_->handle(),
          .offset = static_cast<VkDeviceSize>(offset) * kHalf,
          .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

// --- Steps ---

std::expected<TfixFusedEngine::Steps*, Refusal> TfixFusedEngine::steps_for(std::span<const BufferView> io) {
  if (Steps* found = steps_.find(io)) return found;
  auto made = make_steps(io);
  if (!made) return std::unexpected(std::move(made.error()));
  return steps_.keep(std::move(*made), retired_);
}

std::expected<std::unique_ptr<TfixFusedEngine::Steps>, Refusal> TfixFusedEngine::make_steps(
    std::span<const BufferView> io) {
  auto made = std::make_unique<Steps>();
  std::ranges::copy(io, made->io.begin());
  if (auto ok = window_ ? add_window_steps(*made) : add_encoder_steps(*made); !ok)
    return std::unexpected(std::move(ok.error()));
  return made;
}

namespace {

// The steps that `record` puts in a recording, after those that are already there.
template <class Record>
Done add_step(VkContext& context, MemoryAllocator& memory, std::vector<std::unique_ptr<Recording>>& steps,
              const Record& record) {
  auto recorder = Recorder::begin(context, memory);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  if (auto ok = record(*recorder); !ok) return ok;
  auto step = recorder->finish();
  if (!step) return std::unexpected(std::move(step.error()));
  steps.push_back(std::move(*step));
  return {};
}

}  // namespace

Done TfixFusedEngine::add_encoder_steps(Steps& steps) {
  const auto& [rgb, kept] = std::tie(steps.io[0], steps.io[1]);
  auto frame = frames_.of(kept, size_.height, size_.width);
  if (!frame) return std::unexpected(std::move(frame.error()));
  const ImageViews features = texels_ ? texels_->views(0) : ImageViews{};
  if (encoder_.buffer)
    return add_step(context_, memory_, steps.steps, [&](Recorder& r) {
      if (auto ok =
              record_tfix_fused_encode(pipelines_, r, size_, rgb, features, *frame, encoder_, encoder_cut_);
          !ok)
        return ok;
      return record_tfix_fused_levels(pipelines_, r, size_, features, *frame);
    });
  const std::int64_t network = std::int64_t{size_.height} * size_.width;
  const BufferView planes =
      size_.half ? zone(layout_.elements, kernels::kTfixImage * network) : zone(0, network);
  if (auto ok = add_step(
          context_, memory_, steps.steps,
          [&](Recorder& r) { return record_tfix_fused_image(pipelines_, r, size_, rgb, planes, *frame); });
      !ok)
    return ok;
  return add_step(context_, memory_, steps.steps, [&](Recorder& r) {
    if (auto ok = record_tfix_fused_encoded(pipelines_, r, size_, zone(0, kernels::kTfixTraits * network / 4),
                                            features, *frame);
        !ok)
      return ok;
    return record_tfix_fused_levels(pipelines_, r, size_, features, *frame);
  });
}

Done TfixFusedEngine::add_window_steps(Steps& steps) {
  TfixWindow window{.size = size_,
                    .layout = layout_,
                    .hwc = hwc_,
                    .zone = zone(0, static_cast<std::int64_t>(layout_.elements)),
                    .frames = {},
                    .found = found_ ? &*found_ : nullptr};
  for (std::size_t r = 0; r < window.frames.size(); ++r) {
    auto frame = frames_.of(steps.io[window.frames.size() + r], size_.height, size_.width);
    if (!frame) return std::unexpected(std::move(frame.error()));
    window.frames[r] = std::move(*frame);
  }
  const auto add = [&](const auto& record) { return add_step(context_, memory_, steps.steps, record); };
  if (auto ok = add([&](Recorder& r) { return record_tfix_fused_first(pipelines_, r, window); }); !ok)
    return ok;
  for (int block = 1; block < kTfixLevels; ++block) {
    if (auto ok = add([&](Recorder& r) {
          if (!found_) return record_tfix_fused_glue(pipelines_, r, window, block);
          const auto i = static_cast<std::size_t>(block) - 1;
          if (auto done = record_tfix_fused_found(pipelines_, r, window, block); !done) return done;
          return record_tfix_fused_entry(pipelines_, r, window, block, entries_[i], entry_cuts_[i]);
        });
        !ok)
      return ok;
  }
  const int taken = kernels::tfix_head_supports(size_.height, size_.width, hwc_);
  for (int support = 0; support < kTfixSupports; support += taken) {
    if (auto ok = add([&](Recorder& r) {
          for (int k = support; k < support + taken; ++k)
            if (auto done = record_tfix_fused_conf(pipelines_, r, window, k); !done) return done;
          return Done{};
        });
        !ok)
      return ok;
    if (!kernels::tfix_hwc(hwc_, kernels::kTfixOwnHead)) continue;
    if (auto ok = add([&](Recorder& r) {
          return record_tfix_fused_head(pipelines_, r, window, support, head_, head_cut_);
        });
        !ok)
      return ok;
  }
  const BufferView& rgb = steps.io[static_cast<std::size_t>(kernels::kTfixCenter)];
  const ImageViews change = texels_ ? texels_->views(0) : ImageViews{};
  return add([&](Recorder& r) {
    return record_tfix_fused_blend(pipelines_, r, window, rgb, steps.io.back(), change);
  });
}

// --- Passes ---

Done TfixFusedEngine::submit_piece(BackendQueue& queue, std::size_t piece, const BufferView& in,
                                   const BufferView& out) {
  auto recording = pieces_[piece]->net().recording(std::array{in}, std::array{out});
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

Done TfixFusedEngine::submit_encoder(BackendQueue& queue, StageClock* clock, std::span<const BufferView> io) {
  auto steps = steps_for(io);
  if (!steps) return std::unexpected(std::move(steps.error()));
  const StageClock::Scope timed(clock, "TemporalFix, image");
  const auto& recorded = (*steps)->steps;
  if (encoder_.buffer) return queue.submit(*recorded[0]);
  if (auto ok = queue.submit(*recorded[0]); !ok) return ok;
  const std::int64_t network = std::int64_t{size_.height} * size_.width;
  const BufferView image = size_.half ? zone(layout_.elements, kernels::kTfixImage * network) : io[0];
  if (auto ok = submit_piece(queue, 0, image, zone(0, kernels::kTfixTraits * network / 4)); !ok) return ok;
  return queue.submit(*recorded[1]);
}

Done TfixFusedEngine::submit_head(BackendQueue& queue, StageClock* clock,
                                  std::span<const std::unique_ptr<Recording>> steps) {
  const std::int64_t points = kernels::tfix_level(2, size_.height, size_.width).plane();
  if (kernels::tfix_hwc(hwc_, kernels::kTfixOwnHead)) {
    // By turns: the input of the head, then the head.
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const StageClock::Scope timed(clock, i % 2 == 0 ? "TemporalFix, head, input" : "TemporalFix, head");
      if (auto ok = queue.submit(*steps[i]); !ok) return ok;
    }
    return {};
  }
  const StageClock::Scope timed(clock, "TemporalFix, head");
  for (std::size_t k = 0; k < steps.size(); ++k) {
    if (auto ok = queue.submit(*steps[k]); !ok) return ok;
    const BufferView in = zone(layout_.conf_in, kernels::tfix_conf_in(size_.height, size_.width, hwc_));
    const std::size_t out = layout_.conf_out + (k * kernels::tfix_conf_out(size_.height, size_.width));
    if (auto ok = submit_piece(queue, kTfixLevels, in, zone(out, points)); !ok) return ok;
  }
  return {};
}

Done TfixFusedEngine::submit_window(BackendQueue& queue, StageClock* clock, std::span<const BufferView> io) {
  auto steps = steps_for(io);
  if (!steps) return std::unexpected(std::move(steps.error()));
  const auto& recorded = (*steps)->steps;
  for (int b = 0; b < kTfixLevels; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const kernels::TfixDims x = kernels::tfix_block_in(b, size_.height, size_.width, hwc_);
    const kernels::TfixDims y = kernels::tfix_block_y(b, size_.height, size_.width);
    const int channels = kernels::tfix_in_ld(x.channels, kernels::tfix_hwc(hwc_, 1U << i));
    {
      const StageClock::Scope timed(clock, std::format("TemporalFix, block {}, input", b + 1));
      if (auto ok = queue.submit(*recorded[i]); !ok) return ok;
    }
    const StageClock::Scope timed(clock, std::format("TemporalFix, block {}, layers", b + 1));
    if (auto ok =
            submit_piece(queue, i, zone(layout_.x[i], std::int64_t{kTfixSupports} * channels * x.plane()),
                         zone(layout_.y[i], kTfixSupports * y.elements()));
        !ok)
      return ok;
  }
  const auto head = std::span(recorded).subspan(kTfixLevels);
  if (auto ok = submit_head(queue, clock, head.first(head.size() - 1)); !ok) return ok;
  const StageClock::Scope timed(clock, "TemporalFix, end");
  return queue.submit(*recorded.back());
}

std::expected<void, Refusal> TfixFusedEngine::enqueue(BackendQueue& queue, StageClock* clock,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  steps_.forget_destroyed(retired_);
  const int scale = size_.half ? 2 : 1;
  const int wh = scale * size_.height;
  const int ww = scale * size_.width;
  const auto view_of = [](const Tensor& t, const Shape& want,
                          std::string_view what) -> std::expected<BufferView, Refusal> {
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused TemporalFix: {} of an unexpected shape", what));
    std::int64_t elements = 1;
    for (const std::int64_t d : want.dims) elements *= d;
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(elements) * kHalf};
  };
  const Shape image{.dims = {1, kernels::kTfixImage, wh, ww}};
  const Shape packed{
      .dims = {1, kernels::tfix_packed_planes(size_.height, size_.width, size_.half, false), wh, ww}};
  if (!window_) {
    if (inputs.size() != 1 || outputs.size() != 1)
      return refuse(RefusalCode::InputMismatch, "fused TemporalFix: encoder, 1 input and 1 output");
    auto rgb = view_of(inputs[0], image, "frame");
    if (!rgb) return std::unexpected(rgb.error());
    auto out = view_of(outputs[0], packed, "kept buffer");
    if (!out) return std::unexpected(out.error());
    return submit_encoder(queue, clock, std::array<BufferView, 15>{*rgb, *out});
  }
  if (inputs.size() != 2 * static_cast<std::size_t>(kTfixFrames) || outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "fused TemporalFix: window, 14 inputs and 1 output");
  std::array<BufferView, 15> io{};
  for (std::size_t r = 0; r < static_cast<std::size_t>(kTfixFrames); ++r) {
    auto img = view_of(inputs[r], image, "image");
    if (!img) return std::unexpected(img.error());
    io[r] = *img;
    auto feat = view_of(inputs[kTfixFrames + r], packed, "kept buffer");
    if (!feat) return std::unexpected(feat.error());
    io[kTfixFrames + r] = *feat;
  }
  auto out = view_of(outputs[0], image, "output");
  if (!out) return std::unexpected(out.error());
  io[14] = *out;
  return submit_window(queue, clock, io);
}

}  // namespace kirari::gpu::vk
