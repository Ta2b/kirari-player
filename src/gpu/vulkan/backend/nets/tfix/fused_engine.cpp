#include "gpu/vulkan/backend/nets/tfix/fused_engine.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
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

std::uint32_t u32(std::int64_t v) {
  return static_cast<std::uint32_t>(v);
}

// Le bloc push des noyaux de la fenêtre (tfix_fused.glsl, Shape) : 31 mots, éléments float16.
struct ShapePush {
  std::int32_t height = 0;
  std::int32_t width = 0;
  std::int32_t half = 0;
  std::int32_t level = 0;
  std::uint32_t image = 0;
  std::uint32_t traits = 0;
  std::array<std::uint32_t, 3> pyramid{};
  std::array<std::uint32_t, 3> x{};
  std::array<std::uint32_t, 3> y{};
  std::uint32_t conf_in = 0;
  std::uint32_t mask_half = 0;
  std::uint32_t conf_out = 0;
  std::uint32_t net_out = 0;
  std::array<std::int32_t, 3> lh{};
  std::array<std::int32_t, 3> lw{};
  std::array<std::int32_t, 3> yh{};
  std::array<std::int32_t, 3> yw{};
};
static_assert(sizeof(ShapePush) == std::size_t{31} * 4);

struct PoolPush {
  std::int32_t height = 0;
  std::int32_t width = 0;
  std::uint32_t image = 0;
};

struct PyramidPush {
  std::int32_t height = 0;
  std::int32_t width = 0;
  std::uint32_t source = 0;
  std::uint32_t traits = 0;
  std::array<std::uint32_t, 3> pyramid{};
};

ShapePush shape_push(int height, int width, bool half, const kernels::TfixLayout& layout) {
  const kernels::TfixPacked packed = kernels::tfix_packed(height, width, half);
  ShapePush s;
  s.height = height;
  s.width = width;
  s.half = half ? 1 : 0;
  s.image = u32(static_cast<std::int64_t>(packed.image));
  s.traits = u32(static_cast<std::int64_t>(packed.traits));
  for (int l = 0; l < kTfixLevels; ++l) {
    const auto i = static_cast<std::size_t>(l);
    s.pyramid[i] = u32(static_cast<std::int64_t>(packed.pyramid[i]));
    s.x[i] = u32(static_cast<std::int64_t>(layout.x[i]));
    s.y[i] = u32(static_cast<std::int64_t>(layout.y[i]));
    const kernels::TfixDims level = kernels::tfix_level(l, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(l, height, width);
    s.lh[i] = level.height;
    s.lw[i] = level.width;
    s.yh[i] = y.height;
    s.yw[i] = y.width;
  }
  s.conf_in = u32(static_cast<std::int64_t>(layout.conf_in));
  s.mask_half = u32(static_cast<std::int64_t>(layout.mask_half));
  s.conf_out = u32(static_cast<std::int64_t>(layout.conf_out));
  s.net_out = u32(static_cast<std::int64_t>(layout.net_out));
  return s;
}

std::array<std::int64_t, 4> dims_of(const kernels::TfixDims& d, int batch) {
  return {batch, d.channels, d.height, d.width};
}

bool same(const BufferView& a, const BufferView& b) {
  return a.buffer == b.buffer && a.offset == b.offset && a.size == b.size;
}

}  // namespace

// --- Clé et contrat des morceaux ---

std::string tfix_fused_artifact_key(const TfixFusedKey& key) {
  std::string text = std::format("{}{}:{}x{}:{}:", kKeyPrefix, key.window ? "window" : "encoder", key.width,
                                 key.height, key.half ? "half" : "full");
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
  if (!role || !size || !half || (*role != "window" && *role != "encoder") ||
      (*half != "half" && *half != "full"))
    return std::nullopt;
  key.window = *role == "window";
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
  if (key.artifacts.size() != (key.window ? 4U : 1U)) return std::nullopt;
  return key;
}

TfixPieceDims tfix_piece_dims(bool window, int piece, int height, int width) {
  if (!window)
    return {.input = {1, kernels::kTfixImage, height, width},
            .output = {1, kernels::kTfixTraits, height, width}};
  if (piece < kTfixLevels) {
    return {.input = dims_of(kernels::tfix_block_x(piece, height, width), kTfixSupports),
            .output = dims_of(kernels::tfix_block_y(piece, height, width), kTfixSupports)};
  }
  const kernels::TfixDims half_level = kernels::tfix_level(2, height, width, 1);
  return {.input = {kTfixSupports, kernels::kTfixConf, half_level.height, half_level.width},
          .output = {kTfixSupports, 1, half_level.height, half_level.width}};
}

// --- Création ---

std::expected<std::unique_ptr<TfixFusedEngine>, Refusal> TfixFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const TfixFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces) {
  if (!kernels::tfix_size_valid(key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("TemporalFix fusionné : réseau {}×{} hors des noyaux", key.width, key.height));
  if (pieces.size() != (key.window ? 4U : 1U))
    return refuse(RefusalCode::InputMismatch, "TemporalFix fusionné : nombre de morceaux faux");
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const lower::Graph& g = pieces[i]->net().graph();
    const TfixPieceDims want = tfix_piece_dims(key.window, static_cast<int>(i), key.height, key.width);
    if (g.inputs.size() != 1 || g.outputs.size() != 1)
      return refuse(RefusalCode::InputMismatch,
                    "TemporalFix fusionné : morceau sans une entrée et une sortie");
    const lower::Tensor& x = g.tensors[g.inputs[0]];
    const lower::Tensor& y = g.tensors[g.outputs[0]];
    const lower::Dims in(want.input.begin(), want.input.end());
    const lower::Dims out(want.output.begin(), want.output.end());
    if (x.type != lower::DataType::F16 || y.type != lower::DataType::F16 || x.dims != in || y.dims != out)
      return refuse(RefusalCode::InputMismatch,
                    std::format("TemporalFix fusionné : morceau {} {} → {}, {} → {} attendu", i,
                                lower::format_dims(x.dims), lower::format_dims(y.dims),
                                lower::format_dims(in), lower::format_dims(out)));
  }
  std::unique_ptr<TfixFusedEngine> engine(new TfixFusedEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->window_ = key.window;
  engine->height_ = key.height;
  engine->width_ = key.width;
  engine->half_ = key.half;
  if (key.window) {
    for (int r = 0; r < kTfixFrames; ++r) engine->inputs_.push_back(std::format("input_{}", r));
    for (int r = 0; r < kTfixFrames; ++r) engine->inputs_.push_back(std::format("features_{}", r));
    engine->outputs_ = {"output"};
    // Les entrées que la construction a prises en Nhwc16 (net/build.h, nhwc_input), écrites ainsi par les
    // colles.
    for (std::size_t i = 0; i < engine->pieces_.size(); ++i) {
      const lower::Graph& g = engine->pieces_[i]->net().graph();
      if (g.tensors[g.inputs[0]].layout == lower::Layout::Nhwc16) engine->hwc_ |= 1U << i;
    }
    engine->layout_ = kernels::tfix_layout(key.height, key.width, key.half, false, engine->hwc_);
    auto zone = Buffer::create(context, memory, engine->layout_.bytes(), MemoryUse::Device);
    if (!zone) return std::unexpected(std::move(zone.error()));
    engine->zone_.emplace(std::move(*zone));
  } else {
    engine->inputs_ = {"input"};
    engine->outputs_ = {"features"};
  }
  return engine;
}

TfixFusedEngine::~TfixFusedEngine() = default;

BufferView TfixFusedEngine::zone(std::size_t offset, std::int64_t elements) const {
  if (!zone_) return {};
  return {.buffer = zone_->handle(),
          .offset = static_cast<VkDeviceSize>(offset) * kHalf,
          .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

// --- Encodeur ---

std::expected<void, Refusal> TfixFusedEngine::enqueue_encoder(BackendQueue& queue, const BufferView& rgb,
                                                              const BufferView& packed) {
  const kernels::TfixPacked p = kernels::tfix_packed(height_, width_, half_);
  const std::int64_t plane = std::int64_t{height_} * width_;
  const auto in_packed = [&](std::size_t offset, std::int64_t elements) {
    return BufferView{.buffer = packed.buffer,
                      .offset = packed.offset + static_cast<VkDeviceSize>(offset) * kHalf,
                      .size = static_cast<VkDeviceSize>(elements) * kHalf};
  };
  Steps* steps = nullptr;
  const std::array<BufferView, 2> io{rgb, packed};
  // Le plus récent à la fin, comme pour la fenêtre (steps_for) : l'éviction retire le moins servi.
  for (auto found = steps_.begin(); found != steps_.end(); ++found) {
    if (same((*found)->io[0], io[0]) && same((*found)->io[1], io[1])) {
      std::rotate(found, found + 1, steps_.end());
      steps = steps_.back().get();
      break;
    }
  }
  if (steps == nullptr) {
    auto made = std::make_unique<Steps>();
    made->io[0] = rgb;
    made->io[1] = packed;
    if (half_) {
      auto recorder = Recorder::begin(context_, memory_);
      if (!recorder) return std::unexpected(std::move(recorder.error()));
      const PoolPush push{height_, width_, u32(static_cast<std::int64_t>(p.image))};
      const std::array buffers{rgb, packed};
      if (auto ok = detail::run(pipelines_, *recorder, "tfix_fused_pool", Precision::F32, {}, buffers, {},
                                detail::bytes_of(push),
                                {detail::groups_for(u32(width_)), detail::groups_for(u32(height_)), 1});
          !ok)
        return ok;
      auto pool = recorder->finish();
      if (!pool) return std::unexpected(std::move(pool.error()));
      made->steps.push_back(std::move(*pool));
    }
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    PyramidPush push{height_,
                     width_,
                     half_ ? u32(static_cast<std::int64_t>(p.image)) : 0U,
                     u32(static_cast<std::int64_t>(p.traits)),
                     {}};
    for (std::size_t l = 0; l < 3; ++l) push.pyramid[l] = u32(static_cast<std::int64_t>(p.pyramid[l]));
    const kernels::TfixDims l2 = kernels::tfix_level(2, height_, width_);
    const std::array buffers{half_ ? packed : rgb, packed};
    if (auto ok = detail::run(
            pipelines_, *recorder, "tfix_fused_pyramid", Precision::F32, {}, buffers, {},
            detail::bytes_of(push),
            {detail::groups_for(u32(l2.width)), detail::groups_for(u32(l2.height)), u32(kTfixLevels)});
        !ok)
      return ok;
    auto pyramid = recorder->finish();
    if (!pyramid) return std::unexpected(std::move(pyramid.error()));
    made->steps.push_back(std::move(*pyramid));
    if (steps_.size() >= kMaxSteps) {
      for (auto& step : steps_.front()->steps) retired_.retire(std::move(step));
      steps_.erase(steps_.begin());
    }
    steps_.push_back(std::move(made));
    steps = steps_.back().get();
  }
  std::size_t next = 0;
  if (half_) {
    if (auto ok = queue.submit(*steps->steps[next++]); !ok) return ok;
  }
  // Les traits : le morceau de l'encodeur, de l'image du réseau vers le tampon gardé.
  const BufferView image = half_ ? in_packed(p.image, kernels::kTfixImage * plane) : rgb;
  const std::array ins{image};
  const std::array outs{in_packed(p.traits, kernels::kTfixTraits * plane)};
  auto net = pieces_[0]->net().recording(ins, outs);
  if (!net) return std::unexpected(net.error());
  if (auto ok = queue.submit(**net); !ok) return ok;
  return queue.submit(*steps->steps[next]);
}

// --- Fenêtre ---

std::expected<TfixFusedEngine::Steps*, Refusal> TfixFusedEngine::steps_for(std::span<const BufferView> io) {
  for (auto found = steps_.begin(); found != steps_.end(); ++found) {
    if (std::ranges::equal(io, (*found)->io, same)) {
      std::rotate(found, found + 1, steps_.end());
      return steps_.back().get();
    }
  }
  auto made = std::make_unique<Steps>();
  std::ranges::copy(io, made->io.begin());
  // Bindings des noyaux (tfix_fused.glsl) : 0-6 tampons gardés, 7-13 images, 14 zone, 15 sortie.
  std::array<BufferView, 16> buffers{};
  for (int r = 0; r < kTfixFrames; ++r) {
    buffers[static_cast<std::size_t>(r)] =
        io[static_cast<std::size_t>(kTfixFrames) + static_cast<std::size_t>(r)];
    buffers[7 + static_cast<std::size_t>(r)] = io[static_cast<std::size_t>(r)];
  }
  buffers[14] = zone(0, static_cast<std::int64_t>(layout_.elements));
  buffers[15] = io[14];
  ShapePush push = shape_push(height_, width_, half_, layout_);
  const auto record = [&](std::string_view shader, std::array<std::uint32_t, 3> groups) -> Done {
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    // Les entrées des morceaux rangées par pixel (tfix_fused.glsl, kHwc), que leurs Conv lisent sans copie.
    const std::array<std::uint32_t, 1> hwc{hwc_};
    if (auto ok = detail::run(pipelines_, *recorder, shader, Precision::F32, hwc, buffers, {},
                              detail::bytes_of(push), groups);
        !ok)
      return ok;
    auto done = recorder->finish();
    if (!done) return std::unexpected(std::move(done.error()));
    made->steps.push_back(std::move(*done));
    return {};
  };
  const auto level_groups = [&](int l) {
    const kernels::TfixDims d = kernels::tfix_level(l, height_, width_);
    return std::array<std::uint32_t, 3>{detail::groups_for(u32(d.width)), detail::groups_for(u32(d.height)),
                                        u32(kTfixSupports)};
  };
  if (auto ok = record("tfix_fused_first", level_groups(0)); !ok) return std::unexpected(ok.error());
  for (int level = 1; level < kTfixLevels; ++level) {
    push.level = level;
    if (auto ok = record("tfix_fused_glue", level_groups(level)); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = record("tfix_fused_conf", level_groups(2)); !ok) return std::unexpected(ok.error());
  // Le mélange par tuiles de 32 × 8 pixels du réseau, puis en demi-taille le report sur l'image entière.
  if (auto ok = record("tfix_fused_blend",
                       {detail::groups_for(u32(width_), 32), detail::groups_for(u32(height_), 8), 1});
      !ok)
    return std::unexpected(ok.error());
  if (half_) {
    if (auto ok = record("tfix_fused_half_out", {detail::groups_for(u32(std::int64_t{2} * width_)),
                                                 detail::groups_for(u32(std::int64_t{2} * height_)), 1});
        !ok)
      return std::unexpected(ok.error());
  }
  if (steps_.size() >= kMaxSteps) {
    for (auto& step : steps_.front()->steps) retired_.retire(std::move(step));
    steps_.erase(steps_.begin());
  }
  steps_.push_back(std::move(made));
  return steps_.back().get();
}

std::expected<void, Refusal> TfixFusedEngine::enqueue_window(BackendQueue& queue,
                                                             std::span<const BufferView> io) {
  auto steps = steps_for(io);
  if (!steps) return std::unexpected(steps.error());
  const auto net = [&](std::size_t piece, std::size_t in, std::int64_t in_elements, std::size_t out,
                       std::int64_t out_elements) -> Done {
    const std::array ins{zone(in, in_elements)};
    const std::array outs{zone(out, out_elements)};
    auto recording = pieces_[piece]->net().recording(ins, outs);
    if (!recording) return std::unexpected(recording.error());
    return queue.submit(**recording);
  };
  const auto block = [&](int b) {
    const auto i = static_cast<std::size_t>(b);
    const kernels::TfixDims x = kernels::tfix_block_x(b, height_, width_);
    const kernels::TfixDims y = kernels::tfix_block_y(b, height_, width_);
    const int x_ld = kernels::tfix_in_ld(x.channels, kernels::tfix_hwc(hwc_, 1U << b));
    return net(i, layout_.x[i], std::int64_t{kTfixSupports} * x_ld * x.plane(), layout_.y[i],
               kTfixSupports * y.elements());
  };
  const auto& recorded = (*steps)->steps;
  if (auto ok = queue.submit(*recorded[0]); !ok) return ok;  // X0
  if (auto ok = block(0); !ok) return ok;
  for (int level = 1; level < kTfixLevels; ++level) {
    if (auto ok = queue.submit(*recorded[static_cast<std::size_t>(level)]); !ok) return ok;  // colle
    if (auto ok = block(level); !ok) return ok;
  }
  if (auto ok = queue.submit(*recorded[3]); !ok) return ok;  // entrée de la tête
  const kernels::TfixDims half_level = kernels::tfix_level(2, height_, width_, 1);
  if (auto ok =
          net(3, layout_.conf_in,
              std::int64_t{kTfixSupports} *
                  kernels::tfix_in_ld(kernels::kTfixConf, kernels::tfix_hwc(hwc_, kernels::kTfixHwcConf)) *
                  half_level.plane(),
              layout_.conf_out, std::int64_t{kTfixSupports} * half_level.plane());
      !ok)
    return ok;
  for (std::size_t s = 4; s < recorded.size(); ++s) {
    if (auto ok = queue.submit(*recorded[s]); !ok) return ok;  // mélange, report
  }
  return {};
}

std::expected<void, Refusal> TfixFusedEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  retired_.collect();  // les enregistrements évincés dont la file a fini, comme RIFE et DRBA
  const int scale = half_ ? 2 : 1;
  const int wh = scale * height_;
  const int ww = scale * width_;
  const auto view_of = [](const Tensor& t, const Shape& want,
                          std::string_view what) -> std::expected<BufferView, Refusal> {
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch,
                    std::format("TemporalFix fusionné : {} de forme inattendue", what));
    std::int64_t elements = 1;
    for (const std::int64_t d : want.dims) elements *= d;
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(elements) * kHalf};
  };
  const Shape image{.dims = {1, kernels::kTfixImage, wh, ww}};
  const Shape packed{.dims = {1, kernels::tfix_packed_planes(height_, width_, half_), wh, ww}};
  if (!window_) {
    if (inputs.size() != 1 || outputs.size() != 1)
      return refuse(RefusalCode::InputMismatch, "TemporalFix fusionné : encodeur, 1 entrée et 1 sortie");
    auto rgb = view_of(inputs[0], image, "image");
    if (!rgb) return std::unexpected(rgb.error());
    auto out = view_of(outputs[0], packed, "tampon gardé");
    if (!out) return std::unexpected(out.error());
    return enqueue_encoder(queue, *rgb, *out);
  }
  if (inputs.size() != 2 * static_cast<std::size_t>(kTfixFrames) || outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "TemporalFix fusionné : fenêtre, 14 entrées et 1 sortie");
  std::array<BufferView, 15> io{};
  for (std::size_t r = 0; r < static_cast<std::size_t>(kTfixFrames); ++r) {
    auto img = view_of(inputs[r], image, "image");
    if (!img) return std::unexpected(img.error());
    io[r] = *img;
    auto feat = view_of(inputs[kTfixFrames + r], packed, "tampon gardé");
    if (!feat) return std::unexpected(feat.error());
    io[kTfixFrames + r] = *feat;
  }
  auto out = view_of(outputs[0], image, "sortie");
  if (!out) return std::unexpected(out.error());
  io[14] = *out;
  return enqueue_window(queue, io);
}

}  // namespace kirari::gpu::vk
