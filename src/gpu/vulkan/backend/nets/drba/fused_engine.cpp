#include "gpu/vulkan/backend/nets/drba/fused_engine.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <utility>

#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kDrbaFusedBlocks;
using kernels::kDrbaFusedEncodeChannels;
using kernels::kDrbaFusedFixedChannels;
using kernels::kDrbaFusedImagePlanes;
using kernels::kDrbaFusedInputPlanes;

constexpr VkDeviceSize kHalf = 2;
constexpr std::uint32_t kLinearGroup = 256;
constexpr std::uint32_t kMaxGroups = 65535;
// Canaux par pixel des deux parties de X_k en Nhwc16 (drba_fused_glue.comp, XHWC) : 48 fixes, 61 au pas
// de 64.
constexpr VkDeviceSize kXFixedPitch = kDrbaFusedFixedChannels;
constexpr VkDeviceSize kXTimePitch = 64;

// Les poussées des noyaux, dans l'ordre de leurs blocs GLSL.
struct PrePush {
  std::uint32_t height, width, reduce0, reduce1, reduce2, groups_x, times_only;
};
struct PostPush {
  std::uint32_t enc_height, enc_width, groups_x;
};
struct GluePush {
  std::uint32_t height, width, full_height, full_width, skip_static;
};
struct FinishPush {
  std::uint32_t height, width, upscale;
};
struct GlueConvPush {
  std::uint32_t height, width, full_height, full_width, cache_width;
};

std::optional<int> number(std::string_view text) {
  int value = 0;
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// Un dispatch linéaire de n fils en groupes de 256 : x borné, le reste en y.
std::array<std::uint32_t, 3> linear_groups(std::uint64_t n, std::uint32_t& groups_x) {
  const std::uint64_t groups = (n + kLinearGroup - 1) / kLinearGroup;
  groups_x = static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, kMaxGroups));
  const auto rows = static_cast<std::uint32_t>((groups + groups_x - 1) / groups_x);
  return {groups_x, rows, 1};
}

bool same_inputs(const std::optional<std::array<BufferView, 2>>& last, std::span<const BufferView, 4> io) {
  return last && (*last)[0] == io[0] && (*last)[1] == io[1];
}

// L'encodeur lit les images réduites au début de X_2 et y écrit les encodages juste après.
std::pair<BufferView, BufferView> encoder_views(const BufferView& x2, std::int64_t enc_plane) {
  const auto plane_bytes = static_cast<VkDeviceSize>(enc_plane) * kHalf;
  return {BufferView{.buffer = x2.buffer,
                     .offset = x2.offset,
                     .size = static_cast<VkDeviceSize>(kDrbaFusedImagePlanes) * plane_bytes},
          BufferView{.buffer = x2.buffer,
                     .offset = x2.offset + static_cast<VkDeviceSize>(kDrbaFusedImagePlanes) * plane_bytes,
                     .size = static_cast<VkDeviceSize>(3 * kDrbaFusedEncodeChannels) * plane_bytes}};
}

// Les entrées (la première en float16, la suivante, « fixe », en plans) et la sortie d'un morceau.
Done expect(VulkanEngine& piece, std::string_view what, std::span<const lower::Dims> in,
            const lower::Dims& out) {
  const lower::Graph& g = piece.net().graph();
  const auto refused = [&] {
    std::string want;
    for (const lower::Dims& d : in) want += (want.empty() ? "" : ", ") + lower::format_dims(d);
    return refuse(RefusalCode::InputMismatch, std::format("DistilDRBA fusionné : {} : {} → {} attendu", what,
                                                          want, lower::format_dims(out)));
  };
  if (g.inputs.size() != in.size() || g.outputs.size() != 1) return refused();
  for (std::size_t i = 0; i < in.size(); ++i) {
    const lower::Tensor& x = g.tensors[g.inputs[i]];
    if (x.type != lower::DataType::F16 || x.dims != in[i] || (i > 0 && x.layout != lower::Layout::Nchw))
      return refused();
  }
  const lower::Tensor& y = g.tensors[g.outputs[0]];
  if (y.type != lower::DataType::F16 || y.dims != out || y.layout != lower::Layout::Nchw) return refused();
  return {};
}

}  // namespace

// --- Clé de l'artefact ---

std::string drba_fused_artifact_key(const DrbaFusedKey& key) {
  std::string artifacts;
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) artifacts += (i == 0 ? "" : "|") + key.artifacts[i];
  return std::format("drba-fused-vk:{}x{}:{}:{}:{}", key.height, key.width, key.plan.tail,
                     key.glue_conv ? "colle-conv" : "parties", artifacts);
}

std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text) {
  constexpr std::string_view kPrefix = "drba-fused-vk:";
  if (!text.starts_with(kPrefix)) return std::nullopt;
  text.remove_prefix(kPrefix.size());
  std::array<std::string_view, 3> head;
  for (std::string_view& field : head) {
    const std::size_t colon = text.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    field = text.substr(0, colon);
    text.remove_prefix(colon + 1);
  }
  DrbaFusedKey key;
  const auto x = head[0].find('x');
  if (x == std::string_view::npos) return std::nullopt;
  const auto h = number(head[0].substr(0, x));
  const auto w = number(head[0].substr(x + 1));
  const auto t = number(head[1]);
  if (!h || !w || !t) return std::nullopt;
  key.height = *h;
  key.width = *w;
  key.plan.tail = *t;
  if (head[2] != "colle-conv" && head[2] != "parties") return std::nullopt;
  key.glue_conv = head[2] == "colle-conv";
  if (!kernels::drba_fused_size_valid(key.plan, key.height, key.width)) return std::nullopt;
  // Les chemins viennent en dernier : ils peuvent porter des « : » (Windows).
  for (std::size_t at = 0;;) {
    const std::size_t bar = text.find('|', at);
    key.artifacts.emplace_back(
        text.substr(at, bar == std::string_view::npos ? std::string_view::npos : bar - at));
    if (bar == std::string_view::npos) break;
    at = bar + 1;
  }
  if (key.artifacts.size() != 2 * kDrbaFusedBlocks + (key.glue_conv ? 0U : 1U)) return std::nullopt;
  return key;
}

// --- Colles ---

Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                            int full_height, int full_width, bool hwc, bool skip_static, const BufferView& y,
                            const BufferView& pair01, const BufferView& x, const BufferView& x_fixed,
                            const BufferView& x_time) {
  const GluePush push{u32(height), u32(width), u32(full_height), u32(full_width), skip_static ? 1U : 0U};
  // Sans Nhwc16 (XHWC = 0), les deux derniers tampons, des plans de X_k, ne sont pas écrits.
  const std::array buffers{y, pair01, x, x_fixed, x_time};
  const std::array constants{hwc ? 1U : 0U};
  return detail::run(pipelines, recorder, "drba_fused_glue", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width)), detail::groups_for(u32(height)), 1});
}

std::expected<RifeMatrixWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head) {
  constexpr int kTaps = 9;
  constexpr int kOut = 48;
  constexpr int kK = 112;  // les 109 canaux de X_2, complétés de poids nuls
  const int ci = head.in_channels;
  const int co = head.out_channels;
  if (ci != kernels::kDrbaFusedNextChannels || co != kOut ||
      head.weights.size() != static_cast<std::size_t>(co * ci * kTaps) ||
      head.bias.size() != static_cast<std::size_t>(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("DistilDRBA fusionné : tête {} → {} hors de la colle par matrices", ci, co));
  RifeMatrixWeights out;
  out.weights.assign(static_cast<std::size_t>(kTaps * kK * co), 0);
  for (int t = 0; t < kTaps; ++t)
    for (int c = 0; c < ci; ++c)
      for (int o = 0; o < co; ++o)
        out.weights[static_cast<std::size_t>((t * kK + c) * co + o)] =
            kernels::ref::float_to_half(head.weights[static_cast<std::size_t>((o * ci + c) * kTaps + t)]);
  out.bias.reserve(static_cast<std::size_t>(16 * co + 4));
  for (int r = 0; r < 16; ++r) out.bias.insert(out.bias.end(), head.bias.begin(), head.bias.end());
  out.bias.insert(out.bias.end(), {head.alpha, 0.0F, 0.0F, 0.0F});
  return out;
}

Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                        int full_height, int full_width, bool cold, const BufferView& y,
                                        const BufferView& pair01, const BufferView& x,
                                        const BufferView& cache, const BufferView& head,
                                        const BufferView& weights, const BufferView& bias,
                                        std::uint32_t subgroup_size) {
  const GlueConvPush push{u32(height), u32(width), u32(full_height), u32(full_width),
                          u32(drba_glue_conv_cache_width(width / 2))};
  const std::array buffers{y, pair01, x, cache, head, weights, bias};
  const std::array constants{cold ? 1U : 0U};
  // Une tuile de 16 × 4 sorties de la tête par groupe de 128 invocations (drba_fused_glue_conv_matrix.comp).
  return detail::run(pipelines, recorder, "drba_fused_glue_conv_matrix", Precision::F16, constants, buffers,
                     {}, detail::bytes_of(push),
                     {detail::groups_for(u32(width / 2), 16), detail::groups_for(u32(height / 2), 4), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

// --- Création ---

namespace {

// Les morceaux du bloc k : sa suite, et la partie fixe de sa tête (sauf la tête faite par la colle).
// heads[k] reçoit la sortie de la partie fixe (rien sans elle).
Done expect_block(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces, int k,
                  std::span<lower::Dims, kDrbaFusedBlocks> heads, int glue_conv_channels) {
  const auto i = static_cast<std::size_t>(k);
  const int h = key.height;
  const int w = key.width;
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(key.plan, k, h, w);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(key.plan, k, h, w);
  // Le dernier bloc n'écrit que les canaux que la fin lit (kDrbaFusedReadChannels), au début de Y_2.
  const int out = k == kDrbaFusedBlocks - 1 ? kernels::kDrbaFusedReadChannels : y.channels;
  if (key.glue_conv && k == kDrbaFusedBlocks - 1)
    return expect(*pieces[i + 1], "bloc 2 sans sa tête",
                  std::array{lower::Dims{1, glue_conv_channels, x.height / 2, x.width / 2}},
                  {1, out, y.height, y.width});
  const lower::Graph& fixed = pieces[i + 1 + kDrbaFusedBlocks]->net().graph();
  if (fixed.outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : partie fixe sans une sortie");
  heads[i] = fixed.tensors[fixed.outputs[0]].dims;
  if (auto ok = expect(*pieces[i + 1 + kDrbaFusedBlocks], std::format("tête fixe du bloc {}", k),
                       std::array{lower::Dims{1, kDrbaFusedFixedChannels, x.height, x.width}}, heads[i]);
      !ok)
    return ok;
  // La suite des blocs 1 et 2 lit ses 61 canaux au pas de 64, bourrage compris (net/head_split.h, padded).
  const auto rest = k > 0 ? static_cast<std::int64_t>(kXTimePitch) : x.channels - kDrbaFusedFixedChannels;
  return expect(*pieces[i + 1], std::format("bloc {}", k),
                std::array{lower::Dims{1, rest, x.height, x.width}, heads[i]}, {1, out, y.height, y.width});
}

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces, const std::optional<net::ConvHead>& head,
    std::uint32_t subgroup) {
  if (!kernels::drba_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("DistilDRBA fusionné : {}×{} hors du découpage", key.width, key.height));
  if (pieces.size() != 2 * kDrbaFusedBlocks + (key.glue_conv ? 0U : 1U))
    return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : nombre de morceaux faux");
  if (key.glue_conv && (!head || subgroup == 0))
    return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : tête du bloc 2 pour la colle absente");
  const int h = key.height;
  const int w = key.width;
  const int t = key.plan.tail;
  if (auto ok = expect(*pieces[0], "encodeur", std::array{lower::Dims{3, 3, h / t, w / t}},
                       {3, kDrbaFusedEncodeChannels, h / t, w / t});
      !ok)
    return std::unexpected(ok.error());
  std::array<lower::Dims, kDrbaFusedBlocks> heads;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok = expect_block(key, pieces, k, heads, head ? head->out_channels : 0); !ok)
      return std::unexpected(ok.error());
  }
  std::unique_ptr<DrbaFusedEngine> engine(new DrbaFusedEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->plan_ = key.plan;
  engine->height_ = h;
  engine->width_ = w;
  engine->layout_ = kernels::drba_fused_layout(key.plan, h, w);
  auto scratch = Buffer::create(context, memory, engine->layout_.bytes, MemoryUse::Device);
  if (!scratch) return std::unexpected(std::move(scratch.error()));
  engine->scratch_.emplace(std::move(*scratch));
  const auto allocate = [&](std::optional<Buffer>& into, VkDeviceSize bytes) -> std::expected<void, Refusal> {
    auto made = Buffer::create(context, memory, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into.emplace(std::move(*made));
    return {};
  };
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    if (key.glue_conv && k == kDrbaFusedBlocks - 1) break;  // ni partie fixe, ni X_2 écrit
    if (auto ok = allocate(engine->head_[i], lower::element_count(heads[i]) * kHalf); !ok)
      return std::unexpected(ok.error());
    const lower::Graph& rest = engine->pieces_[i + 1]->net().graph();
    const lower::Graph& fixed = engine->pieces_[i + 1 + kDrbaFusedBlocks]->net().graph();
    const bool hwc = rest.tensors[rest.inputs[0]].layout == lower::Layout::Nhwc16;
    if (hwc != (fixed.tensors[fixed.inputs[0]].layout == lower::Layout::Nhwc16) || (hwc && k == 0))
      return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : têtes en dispositions différentes");
    if (!hwc) continue;
    const kernels::DrbaFusedDims x = kernels::drba_fused_x(key.plan, k, h, w);
    const auto pixels = static_cast<VkDeviceSize>(x.height) * static_cast<VkDeviceSize>(x.width) * kHalf;
    if (auto ok = allocate(engine->x_fixed_[i], kXFixedPitch * pixels); !ok)
      return std::unexpected(ok.error());
    if (auto ok = allocate(engine->x_time_[i], kXTimePitch * pixels); !ok) return std::unexpected(ok.error());
  }
  if (key.glue_conv) {
    if (auto ok = engine->take_glue_conv(*head, subgroup); !ok) return std::unexpected(ok.error());
  }
  return engine;
}

Done DrbaFusedEngine::take_glue_conv(const net::ConvHead& head, std::uint32_t subgroup) {
  auto matrix = drba_glue_conv_matrix(head);
  if (!matrix) return std::unexpected(matrix.error());
  auto params = upload_matrix(context_, memory_, *matrix, conv_bias_offset_);
  if (!params) return std::unexpected(std::move(params.error()));
  conv_params_.emplace(std::move(*params));
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, kDrbaFusedBlocks - 1, height_, width_);
  const auto rows = static_cast<VkDeviceSize>(x.height / 2);
  const auto channels = static_cast<VkDeviceSize>(head.out_channels);
  const auto cache_bytes =
      rows * static_cast<VkDeviceSize>(drba_glue_conv_cache_width(x.width / 2)) * channels * sizeof(float);
  for (auto [into, bytes] :
       {std::pair{&conv_cache_, cache_bytes},
        std::pair{&conv_out_, rows * static_cast<VkDeviceSize>(x.width / 2) * channels * kHalf}}) {
    auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into->emplace(std::move(*made));
  }
  glue_conv_ = true;
  subgroup_ = subgroup;
  return {};
}

DrbaFusedEngine::~DrbaFusedEngine() = default;

BufferView DrbaFusedEngine::scratch(std::size_t offset, std::int64_t elements) const {
  if (!scratch_) return {};  // posé par create(), toujours là
  return {
      .buffer = scratch_->handle(), .offset = offset, .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

namespace {

BufferView whole(const std::optional<Buffer>& buffer) {
  if (!buffer) return {};
  return {.buffer = buffer->handle(), .offset = 0, .size = buffer->size()};
}

Done submit_net(BackendQueue& queue, VulkanEngine& piece, std::span<const BufferView> ins,
                const BufferView& out) {
  const std::array outs{out};
  auto recording = piece.net().recording(ins, outs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

}  // namespace

BufferView DrbaFusedEngine::fixed_view(int k) const {
  const auto i = static_cast<std::size_t>(k);
  if (x_fixed_[i]) return whole(x_fixed_[i]);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, k, height_, width_);
  return scratch(layout_.x[i], std::int64_t{kDrbaFusedFixedChannels} * x.height * x.width);
}

BufferView DrbaFusedEngine::time_view(int k) const {
  const auto i = static_cast<std::size_t>(k);
  if (x_time_[i]) return whole(x_time_[i]);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, k, height_, width_);
  const std::int64_t plane = std::int64_t{x.height} * x.width;
  return scratch(layout_.x[i] + static_cast<std::size_t>(kDrbaFusedFixedChannels * plane) * kHalf,
                 (x.channels - kDrbaFusedFixedChannels) * plane);
}

// --- Enregistrements ---

Done DrbaFusedEngine::record_glue_conv(Recorder& recorder, bool cold, const BufferView& y,
                                       const BufferView& pair01, const BufferView& x) const {
  const kernels::DrbaFusedDims dims = kernels::drba_fused_x(plan_, kDrbaFusedBlocks - 1, height_, width_);
  const Buffer& params = *conv_params_;
  auto weights = params.view(0, conv_bias_offset_);
  if (!weights) return std::unexpected(weights.error());
  auto bias = params.view(conv_bias_offset_, params.size() - conv_bias_offset_);
  if (!bias) return std::unexpected(bias.error());
  return record_drba_fused_glue_conv_matrix(pipelines_, recorder, dims.height, dims.width, height_, width_,
                                            cold, y, pair01, x, whole(conv_cache_), whole(conv_out_),
                                            *weights, *bias, subgroup_);
}

std::expected<DrbaFusedEngine::Glue*, Refusal> DrbaFusedEngine::glue_for(std::span<const BufferView, 4> io,
                                                                         bool motion) {
  if (Glue* found = glues_.find(io)) return found;
  const int h = height_;
  const int w = width_;
  const int t = plan_.tail;
  const auto x_view = [&](int k) {
    return scratch(layout_.x[static_cast<std::size_t>(k)], kernels::drba_fused_x(plan_, k, h, w).elements());
  };
  const auto y_view = [&](int k) {
    return scratch(layout_.y[static_cast<std::size_t>(k)], kernels::drba_fused_y(plan_, k, h, w).elements());
  };
  auto glue = std::make_unique<Glue>();
  glue->io = {io[0], io[1], io[2], io[3]};
  const auto record = [&](auto&& body) -> std::expected<void, Refusal> {
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    if (auto ok = body(*recorder); !ok) return std::unexpected(ok.error());
    auto done = recorder->finish();
    if (!done) return std::unexpected(std::move(done.error()));
    glue->steps.push_back(std::move(*done));
    return {};
  };
  // pre : neuf plans d'images et un plan du temps par entrée de bloc ; times_only, le plan du temps seul.
  const auto pre = [&](bool times_only) {
    return [&, times_only](Recorder& r) -> Done {
      std::uint64_t elements = 0;
      for (int k = 0; k < kDrbaFusedBlocks; ++k) {
        const int s = kernels::drba_fused_reduce(plan_, k);
        elements += std::uint64_t{times_only ? 1U : 10U} * static_cast<std::uint64_t>(h / s) *
                    static_cast<std::uint64_t>(w / s);
      }
      PrePush push{u32(h),
                   u32(w),
                   u32(kernels::drba_fused_reduce(plan_, 0)),
                   u32(kernels::drba_fused_reduce(plan_, 1)),
                   u32(kernels::drba_fused_reduce(plan_, 2)),
                   0,
                   times_only ? 1U : 0U};
      const auto groups = linear_groups(elements, push.groups_x);
      const std::array buffers{io[0], io[1], x_view(0), x_view(1), x_view(2)};
      return detail::run(pipelines_, r, "drba_fused_pre", Precision::F16, {}, buffers, {},
                         detail::bytes_of(push), groups);
    };
  };
  if (auto ok = record(pre(false)); !ok) return std::unexpected(ok.error());
  if (auto ok = record(pre(true)); !ok) return std::unexpected(ok.error());
  glue->times = std::move(glue->steps.back());
  glue->steps.pop_back();
  // post
  if (auto ok = record([&](Recorder& r) -> Done {
        const std::uint64_t enc = static_cast<std::uint64_t>(h / t) * static_cast<std::uint64_t>(w / t);
        PostPush push{u32(h / t), u32(w / t), 0};
        const auto groups = linear_groups(std::uint64_t{48} * (enc / 4 + enc / 16), push.groups_x);
        const std::array buffers{x_view(2), x_view(1), x_view(0)};
        return detail::run(pipelines_, r, "drba_fused_post", Precision::F16, {}, buffers, {},
                           detail::bytes_of(push), groups);
      });
      !ok)
    return std::unexpected(ok.error());
  // colles des blocs 1 et 2 ; puis, rangées dans times_glues, celles d'un appel D6, qui n'écrivent pas les
  // canaux des images et encodages déjà dans X_k en Nhwc16.
  for (int pass = 0; pass < 2; ++pass)
    for (int k = 1; k < kDrbaFusedBlocks; ++k) {
      // La colle qui fait la tête du bloc 2 : sommes fixes calculées (pass 0) ou relues (pass 1, D6).
      const bool conv = glue_conv_ && k == kDrbaFusedBlocks - 1;
      const bool hwc = x_fixed_[static_cast<std::size_t>(k)].has_value();
      if (pass == 1 && !hwc && !conv) {
        glue->times_glues.emplace_back();
        continue;
      }
      if (auto ok = record([&](Recorder& r) -> Done {
            if (conv) return record_glue_conv(r, pass == 0, y_view(k - 1), io[0], x_view(k));
            const kernels::DrbaFusedDims x = kernels::drba_fused_x(plan_, k, h, w);
            return record_drba_fused_glue(pipelines_, r, x.height, x.width, h, w, hwc, pass == 1,
                                          y_view(k - 1), io[0], x_view(k), fixed_view(k), time_view(k));
          });
          !ok)
        return std::unexpected(ok.error());
      if (pass == 1) {
        glue->times_glues.push_back(std::move(glue->steps.back()));
        glue->steps.pop_back();
      }
    }
  // fin
  if (auto ok = record([&](Recorder& r) -> Done {
        const FinishPush push{u32(h), u32(w), u32(t)};
        const std::array buffers{y_view(kDrbaFusedBlocks - 1), io[0], io[1], io[2], motion ? io[3] : io[2]};
        const std::array constants{motion ? 1U : 0U};
        return detail::run(pipelines_, r, "drba_fused_finish", Precision::F16, constants, buffers, {},
                           detail::bytes_of(push),
                           {detail::groups_for(u32(w)), detail::groups_for(u32(h)), 1});
      });
      !ok)
    return std::unexpected(ok.error());
  return glues_.keep(std::move(glue), retired_);
}

// --- Mise en file ---

std::expected<void, Refusal> DrbaFusedEngine::enqueue_block(BackendQueue& queue, const Glue& glue, int k,
                                                            bool times_only) {
  const auto i = static_cast<std::size_t>(k);
  if (k > 0) {
    const auto& times_glue = glue.times_glues[i - 1];
    if (auto ok = queue.submit(times_only && times_glue ? *times_glue : *glue.steps[1 + i]); !ok)
      return ok;  // colle du bloc k
  }
  const BufferView y = scratch(layout_.y[i], kernels::drba_fused_y(plan_, k, height_, width_).elements());
  if (glue_conv_ && k == kDrbaFusedBlocks - 1)
    return submit_net(queue, *pieces_[i + 1], std::array{whole(conv_out_)}, y);  // la tête faite par la colle
  // La partie fixe de la tête, une fois par paire ; puis la suite, qui la reprend en résiduel.
  const BufferView head = whole(head_[i]);
  if (!times_only) {
    if (auto ok = submit_net(queue, *pieces_[i + 1 + kDrbaFusedBlocks], std::array{fixed_view(k)}, head); !ok)
      return ok;
  }
  return submit_net(queue, *pieces_[i + 1], std::array{time_view(k), head}, y);
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2))
    return refuse(RefusalCode::InputMismatch, "DistilDRBA fusionné : 2 entrées et 1 ou 2 sorties attendues");
  const bool motion = outputs.size() == 2;
  const std::int64_t plane = std::int64_t{height_} * width_;
  const auto view_of = [&](const Tensor& t, int planes,
                           std::string_view what) -> std::expected<BufferView, Refusal> {
    const Shape want{.dims = {1, planes, height_, width_}};
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(
          RefusalCode::InputMismatch,
          std::format("DistilDRBA fusionné : {} FP16 1×{}×{}×{} attendu", what, planes, height_, width_));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(planes * plane) * kHalf};
  };
  std::array<BufferView, 4> io{};
  const std::array<std::expected<BufferView, Refusal>, 4> views{
      view_of(inputs[0], kDrbaFusedInputPlanes, "pair01"),
      view_of(inputs[1], kDrbaFusedInputPlanes, "pair12"),
      view_of(outputs[0], motion ? 4 : 3, motion ? "flot" : "sortie"),
      motion ? view_of(outputs[1], 1, "masque") : std::expected<BufferView, Refusal>(BufferView{})};
  for (std::size_t i = 0; i < views.size(); ++i) {
    if (!views[i]) return std::unexpected(views[i].error());
    io[i] = *views[i];
  }
  glues_.forget_destroyed(retired_);
  // Une entrée de l'appel précédent détruite depuis : sa poignée peut désigner d'autres images.
  if (last_inputs_ && (glues_.gone((*last_inputs_)[0]) || glues_.gone((*last_inputs_)[1])))
    last_inputs_.reset();
  // D6 : mêmes entrées que l'appel précédent, mené jusqu'au bout, et l'appelant dit que seul le temps change.
  const bool times_only = std::exchange(times_only_next_, false) && same_inputs(last_inputs_, io);
  last_inputs_.reset();
  auto glue = glue_for(io, motion);
  if (!glue) return std::unexpected(glue.error());
  const auto& steps = (*glue)->steps;
  const int t = plan_.tail;
  const std::int64_t enc_plane = std::int64_t{height_ / t} * (width_ / t);
  const auto [images, encoded] = encoder_views(
      scratch(layout_.x[2], kernels::drba_fused_x(plan_, 2, height_, width_).elements()), enc_plane);
  if (times_only) {
    if (auto ok = queue.submit(*(*glue)->times); !ok) return ok;  // pre, plans du temps seuls
  } else {
    if (auto ok = queue.submit(*steps[0]); !ok) return ok;  // pre
    if (auto ok = submit_net(queue, *pieces_[0], std::array{images}, encoded); !ok) return ok;
    if (auto ok = queue.submit(*steps[1]); !ok) return ok;  // post
  }
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok = enqueue_block(queue, **glue, k, times_only); !ok) return ok;
  }
  if (auto ok = queue.submit(*steps.back()); !ok) return ok;
  last_inputs_ = std::array{io[0], io[1]};
  return {};
}

}  // namespace kirari::gpu::vk
