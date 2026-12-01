#include "gpu/vulkan/backend/tfix_fused_engine.h"

#include <limits>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/kernel_ops_detail.h"
#include "gpu/vulkan/compute/refuse.h"
#include "prepare/onnx_cache.h"
#include "prepare/onnx_frames.h"

namespace kirari::gpu::vk {
namespace {
using namespace kernels;
using U = std::uint32_t;
constexpr U width = kTfixVkWidth, height = kTfixVkHeight, pixels = width * height;
constexpr auto packed = kTfixVkPacked;
constexpr auto layout = kTfixVkLayout;
constexpr auto half_level = tfix_level(2, height, width);
constexpr U u(std::uint64_t v) {
  return static_cast<U>(v);
}
static_assert(layout.elements < 0xffffffffu && 36ULL * pixels < 0xffffffffu);
constexpr std::array<U, 8> pack_shape() {
  return {width,
          height,
          u(packed.image),
          u(packed.traits),
          u(packed.pyramid[0]),
          u(packed.pyramid[1]),
          u(packed.pyramid[2]),
          1};
}
std::array<U, 41> window_shape(U l) {
  std::array<U, 41> s{};
  s[0] = u(packed.elements);
  for (std::size_t i = 0; i < 3; ++i) {
    const auto x = tfix_level(static_cast<int>(i), height, width),
               y = tfix_block_y(static_cast<int>(i), height, width);
    s[1 + i] = u(packed.pyramid[i]);
    s[4 + i] = u(layout.x[i]);
    s[7 + i] = u(layout.y[i]);
    s[10 + i] = static_cast<U>(x.width);
    s[13 + i] = static_cast<U>(x.height);
    s[16 + i] = static_cast<U>(y.width);
    s[19 + i] = static_cast<U>(y.height);
    s[22 + i] = static_cast<U>(tfix_in_ld(i == 0 ? kTfixX0 : kTfixX, false));
  }
  s[25] = kTfixY;
  s[27] = 1;
  s[28] = l;
  s[29] = u(layout.elements);
  s[30] = width;
  s[31] = height;
  s[32] = u(layout.conf_in);
  s[33] = u(layout.mask_half);
  s[34] = u(layout.conf_out);
  s[35] = u(layout.net_out);
  s[39] = kTfixConf;
  s[40] = 1;
  return s;
}
std::expected<BufferView, Refusal> view(const VulkanBackend& owner, const Tensor& t, const Shape& shape) {
  const auto n = dense_tensor_bytes(TensorType::F16, shape);
  if (t.handle == 0 || t.type != TensorType::F16 || t.shape != shape || !owner.owns_tfix_view(t, n))
    return refuse(RefusalCode::InputMismatch,
                  "TemporalFix Vulkan : vue FP16, propriétaire, plage ou alignement invalide");
  return BufferView{detail::to_buffer(t.handle), t.offset, n};
}
bool overlap(BufferView a, BufferView b) {
  return a.buffer == b.buffer && a.offset < b.offset + b.size && b.offset < a.offset + a.size;
}
BufferView slice(BufferView parent, std::uint64_t offset, const Shape& s) {
  return {parent.buffer, parent.offset + 2 * offset, dense_tensor_bytes(TensorType::F16, s)};
}
std::array<U, 3> groups(U words, bool linear2d) {
  const U n = (words + 127u) / 128u, gx = linear2d ? std::min(n, 32768u) : n;
  return {gx, (n + gx - 1) / gx, 1};
}
bool graph_shape(VulkanEngine& piece, const TfixVkPieceShape& s) {
  const auto& g = piece.net().graph();
  if (g.inputs.size() != 1 || g.outputs.size() != 1) return false;
  const auto check = [&](ir::TensorId id, const Shape& sh) {
    const auto& t = g.tensors[id];
    return t.type == ir::DataType::F16 && std::ranges::equal(t.dims, sh.dims) &&
           ir::storage_bytes(t) == dense_tensor_bytes(TensorType::F16, sh);
  };
  return check(g.inputs[0], s.in) && check(g.outputs[0], s.out);
}
}  // namespace

std::expected<std::unique_ptr<TfixFusedVkEngine>, Refusal> TfixFusedVkEngine::create(
    VulkanBackend& owner, PipelineCache& cache, prepare::TfixRole role,
    std::vector<std::unique_ptr<VulkanEngine>> pieces) {
  if (!owner.supports_tfix_private() || pieces.size() != prepare::tfix_piece_count(role))
    return refuse(RefusalCode::FeatureUnavailable,
                  "TemporalFix Vulkan privé : capacité ou nombre de morceaux");
  for (std::size_t i = 0; i < pieces.size(); ++i)
    if (!graph_shape(*pieces[i], tfix_vk_piece_shape(role, i)))
      return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : forme stock d'un morceau modifiée");
  std::unique_ptr<TfixFusedVkEngine> engine(new TfixFusedVkEngine(owner, role));
  engine->pieces_ = std::move(pieces);
  const bool encoder = role == prepare::TfixRole::Encoder;
  if (encoder) {
    engine->inputs_ = {"input"};
    engine->outputs_ = {"features"};
  } else {
    for (int r = 0; r < kTfixFrames; ++r) engine->inputs_.push_back(prepare::frame_input_name("input", r));
    for (int r = 0; r < kTfixFrames; ++r)
      engine->inputs_.push_back(prepare::feature_input_name("features", r));
    engine->outputs_ = {"output"};
    auto z = Buffer::create(owner.context(), owner.memory(), layout.bytes(), MemoryUse::Device);
    if (!z) return std::unexpected(z.error());
    auto c = Buffer::create(owner.context(), owner.memory(), kTfixVkConfBytes, MemoryUse::Device);
    if (!c) return std::unexpected(c.error());
    engine->zone_.emplace(std::move(*z));
    engine->conf_.emplace(std::move(*c));
  }
  for (std::size_t i = encoder ? 0 : 2; i < (encoder ? 2u : 8u); ++i) {
    auto p = cache.get(PipelineDesc{.shader = kTfixVkShaders[i],
                                    .constants = {},
                                    .buffers = i < 2   ? 3u
                                               : i < 4 ? 9u
                                                       : 12u});
    if (!p) return std::unexpected(p.error());
    engine->pipelines_[i] = *p;
  }
  return engine;
}
TfixFusedVkEngine::~TfixFusedVkEngine() = default;

std::expected<std::unique_ptr<Recording>, Refusal> TfixFusedVkEngine::record(std::size_t shader,
                                                                             std::vector<BufferView> views,
                                                                             std::span<const U> shape,
                                                                             U words, bool linear2d) {
  auto r = Recorder::begin(owner_.context(), owner_.memory());
  if (!r) return std::unexpected(r.error());
  auto c = r->constants(std::as_bytes(shape));
  if (!c) return std::unexpected(c.error());
  views[shader < 2 ? 2 : 8] = *c;
  if (auto ok = r->dispatch(*pipelines_[shader], views, {}, {}, groups(words, linear2d)); !ok)
    return std::unexpected(ok.error());
  return r->finish();
}
Done TfixFusedVkEngine::piece(BackendQueue& q, std::size_t i, BufferView in, BufferView out) {
  auto r = pieces_[i]->net().recording(std::span(&in, 1), std::span(&out, 1));
  if (!r) return std::unexpected(r.error());
  return q.submit(**r);
}
Done TfixFusedVkEngine::submit(BackendQueue& q, std::unique_ptr<Recording> r) {
  const auto ok = q.submit(*r);
  retired_.retire(std::move(r));
  return ok;
}

Done TfixFusedVkEngine::enqueue(BackendQueue& q, std::span<const Tensor> inputs, std::span<Tensor> outputs) {
  const bool enc = role_ == prepare::TfixRole::Encoder;
  if (inputs.size() != (enc ? 1u : 14u) || outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : ports différents du contrat");
  const auto im = tfix_vk_image_shape(), ps = tfix_vk_packed_shape();
  auto out = view(owner_, outputs[0], enc ? ps : im);
  if (!out) return std::unexpected(out.error());
  std::vector<BufferView> in;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    auto v = view(owner_, inputs[i], i < 7 ? im : ps);
    if (!v) return std::unexpected(v.error());
    if (overlap(*v, *out))
      return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : sortie recouvre une entrée");
    in.push_back(*v);
  }
  retired_.collect();
  if (enc) {
    BufferView dest = *out;
    dest.size = 2 * packed.elements;
    const auto shape = pack_shape();
    auto a = record(0, {in[0], dest, {}}, shape, 3 * pixels / 2, false);
    if (!a) return std::unexpected(a.error());
    U pp = 0;
    for (int l = 0; l < 3; ++l) pp += static_cast<U>((tfix_level(l, height, width).elements() + 1) / 2);
    auto b = record(1, {in[0], dest, {}}, shape, pp, false);
    if (!b) return std::unexpected(b.error());
    const auto s = tfix_vk_piece_shape(role_, 0);
    if (auto ok = submit(q, std::move(*a)); !ok) return ok;
    if (auto ok = piece(q, 0, slice(dest, packed.image, s.in), slice(dest, packed.traits, s.out)); !ok)
      return ok;
    return submit(q, std::move(*b));
  }
  // Les buffers du cache lecteur sont indépendants (des répétitions sont autorisées aux bords).
  // Tous les descripteurs sont construits avant d'effectuer la première soumission.
  std::vector<BufferView> base;
  for (std::size_t i = 7; i < 14; ++i) {
    auto v = in[i];
    v.size = 2 * packed.elements;
    base.push_back(v);
  }
  base.push_back(zone_->view());
  base.push_back({});
  auto final = base;
  final.push_back(in[kTfixCenter]);
  final.push_back(conf_->view());
  final.push_back(*out);
  std::array<std::unique_ptr<Recording>, 7> r;
  for (U l = 0; l < 3; ++l) {
    const auto s = window_shape(l);
    const U n = 6u * s[22 + l] * s[10 + l] * s[13 + l];
    auto a = record(l == 0 ? 2 : 3, base, s, n / 2, true);
    if (!a) return std::unexpected(a.error());
    r[l] = std::move(*a);
  }
  const auto s = window_shape(2);
  const std::array<U, 4> n{36 * pixels / 2, static_cast<U>(6 * (kTfixConf + 1) * half_level.plane() / 2),
                           3 * pixels / 2, 12 * pixels / 2};
  for (std::size_t i = 0; i < n.size(); ++i) {
    auto a = record(i + 4, final, s, n[i], true);
    if (!a) return std::unexpected(a.error());
    r[i + 3] = std::move(*a);
  }
  const auto z = zone_->view();
  for (std::size_t l = 0; l < 3; ++l) {
    const auto p = tfix_vk_piece_shape(role_, l);
    if (auto ok = submit(q, std::move(r[l])); !ok) return ok;
    if (auto ok = piece(q, l, slice(z, layout.x[l], p.in), slice(z, layout.y[l], p.out)); !ok) return ok;
  }
  if (auto ok = submit(q, std::move(r[3])); !ok) return ok;
  if (auto ok = submit(q, std::move(r[4])); !ok) return ok;
  const auto p = tfix_vk_piece_shape(role_, 3);
  if (auto ok = piece(q, 3, slice(z, layout.conf_in, p.in), slice(z, layout.conf_out, p.out)); !ok) return ok;
  if (auto ok = submit(q, std::move(r[5])); !ok) return ok;
  return submit(q, std::move(r[6]));
}

}  // namespace kirari::gpu::vk
