#include "gpu/vulkan/backend/tfix_fused_engine.h"

#include <bit>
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
static_assert(sizeof(float) == sizeof(U) && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<double>::is_iec559);
constexpr U ratio_bits(U n, U m) {
  return std::bit_cast<U>(static_cast<float>(static_cast<double>(n) / static_cast<double>(m)));
}
constexpr std::array<U, 14> pack_shape() {
  std::array<U, 14> s{width,
                      height,
                      u(packed.image),
                      u(packed.traits),
                      u(packed.pyramid[0]),
                      u(packed.pyramid[1]),
                      u(packed.pyramid[2]),
                      1};
  for (std::size_t i = 0; i < 3; ++i) {
    const auto d = tfix_level(static_cast<int>(i), height, width);
    s[8 + 2 * i] = ratio_bits(width, static_cast<U>(d.width));
    s[9 + 2 * i] = ratio_bits(height, static_cast<U>(d.height));
  }
  return s;
}
static_assert(pack_shape()[8] == 1090519040u && pack_shape()[9] == 1090395678u &&
              pack_shape()[10] == 1082130432u && pack_shape()[11] == 1082130432u &&
              pack_shape()[12] == 1073741824u && pack_shape()[13] == 1073741824u);
static_assert(layout.x[1] % 128u == 0 && layout.x[2] % 128u == 0 && tfix_in_ld(kTfixX, false) == 26);
// Le grain de la colle conf est un mot : deux pixels du même plan, jamais deux canaux.
static_assert(kTfixSupports==6 && kTfixConf==25 && half_level.plane()%2==0 && half_level.width%2==0);
static_assert(layout.conf_in%2==0 && layout.mask_half%2==0 && layout.conf_out%2==0);
static_assert(layout.conf_in+6*25*static_cast<std::size_t>(half_level.plane())<=layout.mask_half &&
              layout.mask_half+6*static_cast<std::size_t>(half_level.plane())<=layout.conf_out);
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
  for (std::size_t i = encoder ? 0 : 2; i < (encoder ? 2u : kTfixVkShaders.size()); ++i) {
    auto p = cache.get(PipelineDesc{.shader = kTfixVkShaders[i],
                                    .constants = {},
                                    .buffers = i < 2             ? 3u
                                               : i < 4 || i == 8 ? 9u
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
std::expected<std::unique_ptr<Recording>, Refusal> TfixFusedVkEngine::record_flow_glue(
    std::vector<BufferView> views, std::span<const U> shape, U flow_words, U glue_words) {
  if (views.size() != 9 || shape.size() != 41 || shape[28] < 1 || shape[28] > 2 || shape[26] != 0 ||
      flow_words == 0 || glue_words != 13u * flow_words)
    return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : contrat flot/colle différent");
  auto r = Recorder::begin(owner_.context(), owner_.memory());
  if (!r) return std::unexpected(r.error());
  auto c = r->constants(std::as_bytes(shape));
  if (!c) return std::unexpected(c.error());
  views[8] = *c;
  // Le flot est matérialisé dans c24/25 de la même zone ; le deuxième dispatch
  // ne touche pas ces paires. AfterPrevious insère la dépendance mémoire.
  if (auto ok =
          r->dispatch(*pipelines_[8], views, {}, {}, groups(flow_words, true), DispatchOrder::AfterPrevious);
      !ok)
    return std::unexpected(ok.error());
  if (auto ok =
          r->dispatch(*pipelines_[3], views, {}, {}, groups(glue_words, true), DispatchOrder::AfterPrevious);
      !ok)
    return std::unexpected(ok.error());
  auto done = r->finish();
  if (!done) return std::unexpected(done.error());
  if ((*done)->barriers() == 0)
    return refuse(RefusalCode::GraphInvalid, "TemporalFix Vulkan : barrière flot→colle absente");
  return done;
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
    auto a = l == 0 ? record(2, base, s, n / 2, true)
                    : record_flow_glue(base, s, 6u * s[10 + l] * s[13 + l], n / 2);
    if (!a) return std::unexpected(a.error());
    r[l] = std::move(*a);
  }
  const auto s = window_shape(2);
  if (s[26]!=0 || s[36]!=0 || s[39]!=25)
    return refuse(RefusalCode::InputMismatch, "TemporalFix Vulkan : contrat conf CHW/phase différent");
  auto shapePrep=s;
  shapePrep[36]=1;
  auto prep=record(5,final,shapePrep,static_cast<U>(6*5*half_level.plane()/2),true);
  if (!prep) return std::unexpected(prep.error());
  const std::array<U, 4> n{36 * pixels / 2, static_cast<U>(6 * 8 * half_level.plane() / 2),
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
  // La préparation n'écrit que ses plans CHW conf/mask, la passe directe les autres.
  // La dépendance de file et la barrière finale de Recorder protègent le consommateur réseau.
  if (auto ok = submit(q, std::move(*prep)); !ok) return ok;
  if (auto ok = submit(q, std::move(r[4])); !ok) return ok;
  const auto p = tfix_vk_piece_shape(role_, 3);
  if (auto ok = piece(q, 3, slice(z, layout.conf_in, p.in), slice(z, layout.conf_out, p.out)); !ok) return ok;
  if (auto ok = submit(q, std::move(r[5])); !ok) return ok;
  return submit(q, std::move(r[6]));
}

}  // namespace kirari::gpu::vk
