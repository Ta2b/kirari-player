// Sections : Bascule vers le natif ; Contrôle du mélange fixé.
//
// La chaîne du RIFE fusionné pour le contrôle du natif (RifeFusedEngine::try_cached, nets/rife/native.cpp) :
// la sortie de la chaîne entière sur la paire de test, l'aiguillage de chaque morceau vers un réseau natif ou
// vers TensorRT, et un morceau seul (rife_native_trial.h).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cuda_fp16.h>
#include <format>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/nets/rife/engine.h"
#include "gpu/nvidia/nets/rife/mix_choice.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "gpu/nvidia/verdict/rife_native_trial.h"

// --- Bascule vers le natif ---

namespace kirari::gpu::cuda {
namespace {

// La mesure du temps, comme celle du SPAN (span_timing.h) : des tours intercalés, chacun d'une passe de
// chauffe puis de deux passes entre deux événements ; la médiane des tours.
constexpr int kTimeWarmup = 1;
constexpr int kTimeRuns = 2;
constexpr int kTimeRounds = 11;

// Un événement CUDA rendu quoi qu'il arrive.
struct Event {
  cudaEvent_t event = nullptr;
  Event() = default;
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  ~Event() {
    if (event != nullptr) cudaEventDestroy(event);
  }
};

}  // namespace

void RifeFusedEngine::forget_passes() {
  graphs_.clear();
  static_cast<void>(graphs_.take_notice());
  kept_.reset();
  hint_ = Hint::None;
  warm_ready_ = false;
  warm_next_ = false;
}

std::expected<std::vector<float>, Refusal> RifeFusedEngine::trial_output(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, std::size_t elements) {
  forget_passes();
  // Trois passes : directe, capture du graphe, rejeu ; la dernière est comparée. Quand le réseau du dernier
  // bloc refait X à la volée, son flot compact part de NaN avant
  // la dernière passe, puis son flot est relu : un pixel oublié y reste non fini. La sortie ne suffit pas à
  // le voir, la fin d'une variante image ramenant un flot NaN au bord de la fenêtre (warp::tap_at) ; une
  // sortie entière à NaN le rend alors à la comparaison, qui écarte l'option.
  const int last = plan_.blocks - 1;
  const bool glue = glued(last);
  const auto flow_elements =
      static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * kRifeCompactFlowPitch;
  const auto x_last = [&] {
    return static_cast<std::byte*>(shared->data()) + scratch_offset_ +
           layout_.x[static_cast<std::size_t>(last)];
  };
  for (int pass = 0; pass < 3; ++pass) {
    // Les sorties partent de NaN : un pixel que la fin (à part ou dans la dernière couche) n'écrit pas ne
    // garde pas la valeur d'une passe d'avant, TensorRT compris.
    for (const Tensor& out : pass == 2 ? outputs : std::span<const Tensor>{}) {
      std::size_t count = 1;
      for (const auto d : out.shape.dims) count *= static_cast<std::size_t>(d);
      if (auto ok = cuda_check(cudaMemsetAsync(fused_address(out), 0xFF, count * 2U, stream),
                               "RIFE natif : sortie à NaN");
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
    if (pass == 2 && glue) {
      if (auto ok = cuda_check(cudaMemsetAsync(x_last(), 0xFF, flow_elements * sizeof(__half), stream),
                               "RIFE natif : X du dernier bloc à NaN");
          !ok)
        return std::unexpected(std::move(ok.error()));
    }
    const Tensor inputs[]{input};
    auto queued = enqueue(stream, shared, inputs, outputs);
    auto checked =
        fused_trial::finish_outcome(std::move(queued), drain_trial(stream, "RIFE natif : fin de l'essai"));
    if (!checked) return std::unexpected(std::move(checked.error()));
  }
  // En variante mouvement, la fin sort le flot tel quel : un NaN s'y voit déjà, la relecture n'y sert pas.
  bool unwritten = false;
  if (glue && !motion_) {
    std::vector<__half> flow(flow_elements);
    if (auto ok = cuda_check(
            cudaMemcpy(flow.data(), x_last(), flow_elements * sizeof(__half), cudaMemcpyDeviceToHost),
            "RIFE natif : flot du dernier bloc");
        !ok)
      return std::unexpected(std::move(ok.error()));
    unwritten = !std::ranges::all_of(flow, [](__half v) { return std::isfinite(__half2float(v)); });
  }
  std::vector<__half> half(elements);
  if (auto ok =
          cuda_check(cudaMemcpy(half.data(), fused_address(outputs[0]), elements * 2, cudaMemcpyDeviceToHost),
                     "RIFE natif : copie de l'essai");
      !ok)
    return std::unexpected(std::move(ok.error()));
  std::vector<float> out(elements);
  if (unwritten)
    std::ranges::fill(out, std::numeric_limits<float>::quiet_NaN());
  else
    std::ranges::transform(half, out.begin(), [](__half v) { return __half2float(v); });
  return out;
}

void RifeFusedEngine::set_route(std::vector<int> route) {
  // Une autre route peut changer le rangement de l'encodage ou les Y gardés.
  if (route != route_) {
    kept_.reset();
    warm_ready_ = false;
  }
  route_ = std::move(route);
  native_on_ = false;
  native_workspace_ = 0;
  route_code_ = 0;
  for (std::size_t p = 0; p < route_.size(); ++p) {
    if (route_[p] < 0) continue;
    native_on_ = true;
    native_workspace_ =
        std::max(native_workspace_, natives_[static_cast<std::size_t>(route_[p])]->workspace_bytes());
    route_code_ |= static_cast<std::uintptr_t>(route_[p] + 1) << (3U * p);
  }
  if (!fused_end_) route_code_ |= kSeparateEnd;
}

void RifeFusedEngine::set_fused_end(bool on) {
  fused_end_ = on;
  route_code_ = on ? route_code_ & ~kSeparateEnd : route_code_ | kSeparateEnd;
}

std::expected<void, Refusal> RifeFusedEngine::run_piece(cudaStream_t stream,
                                                        const std::shared_ptr<SharedActivations>& arena,
                                                        const Tensor& input, int piece,
                                                        const RifeNativeNet* net) {
  if (piece < 0 || piece > plan_.blocks)
    return refuse(RefusalCode::ShapeInvalid, "RIFE natif : morceau hors de la chaîne");
  auto* base = static_cast<std::byte*>(arena->data()) + scratch_offset_;
  if (net != nullptr) arena->used(this, net->workspace_bytes());
  if (piece == 0) {
    if (net != nullptr)
      return cuda_check(net->encode(stream, fused_address(input), base + layout_.encode, arena->data()),
                        "RIFE natif : encodeur");
    const Tensor image = fused_tensor(input.handle, input.offset, 3, height_, width_);
    const Tensor encoded =
        fused_tensor(reinterpret_cast<std::uintptr_t>(base + layout_.encode), 0, 4, height_, width_);
    return run_trt_encoder(stream, arena, image, encoded);
  }
  // Un bloc dont un réseau natif sait calculer l'entrée à la volée se mesure colle comprise, quelle que soit
  // l'option (ce réseau sans elle, use_glue, compris) : sans elle, TensorRT et un réseau qui ne la refait pas
  // passeraient pour plus rapides.
  const int b = piece - 1;
  const auto [encode_a, encode_b] = trial_encodes();
  const void* const in = fused_address(input);
  const bool with_glue = std::ranges::any_of(natives_, [b](const auto& n) { return n->can_glue(b); });
  if (with_glue && (net == nullptr || !net->glues(b))) {
    if (auto ok = launch_glue(stream, in, b, base, encode_a, encode_b); !ok) return ok;
  }
  return run_block(stream, arena, in, b, base, encode_a, encode_b, net);
}

}  // namespace kirari::gpu::cuda

// --- Contrôle du mélange fixé ---

// Le contrôle au chargement du RIFE natif (RifeFusedEngine::try_cached, docs/moteurs.md), sans chrono (ADR
// 0017 §10.4) : les réseaux du mélange fixé, réglés couche par couche sur cette carte (exacts au bit), puis
// la chaîne sur une paire de test contre celle de TensorRT. La paire : un dessin lisse (ondes, un carré aux
// bords francs) et le même décalé de quelques pixels, instant 0,5 ; le flot de RIFE y a du travail sans
// sortir de ce que le réseau voit en lecture.

namespace kirari::gpu::cuda {
namespace {

// L'entrée v1 de RIFE (11 plans) pour la paire de test : A, B (A décalé de (5, 3) pixels), l'instant, la
// grille normalisée et ses pas.
std::vector<__half> test_pair(int h, int w) {
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  std::vector<__half> input(plane * kernels::kFusedInputPlanes);
  const auto drawing = [](float x, float y, int channel) {
    const auto c = static_cast<float>(channel);
    const float wave =
        0.5F + 0.22F * std::sin(0.071F * x + 0.043F * y + c) + 0.12F * std::sin(0.017F * x - 0.029F * y);
    const bool square = std::fmod(std::abs(x), 160.F) < 64.F && std::fmod(std::abs(y), 128.F) < 48.F;
    return std::clamp(square ? 0.9F - 0.2F * c : wave, 0.F, 1.F);
  };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const std::size_t at =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
      const auto fx = static_cast<float>(x);
      const auto fy = static_cast<float>(y);
      for (int c = 0; c < 3; ++c) {
        input[static_cast<std::size_t>(c) * plane + at] = __float2half(drawing(fx, fy, c));
        input[static_cast<std::size_t>(3 + c) * plane + at] = __float2half(drawing(fx - 5.F, fy - 3.F, c));
      }
      input[6 * plane + at] = __float2half(0.5F);
      input[7 * plane + at] = __float2half(2.F * fx / static_cast<float>(w - 1) - 1.F);
      input[8 * plane + at] = __float2half(2.F * fy / static_cast<float>(h - 1) - 1.F);
      input[9 * plane + at] = __float2half(2.F / static_cast<float>(w - 1));
      input[10 * plane + at] = __float2half(2.F / static_cast<float>(h - 1));
    }
  return input;
}

// Les crans de précision d'un morceau natif, du plus rapide au plus juste ; TensorRT au-dessus.
constexpr std::array<RifeNativePrecision, 4> kLadder{{
    {.body = ConvSums::kF16, .head = ConvSums::kF16},
    {.body = ConvSums::kF16, .head = ConvSums::kF32},
    {.body = ConvSums::kMixed, .head = ConvSums::kF32},
    {.body = ConvSums::kF32, .head = ConvSums::kF32},
}};
constexpr std::array<const char*, 4> kLadderNames{"f16", "f16 et tête f32", "mixtes et tête f32", "f32"};
constexpr std::size_t kF32 = 3;
static_assert(kLadder.size() == static_cast<std::size_t>(rife_verdict::kOptionsMax));

// L'option de chaque morceau : 0 TensorRT, 1 + n le réseau n de kLadder.
using rife_mix::Options;

std::string option_name(int o) {
  return o == 0 ? std::string("TensorRT") : std::string(kLadderNames[static_cast<std::size_t>(o - 1)]);
}

std::string mix_name(const Options& options) {
  std::string name;
  for (std::size_t p = 0; p < options.size(); ++p)
    name += std::format("{}{} {}", p == 0 ? "" : ", ", RifeNativeTrial::piece_name(static_cast<int>(p)),
                        option_name(options[p]));
  return name;
}

// La paire de test sur l'appareil, et les sorties de la chaîne d'un seul tenant : flot (4 plans) puis
// masque, ou l'image (3 plans).
struct Pair {
  FusedScratch scratch;
  Tensor input;
  std::vector<Tensor> outputs;
  std::size_t elements = 0;
};

std::expected<void, Refusal> make_pair(Pair& pair, int h, int w, bool motion) {
  // Une erreur collante (contexte perdu) le dit comme telle : l'appelant ne garde pas la chaîne pour autant.
  const auto failed = [](cudaError_t error, const char* step) {
    return std::unexpected(trial_cuda_refusal(error, std::format("RIFE natif : essai ({})", step)));
  };
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  pair.elements = (motion ? 5 : 3) * plane;
  const std::vector<__half> host = test_pair(h, w);
  FusedScratch& scratch = pair.scratch;
  if (cudaError_t e = cudaMalloc(&scratch.buffers[0], host.size() * 2); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMalloc(&scratch.buffers[1], pair.elements * 2); e != cudaSuccess)
    return failed(e, "cudaMalloc");
  if (cudaError_t e = cudaMemcpy(scratch.buffers[0], host.data(), host.size() * 2, cudaMemcpyHostToDevice);
      e != cudaSuccess)
    return failed(e, "cudaMemcpy");
  if (cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking); e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  // Le travail en vol sur les voies finit avant : l'essai écrit dans la zone partagée (comme load).
  if (auto ok = drain_trial_device("RIFE natif : fin des voies avant essai"); !ok) return ok;
  const auto in = reinterpret_cast<std::uintptr_t>(scratch.buffers[0]);
  const auto out = reinterpret_cast<std::uintptr_t>(scratch.buffers[1]);
  pair.input = fused_tensor(in, 0, kernels::kFusedInputPlanes, h, w);
  if (motion)
    pair.outputs = {fused_tensor(out, 0, 4, h, w), fused_tensor(out, 4U * plane * 2U, 1, h, w)};
  else
    pair.outputs = {fused_tensor(out, 0, 3, h, w)};
  return {};
}

// Un réseau par cran de rungs (indices de kLadder), réglé sur stream ; une couche de mêmes sommes reprend la
// forme déjà réglée pour un cran d'avant.
std::expected<std::vector<std::unique_ptr<RifeNativeNet>>, Refusal> ladder_nets(
    const std::vector<RifeNativePiece>& pieces, const std::vector<int>& reduce, int h, int w,
    cudaStream_t stream, const std::vector<std::size_t>& rungs, std::vector<RifeNativeTuned>& tuned) {
  std::vector<std::unique_ptr<RifeNativeNet>> nets;
  for (const std::size_t rung : rungs) {
    std::string error;
    auto net = RifeNativeNet::create(pieces, reduce, h, w, kLadder[rung], stream, tuned, error);
    if (!net) {
      Refusal reason{RefusalCode::FormatUnsupported, "RIFE natif : " + error};
      if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
        reason = lost_refusal(lost, "RIFE natif : réglage");
      auto drained = drain_trial(stream, "RIFE natif : fin du réglage");
      if (!drained) reason = fused_trial::merge(std::move(reason), std::move(drained.error()));
      return std::unexpected(std::move(reason));
    }
    nets.push_back(std::move(net));
  }
  return nets;
}

// --- Verdict gardé ou fixé : route et journal ---

// Les seuls crans du mélange, dans l'ordre de kLadder ; la route renvoie chaque morceau à son réseau.
struct MixRoute {
  std::vector<std::size_t> rungs;
  std::vector<int> route;
};
MixRoute mix_route(const std::vector<int>& options) {
  MixRoute out;
  for (const int o : options)
    if (o > 0 && std::ranges::find(out.rungs, static_cast<std::size_t>(o - 1)) == out.rungs.end())
      out.rungs.push_back(static_cast<std::size_t>(o - 1));
  std::ranges::sort(out.rungs);
  out.route.assign(options.size(), -1);
  for (std::size_t p = 0; p < out.route.size(); ++p)
    if (const int o = options[p]; o > 0)
      out.route[p] =
          static_cast<int>(std::ranges::find(out.rungs, static_cast<std::size_t>(o - 1)) - out.rungs.begin());
  return out;
}

struct CachedReport {
  bool fixed = false;
  bool held = false;
  int w = 0;
  int h = 0;
  double db = 0.0;
  double seconds = 0.0;
  std::size_t rungs = 0;
};
std::vector<std::string> cached_lines(const rife_verdict::Verdict& verdict, std::size_t tuned,
                                      const CachedReport& r) {
  std::vector<std::string> lines{std::format("RIFE natif : {} formes {}, colle {}", tuned,
                                             r.fixed ? "réglées" : "gardées",
                                             verdict.staged ? "16 × 4" : "32 × 4 ou à part")};
  const char* what =
      r.held ? (r.fixed ? "au mélange fixé de l'architecture" : "repris du verdict gardé")
             : (r.fixed ? "au mélange fixé rejeté, essai refait" : "du verdict gardé rejeté, essai refait");
  lines.push_back(
      std::format("RIFE natif {} ({}×{}, {}, fin {} ; chaîne contre TensorRT {:.1f} dB, {:.1f} au "
                  "verdict ; {} réseau(x) réglé(s), {:.1f} s)",
                  what, r.w, r.h, mix_name(verdict.options), verdict.fused_end ? "fondue" : "à part", r.db,
                  verdict.trt_db, r.rungs, r.seconds));
  return lines;
}

}  // namespace

std::expected<std::string, Refusal> RifeFusedEngine::try_hybrid_encoder(
    const RifeNativeConv& tail, const std::shared_ptr<SharedActivations>& shared) {
  Pair pair;
  if (auto ok = make_pair(pair, height_, width_, motion_); !ok) return std::unexpected(std::move(ok.error()));
  std::string error;
  encode_tail_ = RifeNativeNet::create_encode_tail(tail, height_, width_, pair.scratch.stream, error);
  if (!encode_tail_) {
    Refusal reason{RefusalCode::FormatUnsupported, std::move(error)};
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      reason = lost_refusal(lost, "RIFE Lite : transposée de l'encodeur hybride");
    auto drained = drain_trial(pair.scratch.stream, "RIFE Lite : fin du réglage de l'encodeur hybride");
    if (!drained) reason = fused_trial::merge(std::move(reason), std::move(drained.error()));
    return std::unexpected(std::move(reason));
  }
  RifeNativeTrial trial(*this, pair.scratch.stream, shared, pair.input);
  auto accepted = trial.hybrid_encoder();
  auto drained = drain_trial(pair.scratch.stream, "RIFE Lite : fin de l'essai de l'encodeur hybride");
  if (!drained) return fused_trial::finish_outcome(std::move(accepted), std::move(drained));
  encode_hybrid_ = accepted.has_value();
  forget_passes();
  if (!accepted) {
    encode_tail_.reset();
    encode_body_.reset();
  }
  return accepted;
}

void RifeFusedEngine::keep_route(std::vector<int> route, std::int64_t trt_activation) {
  std::vector<std::unique_ptr<RifeNativeNet>> kept;
  std::vector<int> renamed(natives_.size(), -1);
  for (int& r : route) {
    if (r < 0) continue;
    int& slot = renamed[static_cast<std::size_t>(r)];
    if (slot < 0) {
      slot = static_cast<int>(kept.size());
      kept.push_back(std::move(natives_[static_cast<std::size_t>(r)]));
    }
    r = slot;
  }
  natives_ = std::move(kept);
  set_route(std::move(route));
  own_activation_ = std::max(trt_activation, native_workspace_);
  forget_passes();
}

std::expected<RifeFusedEngine::CachedTrial, Refusal> RifeFusedEngine::try_cached(
    const std::vector<RifeNativePiece>& pieces, const std::shared_ptr<SharedActivations>& shared,
    const rife_verdict::Verdict& verdict) {
  if (!hwc8_)
    return refuse(RefusalCode::FormatUnsupported,
                  "RIFE natif : blocs TensorRT en plans, le natif lit et écrit X et Y en HWC8");
  if (verdict.options.size() != static_cast<std::size_t>(plan_.blocks) + 1)
    return refuse(RefusalCode::ShapeInvalid, "RIFE natif : verdict gardé d'un autre nombre de morceaux");
  const int h = height_;
  const int w = width_;
  const std::int64_t trt_activation = own_activation_;
  const auto saved_encodes = encodes_;
  const auto settle = [&](std::vector<int> route, bool fused_end) {
    keep_route(std::move(route), trt_activation);
    set_fused_end(fused_end);
    encodes_ = saved_encodes;
  };
  settle({}, true);
  if (rife_verdict::all_trt(verdict))
    return CachedTrial{.held = true,
                       .lines = {std::format("RIFE natif écarté d'après le verdict gardé ({}×{}), TensorRT "
                                             "garde la chaîne",
                                             w, h)}};
  const auto started = std::chrono::steady_clock::now();
  const auto [rungs, route] = mix_route(verdict.options);
  Pair pair;
  if (auto ok = make_pair(pair, h, w, motion_); !ok) return std::unexpected(std::move(ok.error()));
  cudaStream_t stream = pair.scratch.stream;
  const auto abandon = [&](Refusal refusal) {
    auto drained = drain_trial(stream, "RIFE natif : fin de l'essai gardé");
    if (drained)
      settle({}, true);
    else
      refusal = fused_trial::merge(std::move(refusal), std::move(drained.error()));
    return std::unexpected(std::move(refusal));
  };
  // Un mélange fixé (fixed_verdict) n'a pas de formes : elles se règlent ici, exactes au bit.
  const bool fixed = verdict.tuned.empty();
  auto tuned = verdict.tuned;
  auto nets = ladder_nets(pieces, std::vector<int>(plan_.reduce.begin(), plan_.reduce.begin() + plan_.blocks),
                          h, w, stream, rungs, tuned);
  if (!nets) return abandon(std::move(nets.error()));
  if (!fixed && tuned.size() != verdict.tuned.size())
    return CachedTrial{.held = false,
                       .lines = {"RIFE natif : verdict incomplet ou forme refusée, essai refait"}};
  natives_ = std::move(*nets);
  for (const auto& net : natives_) own_activation_ = std::max(own_activation_, net->workspace_bytes());
  // La colle que l'essai avait gardée à part, bloc par bloc, sur le réseau de ce bloc (parse l'a vérifié
  // natif).
  for (const int b : verdict.apart)
    natives_[static_cast<std::size_t>(route[static_cast<std::size_t>(b) + 1])]->use_glue(b, false);
  set_route({});
  auto reference = trial_output(stream, shared, pair.input, pair.outputs, pair.elements);
  if (!reference) return abandon(std::move(reference.error()));
  if (const int last = route.back(); last >= 0) {
    auto& net = *natives_[static_cast<std::size_t>(last)];
    if (!net.use_staged_glue(plan_.blocks - 1, verdict.staged) && verdict.staged) {
      settle({}, true);
      return CachedTrial{.held = false, .lines = {"RIFE natif : colle gardée indisponible, essai refait"}};
    }
  }
  set_route(route);
  set_fused_end(verdict.fused_end);
  auto chain = trial_output(stream, shared, pair.input, pair.outputs, pair.elements);
  if (!chain) return abandon(std::move(chain.error()));
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const double db = rife_mix::worst_psnr(*reference, *chain, plane, motion_);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  const bool held = rife_verdict::still_holds(verdict, db);
  settle(held ? route : std::vector<int>{}, verdict.fused_end);
  rife_verdict::Verdict kept = verdict;
  kept.tuned = tuned;
  if (fixed) kept.trt_db = db;
  const CachedReport report{
      .fixed = fixed, .held = held, .w = w, .h = h, .db = db, .seconds = seconds, .rungs = rungs.size()};
  return CachedTrial{
      .held = held, .lines = cached_lines(verdict, tuned.size(), report), .verdict = std::move(kept)};
}

rife_verdict::Verdict RifeFusedEngine::fixed_verdict(double min_db) const {
  rife_verdict::Verdict v;
  v.options.assign(static_cast<std::size_t>(plan_.blocks) + 1, 0);
  v.options[0] = 4;  // l'encodeur en f32 : en f16, son effet seul tombe à 41,9 dB
  for (int k = 0; k < plan_.blocks; ++k) {
    const kernels::FusedDims x = kernels::rife_fused_x(plan_, k, height_, width_);
    if (static_cast<long>(x.height) * x.width >= kFixedNativePixels)
      v.options[static_cast<std::size_t>(k) + 1] = 2;
  }
  v.fused_end = true;
  v.staged = false;
  v.trt_db = min_db + rife_verdict::kTolerance;  // la chaîne tient la porte de l'essai contre TensorRT
  return v;
}

}  // namespace kirari::gpu::cuda
