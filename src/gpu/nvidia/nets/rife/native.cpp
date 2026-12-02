// Sections : Bascule vers le natif ; Essai et mélange natifs.
//
// La chaîne du RIFE fusionné pour l'essai du natif (RifeFusedEngine::try_native, nets/rife/native.cpp) : la
// sortie de la chaîne entière sur la paire de test, le temps d'une passe de lecture de plusieurs aiguillages
// en tours intercalés, l'aiguillage de chaque morceau vers un réseau natif ou vers TensorRT, et un morceau
// seul (rife_native_trial.h).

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

double median(std::vector<double> of) {
  std::ranges::sort(of);
  return of.empty() ? 0.0 : of[of.size() / 2];
}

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

std::expected<std::vector<double>, Refusal> RifeFusedEngine::trial_times(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, std::span<const TrialRoute> routes) {
  const auto failed = [](cudaError_t error, const char* step) {
    static_cast<void>(cudaGetLastError());
    return std::unexpected(cuda_refusal(error, std::format("RIFE natif : mesure du temps ({})", step)));
  };
  Event start;
  Event stop;
  for (Event* event : {&start, &stop})
    if (const cudaError_t e = cudaEventCreate(&event->event); e != cudaSuccess)
      return failed(e, "cudaEventCreate");
  const Tensor inputs[]{input};
  // Une passe de lecture ×2 : la B d'avant devient A, seule la nouvelle B s'encode. Chaque aiguillage a ses
  // graphes (il est dans leur clé), rejoués comme en lecture une fois capturés.
  const auto pass = [&]() -> std::expected<void, Refusal> {
    next_pair_follows();
    return enqueue(stream, shared, inputs, outputs);
  };
  // Le lot de l'aiguillage v. warm : passes de chauffe (au premier tour, un premier lancement puis une
  // capture par emplacement de A).
  const auto batch = [&](std::size_t v, int warm) -> std::expected<double, Refusal> {
    set_route(routes[v].pieces);
    set_fused_end(routes[v].fused_end);
    std::expected<void, Refusal> ok;
    for (int i = 0; i < warm && ok; ++i) ok = pass();
    cudaError_t e = ok ? cudaEventRecord(start.event, stream) : cudaSuccess;
    for (int i = 0; i < kTimeRuns && ok && e == cudaSuccess; ++i) ok = pass();
    if (ok && e == cudaSuccess) e = cudaEventRecord(stop.event, stream);
    if (ok && e == cudaSuccess) e = cudaEventSynchronize(stop.event);
    float ms = 0.F;
    if (ok && e == cudaSuccess) e = cudaEventElapsedTime(&ms, start.event, stop.event);
    if (!ok) return std::unexpected(std::move(ok.error()));
    if (e != cudaSuccess) return failed(e, "événement");
    if (!(ms > 0.F)) return refuse(RefusalCode::VendorCallFailed, "RIFE natif : lot mesuré à 0 ms");
    return static_cast<double>(ms) / kTimeRuns;
  };
  std::vector<std::vector<double>> rounds(routes.size());
  for (int round = 0; round < kTimeRounds; ++round)
    for (std::size_t i = 0; i < routes.size(); ++i) {
      const std::size_t v = round % 2 == 0 ? i : routes.size() - 1 - i;  // dans l'ordre, puis l'inverse
      auto ms = batch(v, round == 0 ? 4 : kTimeWarmup);
      if (!ms) return std::unexpected(std::move(ms.error()));
      rounds[v].push_back(*ms);
    }
  std::vector<double> times(rounds.size());
  std::ranges::transform(rounds, times.begin(), median);
  return times;
}

std::expected<std::vector<double>, Refusal> RifeFusedEngine::trial_mix_times(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
    std::span<const Tensor> outputs, const std::vector<int>& route) {
  set_route(route);
  set_fused_end(true);
  std::vector<TrialRoute> routes{{}, {.pieces = route}};
  auto* base = static_cast<std::byte*>(shared->data()) + scratch_offset_;
  if (fused_end(finish_params(fused_address(input), base, outputs)))
    routes.push_back({.pieces = route, .fused_end = false});
  return trial_times(stream, shared, input, outputs, routes);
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

// --- Essai et mélange natifs ---

// L'essai au chargement du RIFE natif (RifeFusedEngine::try_native, docs/rife-natif.md). Quatre réseaux
// natifs (sommes f16 ; f16 et tête f32 ; mixtes et tête f32 ; f32), chacun réglé couche par couche sur cette
// carte. Une paire de test passe par la chaîne avec les moteurs TensorRT ; chaque morceau (l'encodeur, chaque
// bloc) est ensuite chronométré puis jugé seul, par TensorRT et par chaque réseau (rife_native_trial.h). La
// chaîne native f32 sert de référence quand la garde la reconnaît (rife_mix::reference_of) : chaque morceau
// f32 près du sien de TensorRT sur la même entrée, la chaîne de TensorRT pas trop loin ; sinon la chaîne de
// TensorRT, comme avant. Le mélange retenu (rife_mix::choose_mix) est le plus rapide qui tient la barre
// contre elle, vérifié sur la chaîne ; il n'est gardé que s'il bat TensorRT d'au moins kMinGain sur une passe
// de lecture chronométrée (en deçà, l'écart tient de la mesure). La paire : un dessin lisse (ondes, un carré
// aux bords francs) et le même décalé de quelques pixels, instant 0,5 ; le flot de RIFE y a du travail sans
// sortir de ce que le réseau voit en lecture.

namespace kirari::gpu::cuda {
namespace {

constexpr double kMinGain = 0.02;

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
    {.body = RifeNativeSums::kF16, .head = RifeNativeSums::kF16},
    {.body = RifeNativeSums::kF16, .head = RifeNativeSums::kF32},
    {.body = RifeNativeSums::kMixed, .head = RifeNativeSums::kF32},
    {.body = RifeNativeSums::kF32, .head = RifeNativeSums::kF32},
}};
constexpr std::array<const char*, 4> kLadderNames{"f16", "f16 et tête f32", "mixtes et tête f32", "f32"};
constexpr std::size_t kF32 = 3;
static_assert(kLadder.size() == static_cast<std::size_t>(rife_verdict::kOptionsMax));

// L'option de chaque morceau : 0 TensorRT, 1 + n le réseau n de kLadder.
using rife_mix::Options;

std::vector<int> route_of(const Options& options) {
  std::vector<int> route(options.size());
  std::ranges::transform(options, route.begin(), [](int o) { return o - 1; });
  return route;
}

// Les blocs dont le réseau retenu (options, nets : l'échelle entière) garde la colle à part plutôt que son
// entrée à la volée.
std::vector<int> apart_blocks(const Options& options,
                              const std::vector<std::unique_ptr<RifeNativeNet>>& nets) {
  std::vector<int> out;
  for (std::size_t p = 1; p < options.size(); ++p) {
    const int b = static_cast<int>(p) - 1;
    if (const int o = options[p]; o > 0 && nets[static_cast<std::size_t>(o - 1)]->can_glue(b) &&
                                  !nets[static_cast<std::size_t>(o - 1)]->glues(b))
      out.push_back(b);
  }
  return out;
}

// Les options du verdict indexent encore le banc complet, avant que la route de lecture le compacte.
rife_verdict::Verdict record_native_verdict(const Options& options, std::size_t pieces, bool faster,
                                            bool separate, double trt_db, int last_block,
                                            const std::vector<std::unique_ptr<RifeNativeNet>>& nets,
                                            std::vector<RifeNativeTuned>& tuned) {
  if (!faster) return {.options = Options(pieces, 0)};
  rife_verdict::Verdict recorded{options, !separate, trt_db, apart_blocks(options, nets)};
  if (const int last = options.back(); last > 0)
    recorded.staged = nets[static_cast<std::size_t>(last - 1)]->staged_glue(last_block);
  recorded.tuned = std::move(tuned);
  return recorded;
}

void append_end_timing(std::vector<std::string>& lines, const std::vector<double>& chain, bool separate) {
  if (chain.size() == 3)
    lines.push_back(
        std::format("RIFE natif, fin du dernier bloc : fondue {:.3f} ms, à part {:.3f} ms, {} gardée",
                    chain[1], chain[2], separate ? "à part" : "fondue"));
}

std::string option_name(int o) {
  return o == 0 ? std::string("TensorRT") : std::string(kLadderNames[static_cast<std::size_t>(o - 1)]);
}

// Une ligne par morceau : le temps seul de chaque option, la justesse de chaque réseau.
std::vector<std::string> piece_lines(const std::vector<std::vector<double>>& times,
                                     const std::vector<std::vector<double>>& quality) {
  std::vector<std::string> lines;
  for (std::size_t p = 0; p < times.size(); ++p) {
    std::string line = std::format("RIFE natif, {} seul : TensorRT {:.3f} ms",
                                   RifeNativeTrial::piece_name(static_cast<int>(p)), times[p][0]);
    for (std::size_t n = 0; n < quality[p].size(); ++n)
      line += std::format(" ; {} {:.3f} ms ({:.1f} dB)", kLadderNames[n], times[p][n + 1], quality[p][n]);
    lines.push_back(std::move(line));
  }
  return lines;
}

// La ligne de journal des effets de chaque option, seule hors de la référence.
std::string effects_line(const std::vector<rife_mix::Effect>& effects, bool native) {
  std::string line = std::format("RIFE natif, effet de chaque option sur la chaîne (le reste {})",
                                 native ? "en natif f32" : "à TensorRT");
  for (const rife_mix::Effect& e : effects)
    line += std::format(" ; {} {} {:.1f} dB", rife_mix::piece_name(e.piece), option_name(e.option), e.db);
  return line;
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

std::expected<RifeFusedEngine::NativeTrial, Refusal> RifeFusedEngine::try_native(
    const std::vector<RifeNativePiece>& pieces, const std::shared_ptr<SharedActivations>& shared,
    double min_db) {
  if (!hwc8_)
    return refuse(RefusalCode::FormatUnsupported,
                  "RIFE natif : blocs TensorRT en plans, le natif lit et écrit X et Y en HWC8");
  const int h = height_;
  const int w = width_;
  const auto plane = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  Pair pair;
  if (auto ok = make_pair(pair, h, w, motion_); !ok) return std::unexpected(std::move(ok.error()));
  cudaStream_t stream = pair.scratch.stream;
  // Quoi qu'il arrive, l'essai rend la chaîne à TensorRT ou à l'aiguillage retenu (sans les réseaux qu'il
  // n'emploie pas), sans graphe de l'essai (ils visent les tampons de l'essai, libérés au retour), et laisse
  // les comptes d'encodage de la lecture.
  const std::int64_t trt_activation = own_activation_;
  const auto saved_encodes = encodes_;
  const auto settle = [&](std::vector<int> route, bool fused_end = true) {
    keep_route(std::move(route), trt_activation);
    set_fused_end(fused_end);
    encodes_ = saved_encodes;
  };
  const auto abandon = [&](Refusal refusal) {
    auto drained = drain_trial(stream, "RIFE natif : fin de l'essai");
    if (drained)
      settle({});
    else
      refusal = fused_trial::merge(std::move(refusal), std::move(drained.error()));
    return std::unexpected(std::move(refusal));
  };
  settle({});
  const auto started = std::chrono::steady_clock::now();
  const auto seconds = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  };
  std::vector<RifeNativeTuned> tuned;
  auto nets = ladder_nets(pieces, std::vector<int>(plan_.reduce.begin(), plan_.reduce.begin() + plan_.blocks),
                          h, w, stream, {0, 1, 2, 3}, tuned);
  if (!nets) return abandon(std::move(nets.error()));
  natives_ = std::move(*nets);
  const double tuning = seconds();
  // Tous les réseaux sous le même plancher : la zone ne bouge plus d'un essai à l'autre, et les X_k de la
  // passe de TensorRT restent en place pour les morceaux seuls.
  for (const auto& net : natives_) own_activation_ = std::max(own_activation_, net->workspace_bytes());
  const auto run_chain = [&](const std::vector<int>& route) {
    set_route(route);
    set_fused_end(true);
    return trial_output(stream, shared, pair.input, pair.outputs, pair.elements);
  };
  auto reference = run_chain({});
  if (!reference) return abandon(std::move(reference.error()));
  std::vector<RifeNativeNet*> nets_view(natives_.size());
  std::ranges::transform(natives_, nets_view.begin(), [](const auto& net) { return net.get(); });
  const std::vector<const RifeNativeNet*> view(nets_view.begin(), nets_view.end());
  RifeNativeTrial trial(*this, stream, shared, pair.input);
  // Le temps d'abord : il pose la colle que chaque réseau garde (à la volée ou à part), et la justesse des
  // morceaux, puis la chaîne, se mesurent avec elle.
  auto times = trial.times(nets_view, kLadderNames);
  if (!times) return abandon(std::move(times.error()));
  auto quality = trial.quality(view);
  if (!quality) return abandon(std::move(quality.error()));
  auto profile = trial.profile(*natives_[0], kLadderNames[0]);
  if (!profile) return abandon(std::move(profile.error()));
  std::vector<std::string> lines{
      std::format("RIFE natif : {} réseaux réglés couche par couche en {:.2f} s", natives_.size(), tuning)};
  std::ranges::move(piece_lines(*times, *quality), std::back_inserter(lines));
  lines.insert(lines.end(), profile->begin(), profile->end());
  lines.insert(lines.end(), trial.notes().begin(), trial.notes().end());

  // La référence : la chaîne native f32, la plus proche du calcul exact, si la garde la reconnaît
  // (nets/rife/mix_choice.h) ; sinon TensorRT, à min_db.
  auto exact = run_chain(std::vector<int>(times->size(), static_cast<int>(kF32)));
  if (!exact) return abandon(std::move(exact.error()));
  std::vector<double> pieces_db(quality->size());
  std::ranges::transform(*quality, pieces_db.begin(), [](const std::vector<double>& q) { return q[kF32]; });
  const rife_mix::Reference ref =
      rife_mix::reference_of(pieces_db, rife_mix::group_db(*exact, *reference, plane, motion_), min_db);
  const rife_mix::Judge judge{.want = ref.native ? &*exact : &*reference,
                              .plane = plane,
                              .motion = motion_,
                              .bar_db = ref.bar_db,
                              .base = ref.native ? static_cast<int>(kF32) + 1 : 0};
  lines.push_back(std::format("RIFE natif, référence du mélange : {} ({})",
                              ref.native ? "le natif f32" : "TensorRT", ref.why));
  const Options fastest = rife_mix::fastest_options(*times);
  auto mix = rife_mix::choose_mix(*times, judge, [&](const Options& o) { return run_chain(route_of(o)); });
  if (!mix) return abandon(std::move(mix.error()));
  if (!mix->effects.empty()) lines.push_back(effects_line(mix->effects, ref.native));
  const double bar = std::ranges::min(ref.bar_db);
  if (rife_mix::all_trt(mix->options)) {
    settle({});
    lines.push_back(std::format("RIFE natif écarté, TensorRT garde la chaîne ({}×{} : {})", w, h,
                                rife_mix::all_trt(fastest)
                                    ? "TensorRT plus rapide sur chaque morceau"
                                    : std::format("aucun mélange ne tient {:.1f} dB", bar)));
    return NativeTrial{.lines = std::move(lines), .verdict = {.options = Options(times->size(), 0)}};
  }
  forget_passes();
  auto chain = trial_mix_times(stream, shared, pair.input, pair.outputs, route_of(mix->options));
  if (!chain) return abandon(std::move(chain.error()));
  const bool can_fuse = chain->size() == 3;
  const bool separate = can_fuse && (*chain)[2] < (*chain)[1];
  const double native_ms = separate ? (*chain)[2] : (*chain)[1];
  const bool faster = native_ms <= (*chain)[0] * (1.0 - kMinGain);
  const std::string verdict = faster ? "RIFE natif retenu" : "RIFE natif écarté, TensorRT plus rapide";
  lines.push_back(std::format(
      "{} ({}×{}, {} ; chaîne contre la référence {:.1f} dB (prévus {:.1f}), seuil {:.1f} dB ; contre "
      "TensorRT {:.1f} dB ; contre le natif f32 : chaîne {:.1f} dB, TensorRT {:.1f} dB ; passe de lecture "
      "×2 : TensorRT {:.2f} ms, mélange {:.2f} ms ; essai {:.1f} s)",
      verdict, w, h, mix_name(mix->options), mix->db, mix->predicted, bar,
      rife_mix::worst_psnr(*reference, mix->out, plane, motion_),
      rife_mix::worst_psnr(*exact, mix->out, plane, motion_),
      rife_mix::worst_psnr(*exact, *reference, plane, motion_), (*chain)[0], native_ms, seconds()));
  append_end_timing(lines, *chain, separate);
  const double trt_db = rife_mix::worst_psnr(*reference, mix->out, plane, motion_);
  auto recorded = record_native_verdict(mix->options, times->size(), faster, separate, trt_db,
                                        plan_.blocks - 1, natives_, tuned);
  settle(faster ? route_of(mix->options) : std::vector<int>{}, !separate);
  return NativeTrial{.lines = std::move(lines), .verdict = std::move(recorded)};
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

std::optional<rife_verdict::Verdict> RifeFusedEngine::fixed_verdict(int major, int minor,
                                                                    double min_db) const {
  if (!((major == 8 && minor == 9) || major == 12)) return std::nullopt;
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
