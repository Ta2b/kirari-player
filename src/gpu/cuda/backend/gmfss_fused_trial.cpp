// L'essai au chargement du GMFSS natif pour la fusion (GmfssFusedEngine::try_native, docs/gmfss-natif.md) :
// le GridNet natif réglé au banc, puis des entrées de test passent par le moteur TensorRT de la fusion
// entière et par l'IFNet et le GridNet natif ; le choix des sommes de chaque morceau (les trois lignes, la
// queue) est celui de gmfss_trial.h. Les entrées : deux images lisses décalées de quelques pixels (l'IFNet y
// a du travail), leurs plans recopiés en tête des warped*_1, et des caractéristiques en ondes de l'ordre de
// celles de FeatureNet.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <format>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/cuda/backend/cuda_status.h"
#include "gpu/cuda/backend/fused_graphs.h"
#include "gpu/cuda/backend/fused_trial_refusal.h"
#include "gpu/cuda/backend/gmfss_fused_engine.h"
#include "gpu/cuda/backend/gmfss_mix.h"
#include "gpu/cuda/backend/gmfss_trial.h"

namespace kirari::gpu::cuda {
namespace {

// Les plans d'une entrée de test : images aux trois premiers plans des entrées half* et warped*_1, ondes
// au-delà (de pente et de phase propres au plan), l'instant à 0,5.
std::vector<__half> test_input(const Shape& shape, int input, float shift) {
  const auto c_count = static_cast<int>(shape.dims[1]);
  const auto h = static_cast<int>(shape.dims[2]);
  const auto w = static_cast<int>(shape.dims[3]);
  std::vector<__half> out(static_cast<std::size_t>(c_count) * static_cast<std::size_t>(h) *
                          static_cast<std::size_t>(w));
  std::size_t at = 0;
  for (int c = 0; c < c_count; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        float v = 0.5F;
        if (h > 1 && c < 3) {
          v = gmfss_trial::drawing(static_cast<float>(x), static_cast<float>(y), c, shift);
        } else if (h > 1) {
          const float k = 0.05F + 0.003F * static_cast<float>((c * 7 + input) % 17);
          v = 0.8F * std::sin(k * static_cast<float>(x) + 0.7F * static_cast<float>(c)) *
              std::cos(0.6F * k * static_cast<float>(y) - static_cast<float>(input));
        }
        out[at++] = __float2half(v);
      }
  return out;
}

std::size_t rgb_elements(const Tensor& out) {
  return static_cast<std::size_t>(3 * out.shape.dims[2] * out.shape.dims[3]);
}

std::expected<std::vector<__half>, Refusal> read_trial_output(const Tensor& out) {
  std::vector<__half> host(rgb_elements(out));
  if (auto ok = cuda_check(
          cudaMemcpy(host.data(), fused_address(out), host.size() * sizeof(__half), cudaMemcpyDeviceToHost),
          "GMFSS natif : copie de l'essai");
      !ok)
    return std::unexpected(std::move(ok.error()));
  return host;
}

template <class Switch>
std::expected<void, Refusal> verify_tail_speed(GmfssNativeNet& native, const Switch& use,
                                               std::string_view name, std::string_view quality,
                                               cudaStream_t stream, void* out,
                                               std::vector<std::string>& lines) {
  FusedGraphs graphs(2, "GMFSS natif, essai du PixelShuffle");
  auto timed = gmfss_trial::times(
      stream, 4,
      [&](std::size_t variant) {
        use((variant & 1U) != 0);
        const auto queue = [&] {
          return cuda_check(native.run_piece(stream, prepare::kGmfssQueuePiece, out),
                            "GMFSS natif : queue du GridNet");
        };
        return variant < 2 ? queue() : graphs.launch(stream, FusedGraphs::Key{variant}, queue);
      },
      gmfss_trial::kPieceRounds);
  const auto& captures = graphs.counters();
  const bool keep = timed && captures.captures == 2 && captures.replays >= 2 &&
                    captures.capture_failures == 0 && captures.launch_failures == 0 &&
                    gmfss_mix::beats((*timed)[0], (*timed)[1]) && gmfss_mix::beats((*timed)[2], (*timed)[3]);
  if (!timed) {
    // Une soumission partielle peut rester en vol quand la mesure renonce avant l'événement d'arrêt.
    timed =
        fused_trial::finish_outcome(std::move(timed), drain_trial(stream, "GMFSS natif : fin de la queue"));
    if (fused_trial::fatal(timed.error().code)) return std::unexpected(std::move(timed.error()));
  }
  use(keep);
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, "GMFSS natif : essai du PixelShuffle"));
  if (timed) {
    lines.push_back(std::format(
        "GMFSS natif, {} {} ({}) : {:.3f} à {:.3f} ms en direct, {:.3f} à {:.3f} ms sous graphe", name,
        keep ? "retenu" : "écarté", quality, (*timed)[0], (*timed)[1], (*timed)[2], (*timed)[3]));
  } else {
    lines.push_back(std::format("GMFSS natif, {} écarté : {}", name, timed.error().detail));
  }
  return {};
}

template <class Pass, class Full>
std::expected<void, Refusal> verify_folded_tail(GmfssNativeNet& native, const Pass& pass, const Full& full,
                                                const std::vector<__half>& reference, double min_db,
                                                cudaStream_t stream, void* out,
                                                std::vector<std::string>& lines) {
  const auto trt = full();
  if (!trt) {
    if (fused_trial::fatal(trt.error().code)) return std::unexpected(trt.error());
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "GMFSS natif : référence de la queue composée"));
    lines.push_back("GMFSS natif, queue composée écartée : " + trt.error().detail);
    return {};
  }
  const auto use = [&](bool on) { native.use_folded_tail(on); };
  use(true);
  const auto candidate = pass(0x7e);
  use(false);
  if (!candidate && fused_trial::fatal(candidate.error().code)) return std::unexpected(candidate.error());
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, "GMFSS natif : essai de la queue composée"));
  if (!candidate) {
    lines.push_back("GMFSS natif, queue composée écartée : " + candidate.error().detail);
    return {};
  }
  if (candidate->size() != reference.size()) {
    lines.emplace_back("GMFSS natif, queue composée écartée : taille RGB différente");
    return {};
  }
  const double db = gmfss_trial::output_db(reference, *candidate);
  const double trt_db = gmfss_trial::output_db(*trt, *candidate);
  // La comparaison avec le chemin natif borne également les écarts locaux, aux bords compris.
  float peak = 0.F;
  for (std::size_t i = 0; i < reference.size(); ++i)
    peak = std::max(peak, std::fabs(__half2float((*candidate)[i]) - __half2float(reference[i])));
  const auto quality =
      std::format("écart {:.2f} dB au natif et {:.2f} dB à TensorRT, pic {:.6f}", db, trt_db, peak);
  if (db >= 60. && trt_db >= min_db && peak <= 0.004F)
    return verify_tail_speed(native, use, "queue composée", quality, stream, out, lines);
  lines.push_back(std::format("GMFSS natif, queue composée écartée ({})", quality));
  return {};
}

bool allow_planar_ring() {
  const char* const planar_ring = std::getenv("KIRARI_AB_GMFSS_PLANAR_RING");  // env: banc
  return planar_ring == nullptr || std::string_view(planar_ring) != "0";
}

template <class Pass, class Full>
std::expected<void, Refusal> verify_grid_variants(GmfssNativeNet& native, const Pass& pass, const Full& full,
                                                  double min_db, cudaStream_t stream, void* out,
                                                  std::vector<std::string>& lines) {
  const auto reference = pass(0xff);
  if (!reference) {
    if (fused_trial::fatal(reference.error().code)) return std::unexpected(reference.error());
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "GMFSS natif : essai du GridNet"));
    lines.push_back("GMFSS natif, référence des variantes du GridNet indisponible : " +
                    reference.error().detail);
    return {};
  }
  const auto verify = [&](auto switch_on, std::string_view kept,
                          std::string_view refused) -> std::expected<bool, Refusal> {
    switch_on(true);
    const auto candidate = pass(0x7e);
    const auto bytes = reference->size() * sizeof(__half);
    if (candidate && candidate->size() == reference->size() &&
        std::memcmp(reference->data(), candidate->data(), bytes) == 0) {
      if (!kept.empty()) lines.emplace_back(kept);
      return true;
    }
    switch_on(false);
    if (!candidate && fused_trial::fatal(candidate.error().code)) return std::unexpected(candidate.error());
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "GMFSS natif : essai du GridNet"));
    lines.push_back(std::string(refused) + (candidate ? "sortie FP16 différente" : candidate.error().detail));
    return false;
  };
  if (native.join_ready()) {
    auto checked = verify([&](bool on) { native.use_join(on); },
                          "GMFSS natif, anneaux C64 avec addition retenus (FP16 identique)",
                          "GMFSS natif, anneaux C64 avec addition écartés : ");
    if (!checked) return std::unexpected(std::move(checked.error()));
  }
  if (native.planar_head_ready()) {
    auto checked = verify([&](bool on) { native.use_planar_head(on); },
                          "GMFSS natif, lecture de la tête en neuf plans retenue (FP16 identique)",
                          "GMFSS natif, lecture de la tête en neuf plans écartée : ");
    if (!checked) return std::unexpected(std::move(checked.error()));
    if (*checked && allow_planar_ring()) {
      lines.push_back(native.planar_ring_report());
      if (native.planar_ring_ready()) {
        auto ring = verify([&](bool on) { native.use_planar_ring(on); },
                           "GMFSS natif, anneau de la tête planaire retenu (FP16 identique)",
                           "GMFSS natif, anneau de la tête planaire écarté : ");
        if (!ring) return std::unexpected(std::move(ring.error()));
      }
    }
  }
  if (native.tail_ready()) {
    auto checked =
        verify([&](bool on) { native.use_tail(on); }, {}, "GMFSS natif, anneau du PixelShuffle écarté : ");
    if (!checked) return std::unexpected(std::move(checked.error()));
    if (*checked) {
      auto speed = verify_tail_speed(
          native, [&](bool on) { native.use_tail(on); }, "anneau du PixelShuffle", "FP16 identique", stream,
          out, lines);
      if (!speed) return speed;
    }
  }
  if (native.folded_tail_ready())
    return verify_folded_tail(native, pass, full, *reference, min_db, stream, out, lines);
  return {};
}

}  // namespace

std::expected<std::string, Refusal> GmfssFusedEngine::try_ifnet(
    const std::array<RifeNativePiece, 4>& pieces, cudaStream_t stream,
    const std::shared_ptr<SharedActivations>& shared, std::span<const Tensor> inputs, const Tensor& out,
    double min_db) {
  std::string error;
  native_ifnet_ = GmfssIfnetNative::create(pieces, height_, width_, stream, error);
  if (!native_ifnet_) {
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      return std::unexpected(lost_refusal(lost, "GMFSS natif : réglage de l'IFNet"));
    return "GMFSS natif, IFNet : " + error;
  }
  const auto down = 3U * static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_);
  const auto pass = [&](std::size_t v) { return enqueue_ifnet(stream, shared, inputs, v != 0); };
  const auto fetch = [&](const void* addr, std::size_t count) -> std::expected<std::vector<__half>, Refusal> {
    if (auto ok = drain_trial(stream, "GMFSS natif : essai IFNet"); !ok)
      return std::unexpected(std::move(ok.error()));
    std::vector<__half> host(count);
    if (auto ok = cuda_check(cudaMemcpy(host.data(), addr, count * sizeof(__half), cudaMemcpyDeviceToHost),
                             "GMFSS natif : copie IFNet");
        !ok)
      return std::unexpected(std::move(ok.error()));
    return host;
  };
  if (auto ok = pass(0); !ok) return std::unexpected(std::move(ok.error()));
  auto reference = fetch(rife_, down);
  if (!reference) return std::unexpected(std::move(reference.error()));
  if (auto ok = pass(1); !ok) return std::unexpected(std::move(ok.error()));
  auto candidate = fetch(rife_, down);
  if (!candidate) return std::unexpected(std::move(candidate.error()));
  const double db = gmfss_trial::output_db(*reference, *candidate);
  const auto ms = gmfss_trial::times(stream, 2, pass);
  if (!ms) return std::unexpected(ms.error());

  double fusion_db = db;
  if (db >= min_db) {
    const Tensor outputs[]{out};
    if (auto ok = full_->enqueue(stream, shared, inputs, outputs); !ok)
      return std::unexpected(std::move(ok.error()));
    auto full = fetch(fused_address(out), 4 * down);
    if (!full) return std::unexpected(std::move(full.error()));
    if (auto ok = enqueue_native(stream, shared, inputs, out); !ok)
      return std::unexpected(std::move(ok.error()));
    auto fused = fetch(fused_address(out), 4 * down);
    if (!fused) return std::unexpected(std::move(fused.error()));
    fusion_db = gmfss_trial::output_db(*full, *fused);
  }
  const bool keep = db >= min_db && fusion_db >= min_db && gmfss_mix::beats((*ms)[0], (*ms)[1]);
  if (!keep) native_ifnet_.reset();
  return std::format(
      "GMFSS natif, IFNet {} sur {}×{} : {:.2f} dB seul, {:.2f} dB en fusion "
      "(seuil {:.0f} dB) ; TensorRT {:.3f} ms, CUDA {:.3f} ms",
      keep ? "retenu" : "écarté", width_, height_, db, fusion_db, min_db, (*ms)[0], (*ms)[1]);
}

std::expected<std::vector<std::string>, Refusal> GmfssFusedEngine::try_native(
    const prepare::GmfssGrid& grid, const std::shared_ptr<SharedActivations>& shared, double min_db,
    const std::array<RifeNativePiece, 4>* ifnet, bool direct_splats, const std::filesystem::path& hint_path) {
  gmfss_trial::Scratch scratch;
  const auto upload = [&](const std::vector<__half>& host) -> std::expected<Tensor, Refusal> {
    void* device = nullptr;
    if (auto ok = cuda_check(cudaMalloc(&device, host.size() * 2), "GMFSS natif : essai"); !ok)
      return std::unexpected(std::move(ok.error()));
    scratch.buffers.push_back(device);
    if (auto ok = cuda_check(cudaMemcpy(device, host.data(), host.size() * 2, cudaMemcpyHostToDevice),
                             "GMFSS natif : essai");
        !ok)
      return std::unexpected(std::move(ok.error()));
    return Tensor{.type = TensorType::F16, .shape = {}, .handle = reinterpret_cast<std::uintptr_t>(device)};
  };
  std::vector<Tensor> inputs(input_names().size());
  for (std::size_t i = 0; i < kInputs; ++i) {
    const Shape shape = full_->input_shape(at_[i]);
    // B (half1, warped1_*) est A décalée de 4 pixels.
    const float shift = i == kHalf1 || i >= kW11 ? 4.F : 0.F;
    auto made = upload(test_input(shape, static_cast<int>(i), shift));
    if (!made) return std::unexpected(std::move(made.error()));
    made->shape = shape;
    inputs[at_[i]] = *made;
  }
  const Shape out_shape = full_->output_shape(0);
  const auto elements = static_cast<std::size_t>(3 * out_shape.dims[2] * out_shape.dims[3]);
  auto out = upload(std::vector<__half>(elements));
  if (!out) return std::unexpected(std::move(out.error()));
  out->shape = out_shape;
  if (auto ok =
          cuda_check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking), "cudaStreamCreate");
      !ok)
    return std::unexpected(std::move(ok.error()));
  // Le travail en vol sur les voies finit avant : l'essai écrit dans la zone partagée (comme load).
  if (auto ok = drain_trial_device("GMFSS natif : fin des voies avant essai"); !ok)
    return std::unexpected(std::move(ok.error()));
  // Quoi qu'il arrive, l'essai laisse la fusion à TensorRT ou au natif retenu.
  native_.reset();
  native_ifnet_.reset();
  native_on_ = false;
  const auto started = std::chrono::steady_clock::now();
  std::string error;
  const char* packed = std::getenv("KIRARI_AB_GMFSS_PACKED_SPLATS");  // env: banc
  const std::string_view layout = packed != nullptr ? packed : "";
  features_c8_ = direct_splats || layout == "2";
  direct_splats_ = features_c8_ || layout == "1";
  const auto shapes = gmfss_trial::read_conv_hints(hint_path);
  std::unique_ptr<GmfssNativeNet> net =
      GmfssNativeNet::create(grid, height_, width_, scratch.stream, error, features_c8_, true, shapes);
  if (!net) {
    Refusal reason{RefusalCode::FormatUnsupported, "GMFSS natif : " + error};
    if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
      reason = lost_refusal(lost, "GMFSS natif : réglage de la fusion");
    auto drained = drain_trial(scratch.stream, "GMFSS natif : fin du réglage de la fusion");
    if (!drained) reason = fused_trial::merge(std::move(reason), std::move(drained.error()));
    gmfss_trial::discard_failed_conv_hints(hint_path, !shapes.empty(), drained.has_value(), reason);
    return std::unexpected(std::move(reason));
  }
  const double tuning = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  const Tensor outputs[]{*out};
  native_ = std::move(net);
  gmfss_trial::Unit unit{
      .name = "fusion",
      .width = 2 * width_,
      .height = 2 * height_,
      .parts = native_.get(),
      .stream = scratch.stream,
      .outputs = 1,
      .pass =
          [&](bool native) {
            native_on_ = native;
            auto ok = enqueue(scratch.stream, shared, inputs, outputs);
            native_on_ = false;
            return ok;
          },
      .piece =
          [&](int piece) { return cuda_check(native_->run_piece(scratch.stream, piece), "GMFSS natif"); },
      .fetch = [&](std::size_t) { return read_trial_output(*out); }};
  auto outcome = gmfss_trial::try_mix(unit, min_db, tuning, hint_path);
  auto drained = drain_trial(scratch.stream, "GMFSS natif : fin de l'essai de la fusion");
  if (drained) {
    full_->forget_trial_graphs();
    ifnet_->forget_trial_graphs();
  }
  const bool drain_clean = drained.has_value();
  outcome = fused_trial::finish_outcome(std::move(outcome), std::move(drained));
  if (outcome)
    gmfss_trial::finish_conv_hints(hint_path, native_->tuning(), *outcome);
  else
    gmfss_trial::discard_failed_conv_hints(hint_path, !shapes.empty(), drain_clean, outcome.error());
  if (!outcome && fused_trial::fatal(outcome.error().code))
    return std::unexpected(std::move(outcome.error()));
  if (!outcome || !outcome->keep) native_.reset();
  native_on_ = native_ != nullptr;
  if (!outcome) return std::unexpected(std::move(outcome.error()));
  if (auto checked = try_native_variants(ifnet, scratch.stream, shared, inputs, *out, min_db, outcome->lines);
      !checked)
    return std::unexpected(std::move(checked.error()));
  return std::move(outcome->lines);
}

std::expected<void, Refusal> GmfssFusedEngine::try_native_variants(
    const std::array<RifeNativePiece, 4>* ifnet, cudaStream_t stream,
    const std::shared_ptr<SharedActivations>& shared, std::span<const Tensor> inputs, const Tensor& out,
    double min_db, std::vector<std::string>& lines) {
  if (native_on_ && ifnet != nullptr) {
    auto tested = try_ifnet(*ifnet, stream, shared, inputs, out, min_db);
    auto ifnet_drained = drain_trial(stream, "GMFSS natif : fin de l'essai IFNet");
    if (ifnet_drained) {
      full_->forget_trial_graphs();
      ifnet_->forget_trial_graphs();
    }
    tested = fused_trial::finish_outcome(std::move(tested), std::move(ifnet_drained));
    if (tested) {
      lines.push_back(std::move(*tested));
    } else {
      if (fused_trial::fatal(tested.error().code)) return std::unexpected(std::move(tested.error()));
      native_ifnet_.reset();
      lines.push_back("GMFSS natif, IFNet : " + tested.error().detail);
    }
  }
  if (native_on_) {
    auto checked = try_grid_variants(stream, shared, inputs, out, min_db, lines);
    auto grid_drained = drain_trial(stream, "GMFSS natif : fin de l'essai du GridNet");
    if (grid_drained) {
      full_->forget_trial_graphs();
      ifnet_->forget_trial_graphs();
    }
    checked = fused_trial::finish_outcome(std::move(checked), std::move(grid_drained));
    if (!checked) {
      if (!fused_trial::fatal(checked.error().code)) {
        native_ifnet_.reset();
        native_.reset();
        native_on_ = false;
      }
      return std::unexpected(std::move(checked.error()));
    }
  }
  return {};
}

std::expected<void, Refusal> GmfssFusedEngine::try_grid_variants(
    cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, std::span<const Tensor> inputs,
    const Tensor& out, double min_db, std::vector<std::string>& lines) {
  if (!native_->join_ready() && !native_->planar_head_ready() && !native_->tail_ready() &&
      !native_->folded_tail_ready())
    return {};
  const auto bytes = rgb_elements(out) * sizeof(__half);
  const auto pass = [&](int marker) -> std::expected<std::vector<__half>, Refusal> {
    if (auto ok = cuda_check(cudaMemsetAsync(fused_address(out), marker, bytes, stream),
                             "GMFSS natif : préparation de la sortie du GridNet");
        !ok)
      return std::unexpected(std::move(ok.error()));
    auto launched = enqueue_native(stream, shared, inputs, out);
    launched = fused_trial::finish_outcome(std::move(launched),
                                           drain_trial(stream, "GMFSS natif : essai du GridNet"));
    if (!launched) return std::unexpected(std::move(launched.error()));
    return read_trial_output(out);
  };
  const auto full = [&]() -> std::expected<std::vector<__half>, Refusal> {
    const bool was_native = native_on_;
    native_on_ = false;
    auto launched = enqueue(stream, shared, inputs, std::span(&out, 1));
    native_on_ = was_native;
    launched = fused_trial::finish_outcome(std::move(launched),
                                           drain_trial(stream, "GMFSS natif : référence de la queue"));
    if (!launched) return std::unexpected(std::move(launched.error()));
    return read_trial_output(out);
  };
  return verify_grid_variants(*native_, pass, full, min_db, stream, fused_address(out), lines);
}

}  // namespace kirari::gpu::cuda
