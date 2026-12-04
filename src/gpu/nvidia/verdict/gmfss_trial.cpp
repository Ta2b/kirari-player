// Le choix commun des essais au chargement du GMFSS natif (gmfss_trial.h, docs/moteurs.md) : sans chrono
// (ADR 0017 §10.4). Le mélange gardé, sinon celui fixé de l'architecture, passe une fois contre TensorRT ;
// chaque sortie de l'unité (l'image de la fusion ; les caractéristiques, les mouvements de la paire) est
// jugée à part, l'écart rapporté à son étendue (au moins 1), les valeurs non finies refusées. S'il ne tient
// pas, TensorRT garde l'unité.
#include "gpu/nvidia/verdict/gmfss_trial.h"

#include <NvInferRuntime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/file_sync.h"
#include "core/utf8_path.h"
#include "gpu/nvidia/nets/gmfss/mix.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda::gmfss_trial {
namespace {

using Planes = std::vector<std::vector<__half>>;

// Trois passes (directe, capture du graphe de TensorRT, rejeu) ; la sortie relue est celle de la dernière.
std::expected<void, Refusal> settled(const Unit& u, bool native) {
  for (int i = 0; i < 3; ++i) {
    auto queued = u.pass(native);
    auto checked =
        fused_trial::finish_outcome(std::move(queued), drain_trial(u.stream, "GMFSS natif : fin de l'essai"));
    if (!checked) return checked;
  }
  return {};
}

std::expected<Planes, Refusal> fetch_all(const Unit& u) {
  Planes out;
  for (std::size_t i = 0; i < u.outputs; ++i) {
    auto got = u.fetch(i);
    if (!got) return std::unexpected(std::move(got.error()));
    out.push_back(std::move(*got));
  }
  return out;
}

double peak_of(const std::vector<__half>& values) {
  double peak = 1.0;
  for (const __half v : values)
    if (const double a = std::abs(static_cast<double>(__half2float(v))); std::isfinite(a))
      peak = std::max(peak, a);
  return peak;
}

// L'erreur quadratique moyenne de got contre want ; infinie sur une valeur non finie d'un côté ou de l'autre.
double mse_of(const std::vector<__half>& want, const std::vector<__half>& got) {
  double sum = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double a = __half2float(want[i]);
    const double b = __half2float(got[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<double>::infinity();
    sum += (b - a) * (b - a);
  }
  return sum / static_cast<double>(std::max<std::size_t>(want.size(), 1));
}

std::string tuning_line(const Unit& u, double seconds) {
  const GmfssTuning& t = u.parts->tuning();
  return std::format(
      "GMFSS natif, {} : {} convolutions réglées au banc pour les sommes f16, mixtes et f32 en {:.2f} s ({} "
      "formes mesurées, {} écartées ; {} sans choix ; {} convolutions reprises d'une jumelle ; {} formes "
      "reprises du cache)",
      u.name, t.layers, seconds, t.measured, t.rejected, t.single, t.reused, t.restored);
}

std::vector<std::string> piece_names(const GmfssNativeParts& parts) {
  std::vector<std::string> names(static_cast<std::size_t>(parts.pieces()));
  for (std::size_t p = 0; p < names.size(); ++p) names[p] = parts.piece_name(static_cast<int>(p));
  return names;
}

// Le mélange fixé (ADR 0017 §10.4), le même pour toutes les architectures : mesuré sur RTX 4070 Ti (Ada),
// déduit ailleurs (docs/moteurs.md). Tout en f16, sauf la tête de la fusion en f32 (68,5 dB contre 63,2 face
// au natif f32, au même temps). La porte de justesse du chargement décide seule.
std::vector<int> fixed_options(std::string_view unit, const std::vector<bool>& heads) {
  std::vector<int> options;
  options.reserve(heads.size());
  for (const bool head : heads)
    options.push_back(head && unit == "fusion" ? gmfss_mix::kHeadF32 : gmfss_mix::kF16);
  return options;
}

std::filesystem::path conv_hint_path(std::filesystem::path mix_path) {
  if (!mix_path.empty()) mix_path.replace_extension(".formes");
  return mix_path;
}

}  // namespace

std::vector<GmfssConvTuned> read_conv_hints(const std::filesystem::path& hint_path) {
  if (hint_path.empty()) return {};
  std::ifstream file(conv_hint_path(hint_path), std::ios::binary);
  std::string text(std::size_t{64} * 1024, '\0');
  file.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!file.eof() || file.bad()) return {};
  text.resize(static_cast<std::size_t>(file.gcount()));
  auto shapes = gmfss_mix::parse_conv_hints(text);
  return shapes ? std::move(*shapes) : std::vector<GmfssConvTuned>{};
}

void discard_failed_conv_hints(const std::filesystem::path& hint_path, bool had_hint, bool drain_clean,
                               Refusal& reason) {
  if (hint_path.empty() || !fused_trial::may_discard_hint(reason.code, drain_clean, had_hint)) return;
  const auto saved = core::write_text_atomically(conv_hint_path(hint_path), "");
  reason.detail += saved ? "; formes ignorées au prochain chargement"
                         : "; formes non invalidées : " + saved.error().detail;
}

void finish_conv_hints(const std::filesystem::path& path, const GmfssTuning& tuning, Outcome& out) {
  if (path.empty()) return;
  if (out.keep && !tuning.chosen.empty()) {
    const auto saved =
        core::write_text_atomically(conv_hint_path(path), gmfss_mix::conv_hints_text(tuning.chosen));
    if (!saved)
      out.lines.push_back("GMFSS natif : formes non gardées, le réglage se refera : " + saved.error().detail);
  } else if (!out.keep && tuning.restored != 0) {
    // Un mélange qui ne tient plus le seuil ou ne bat plus TensorRT ne doit pas figer ses anciennes formes.
    const auto saved = core::write_text_atomically(conv_hint_path(path), "");
    if (!saved) out.lines.push_back("GMFSS natif : formes non invalidées : " + saved.error().detail);
  }
}

double output_db(const std::vector<__half>& reference, const std::vector<__half>& candidate) {
  if (reference.empty() || reference.size() != candidate.size())
    return -std::numeric_limits<double>::infinity();
  const double mse = mse_of(reference, candidate);
  if (!std::isfinite(mse)) return -std::numeric_limits<double>::infinity();
  const double peak = peak_of(reference);
  return mse == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak / mse);
}

std::filesystem::path mix_hint_path(const std::filesystem::path& cache, const cudaDeviceProp& device,
                                    int driver, int runtime, std::string_view artifact,
                                    const std::filesystem::path& manifest, std::span<const std::string> plans,
                                    std::string_view route, double min_db) {
  // Un banc à réglage forcé doit mesurer sa propre recherche, pas celle d'un autre trajet.
  if (std::getenv("KIRARI_AB_GMFLOW_ATTN_PADDING") != nullptr ||         // env: banc
      std::getenv("KIRARI_AB_GMFLOW_ATTN_STRICT_QUARTER") != nullptr ||  // env: banc
      std::getenv("KIRARI_AB_GMFLOW_GLOBAL_PREFETCH") != nullptr ||      // env: banc
      std::getenv("KIRARI_AB_GMFLOW_MLP_COMPACT96") != nullptr ||        // env: banc
      std::getenv("KIRARI_AB_GMFLOW_MLP_PAIRS") != nullptr ||            // env: banc
      std::getenv("KIRARI_AB_GMFLOW_MLP_STRICT64") != nullptr ||         // env: banc
      std::getenv("KIRARI_AB_GMFSS_FEATURE_WIDTH") != nullptr ||         // env: banc
      std::getenv("KIRARI_AB_GMFSS_FOLDED_TAIL") != nullptr ||           // env: banc
      std::getenv("KIRARI_AB_GMFSS_GRID_RING") != nullptr ||             // env: banc
      std::getenv("KIRARI_AB_GMFSS_GRID_TAIL") != nullptr ||             // env: banc
      std::getenv("KIRARI_AB_GMFSS_JOIN_PHASES") != nullptr ||           // env: banc
      std::getenv("KIRARI_AB_GMFSS_PACKED_SPLATS") != nullptr ||         // env: banc
      std::getenv("KIRARI_AB_GMFSS_PLANAR_RING") != nullptr ||           // env: banc
      std::getenv("KIRARI_AB_GMFSS_SPLAT_CROP") != nullptr ||            // env: banc
      std::getenv("KIRARI_AB_GMFSS_UP192_GROUPED") != nullptr)           // env: banc
    return {};
  const auto manifest_sha = prepare::sha256_file_known(manifest);
  if (!manifest_sha || plans.empty()) return {};
  std::string uuid;
  for (const char byte : device.uuid.bytes) uuid += std::format("{:02x}", static_cast<std::uint8_t>(byte));
  std::string identity = std::format("GMFSS mix 1|{}|sm{}.{}|{}|{}|{}|{}|{}|{}|{}|{}|{:.17g}|{}|{}",
                                     device.name, device.major, device.minor, uuid, driver, runtime,
                                     getInferLibVersion(), getInferLibBuildVersion(), artifact, *manifest_sha,
                                     route, min_db, KIRARI_GMFSS_NATIVE_SOURCES, KIRARI_GMFSS_NATIVE_CONFIG);
  for (const auto& plan : plans) {
    const auto sha = prepare::sha256_file_known(cache / core::path_from_utf8(plan));
    if (!sha) return {};
    identity += '|' + *sha;
  }
  return cache / ("gmfss-mix-" + prepare::sha256_hex(identity) + ".verdict");
}

// --- Mélange fixé ---

std::expected<Outcome, Refusal> try_mix(const Unit& u, double min_db, double tuning,
                                        const std::filesystem::path& /*hint_path*/) {
  const auto started = std::chrono::steady_clock::now();
  GmfssNativeParts& parts = *u.parts;
  const auto pieces = static_cast<std::size_t>(parts.pieces());
  Outcome out;
  out.lines.push_back(tuning_line(u, tuning));
  for (const std::string& note : parts.tuning().notes)
    out.lines.push_back(std::format("GMFSS natif, {}, réglage : {}", u.name, note));
  if (auto ok = settled(u, false); !ok) return std::unexpected(std::move(ok.error()));
  auto reference = fetch_all(u);
  if (!reference) return std::unexpected(std::move(reference.error()));
  std::vector<bool> heads(pieces);
  for (std::size_t p = 0; p < pieces; ++p) heads[p] = parts.has_head(static_cast<int>(p));
  const std::vector<int> options = fixed_options(u.name, heads);
  parts.use(gmfss_mix::precisions(options));
  if (auto ok = settled(u, true); !ok) return std::unexpected(std::move(ok.error()));
  double db = 200.0;
  for (std::size_t i = 0; i < u.outputs; ++i) {
    auto got = u.fetch(i);
    if (!got) return std::unexpected(std::move(got.error()));
    db = std::min(db, output_db((*reference)[i], *got));
  }
  out.keep = db >= min_db;
  if (out.keep) parts.trim();
  out.lines.push_back(std::format(
      "GMFSS natif {} pour la {} ({}×{}) : mélange fixé {}, {:.1f} dB contre TensorRT, seuil {:.0f} dB ; "
      "sans chrono ; réglage {:.1f} s, contrôle {:.1f} s",
      out.keep ? "retenu" : "écarté, TensorRT la garde", u.name, u.width, u.height,
      gmfss_mix::mix_name(piece_names(parts), options), db, min_db, tuning,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()));
  return out;
}

}  // namespace kirari::gpu::cuda::gmfss_trial
