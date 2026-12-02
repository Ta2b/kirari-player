// Le choix commun des essais au chargement du GMFSS natif (gmfss_trial.h, docs/moteurs.md, « Essai par
// morceaux ») : une passe TensorRT (la référence), une passe native f32 partout (la base), le temps seul de
// chaque option de chaque morceau, puis le mélange de verdict/mix.h, dont l'effet de chaque option est mesuré
// contre la base sur l'unité entière. Les crans f16 et mixtes de tout le réseau, les variantes de l'ancien
// essai, sont mesurés tels quels : le mélange retenu fait au moins aussi bien qu'elles. Chaque sortie de
// l'unité (l'image de la fusion ; les caractéristiques, les mouvements de la paire) est jugée à part, l'écart
// rapporté à son étendue (au moins 1).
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
#include "gpu/nvidia/verdict/fixed_choice.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"
#include "gpu/nvidia/verdict/mix.h"
#include "prepare/sha256.h"

namespace kirari::gpu::cuda::gmfss_trial {
namespace {

using Planes = std::vector<std::vector<__half>>;
using native_mix::Options;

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

// Une passe native aux sommes posées, ses sorties contre TensorRT et contre la base.
std::expected<native_mix::Eval, Refusal> evaluate(const Unit& u, const Planes& reference,
                                                  const Planes& base) {
  if (auto ok = settled(u, true); !ok) return std::unexpected(std::move(ok.error()));
  native_mix::Eval eval;
  for (std::size_t i = 0; i < u.outputs; ++i) {
    auto got = u.fetch(i);
    if (!got) return std::unexpected(std::move(got.error()));
    eval.want.push_back(mse_of(reference[i], *got));
    eval.base.push_back(mse_of(base[i], *got));
  }
  return eval;
}

// Le temps seul de chaque option de chaque morceau (cands), les autres morceaux au f32 ; une option hors de
// cands : l'infini.
std::expected<native_mix::Grid, Refusal> piece_times(const Unit& u,
                                                     const std::vector<std::vector<int>>& cands) {
  std::vector<std::pair<std::size_t, int>> variants;
  for (std::size_t p = 0; p < cands.size(); ++p)
    for (const int o : cands[p]) variants.emplace_back(p, o);
  std::vector<RifeNativePrecision> precisions(cands.size(), gmfss_mix::kLadder[gmfss_mix::kF32]);
  const auto pass = [&](std::size_t v) {
    const auto [p, o] = variants[v];
    std::ranges::fill(precisions, gmfss_mix::kLadder[gmfss_mix::kF32]);
    precisions[p] = gmfss_mix::kLadder[static_cast<std::size_t>(o)];
    u.parts->use(precisions);
    return u.piece(static_cast<int>(p));
  };
  auto ms = times(u.stream, variants.size(), pass, kPieceRounds);
  if (!ms) return std::unexpected(std::move(ms.error()));
  native_mix::Grid grid(
      cands.size(), std::vector<double>(gmfss_mix::kLadder.size(), std::numeric_limits<double>::infinity()));
  for (std::size_t v = 0; v < variants.size(); ++v)
    grid[variants[v].first][static_cast<std::size_t>(variants[v].second)] = (*ms)[v];
  return grid;
}

std::string tuning_line(const Unit& u, double seconds) {
  const GmfssTuning& t = u.parts->tuning();
  return std::format(
      "GMFSS natif, {} : {} convolutions réglées au banc pour les sommes f16, mixtes et f32 en {:.2f} s ({} "
      "formes mesurées, {} écartées ; {} sans choix ; {} convolutions reprises d'une jumelle ; {} formes "
      "reprises du cache)",
      u.name, t.layers, seconds, t.measured, t.rejected, t.single, t.reused, t.restored);
}

// Une ligne par morceau : le temps seul de chaque option et son effet sur l'unité contre la base.
std::vector<std::string> piece_lines(const Unit& u, const native_mix::Problem& problem,
                                     const native_mix::Mix& mix) {
  std::vector<std::string> lines;
  for (std::size_t p = 0; p < problem.cands.size(); ++p) {
    std::string line =
        std::format("GMFSS natif, {}, {} seul :", u.name, u.parts->piece_name(static_cast<int>(p)));
    for (const int o : problem.cands[p]) {
      const auto at = static_cast<std::size_t>(o);
      line += std::format("{} {} {:.3f} ms", o == problem.cands[p].front() ? "" : " ;",
                          gmfss_mix::kLadderNames[at], problem.times[p][at]);
      line +=
          o == problem.base[p] ? std::string(" (base)") : std::format(" ({:.1f} dB)", mix.effect_db[p][at]);
    }
    lines.push_back(std::move(line));
  }
  return lines;
}

std::vector<std::string> piece_names(const GmfssNativeParts& parts) {
  std::vector<std::string> names(static_cast<std::size_t>(parts.pieces()));
  for (std::size_t p = 0; p < names.size(); ++p) names[p] = parts.piece_name(static_cast<int>(p));
  return names;
}

// Le mélange fixé d'Ada et des RTX 50 (mesuré sur RTX 4070 Ti, docs/moteurs.md) : tout en f16,
// sauf la tête de la fusion en f32 (68,5 dB contre 63,2 face au natif f32, au même temps). La porte de
// justesse seule (db au plancher) : la mesure du chargement décide, comme pour un verdict gardé.
std::optional<gmfss_mix::Hint> fixed_hint(std::string_view unit, const std::vector<bool>& heads) {
  int device = 0;
  int major = 0;
  int minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
    return std::nullopt;
  if (!((major == 8 && minor == 9) || major == 12)) return std::nullopt;
  gmfss_mix::Hint hint;
  for (const bool head : heads)
    hint.options.push_back(head && unit == "fusion" ? gmfss_mix::kHeadF32 : gmfss_mix::kF16);
  return hint;
}

std::optional<gmfss_mix::Hint> read_hint(const std::filesystem::path& path, const std::vector<bool>& heads) {
  if (path.empty()) return std::nullopt;
  std::ifstream file(path, std::ios::binary);
  std::array<char, 1024> text{};
  file.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!file.eof() || file.bad()) return std::nullopt;
  return gmfss_mix::parse_hint(std::string_view(text.data(), static_cast<std::size_t>(file.gcount())), heads);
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
  return native_mix::worst_db({peak_of(reference)}, {mse_of(reference, candidate)});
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

// --- Mélange gardé ou fixé ---

// Un mélange à contrôler (verdict gardé, ou fixé par l'architecture) : retenu, le verdict est gardé.
struct HintCheck {
  gmfss_mix::Hint hint;
  bool fixed = false;
  double min_db = 0.0;
  std::filesystem::path path;
  std::chrono::steady_clock::time_point started;
};

// Le contrôle du mélange c : vrai s'il est retenu (out le dit), faux s'il faut l'essai complet.
std::expected<bool, Refusal> try_hint(const Unit& u, const HintCheck& c, const Planes& reference,
                                      Outcome& out) {
  GmfssNativeParts& parts = *u.parts;
  parts.use(gmfss_mix::precisions(c.hint.options));
  if (auto ok = settled(u, true); !ok) return std::unexpected(std::move(ok.error()));
  double db = 200.0;
  for (std::size_t i = 0; i < u.outputs; ++i) {
    auto got = u.fetch(i);
    if (!got) return std::unexpected(std::move(got.error()));
    db = std::min(db, output_db(reference[i], *got));
  }
  if (gmfss_mix::hint_quality_holds(c.hint, c.min_db, db)) {
    // Sur une architecture fixée (fixed_choice.h), le mélange ne se rechronomètre pas : NaN dans le journal.
    const bool timed = !native_choice_fixed();
    std::vector<double> pass_ms{std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::quiet_NaN()};
    if (timed) {
      auto measured = times(u.stream, 2, [&](std::size_t v) { return u.pass(v == 1); });
      if (!measured) return std::unexpected(std::move(measured.error()));
      pass_ms = std::move(*measured);
    }
    if (!timed || gmfss_mix::hint_holds(c.hint, c.min_db, db, pass_ms[0], pass_ms[1])) {
      parts.trim();
      out.keep = true;
      if (c.fixed && !c.path.empty()) {
        if (auto saved = core::write_text_atomically(c.path, gmfss_mix::hint_text({c.hint.options, db}));
            !saved)
          out.lines.push_back("GMFSS natif : mélange fixé non gardé : " + saved.error().detail);
      }
      const std::string speed =
          timed ? std::format("TensorRT {:.2f} ms, natif {:.2f} ms", pass_ms[0], pass_ms[1])
                : std::string("sans chrono");
      out.lines.push_back(std::format(
          "GMFSS natif retenu pour la {} : mélange {} ({} ; {:.1f} dB, précédemment {:.1f} ; {} ; contrôle "
          "{:.2f} s)",
          u.name, c.fixed ? "fixé de l'architecture" : "repris du verdict",
          gmfss_mix::mix_name(piece_names(parts), c.hint.options), db, c.hint.db, speed,
          std::chrono::duration<double>(std::chrono::steady_clock::now() - c.started).count()));
      return true;
    }
  }
  out.lines.push_back(std::format("GMFSS natif, {} : {} non confirmé ({:.1f} dB), nouvel essai complet",
                                  u.name, c.fixed ? "mélange fixé" : "verdict", db));
  return false;
}

std::expected<Outcome, Refusal> try_mix(const Unit& u, double min_db, double tuning,
                                        const std::filesystem::path& hint_path) {
  const auto started = std::chrono::steady_clock::now();
  GmfssNativeParts& parts = *u.parts;
  const auto pieces = static_cast<std::size_t>(parts.pieces());
  Outcome out;
  out.lines.push_back(tuning_line(u, tuning));
  for (const std::string& note : parts.tuning().notes)
    out.lines.push_back(std::format("GMFSS natif, {}, réglage : {}", u.name, note));
  const auto give_up = [&](std::string why) {
    out.lines.push_back(
        std::format("GMFSS natif écarté, TensorRT garde la {} ({}×{} : {})", u.name, u.width, u.height, why));
    return out;
  };
  if (auto ok = settled(u, false); !ok) return std::unexpected(std::move(ok.error()));
  auto reference = fetch_all(u);
  if (!reference) return std::unexpected(std::move(reference.error()));
  std::vector<bool> heads(pieces);
  for (std::size_t p = 0; p < pieces; ++p) heads[p] = parts.has_head(static_cast<int>(p));
  // Sans verdict gardé, Ada et RTX 50 prennent le mélange fixé de l'architecture (fixed_hint) au lieu de
  // l'essai minuté : même contrôle (justesse, puis natif plus rapide que TensorRT), gardé ensuite.
  std::optional<gmfss_mix::Hint> hint = read_hint(hint_path, heads);
  const bool fixed = !hint && (hint = fixed_hint(u.name, heads)).has_value();
  if (hint) {
    auto kept =
        try_hint(u, {.hint = *hint, .fixed = fixed, .min_db = min_db, .path = hint_path, .started = started},
                 *reference, out);
    if (!kept) return std::unexpected(std::move(kept.error()));
    if (*kept) return out;
  }
  parts.use(gmfss_mix::precisions(gmfss_mix::uniform(pieces, gmfss_mix::kF32)));
  if (auto ok = settled(u, true); !ok) return std::unexpected(std::move(ok.error()));
  auto base = fetch_all(u);
  if (!base) return std::unexpected(std::move(base.error()));
  std::vector<double> peak, floor, base_peak;
  for (std::size_t i = 0; i < u.outputs; ++i) {
    peak.push_back(peak_of((*reference)[i]));
    base_peak.push_back(peak_of((*base)[i]));
    floor.push_back(mse_of((*reference)[i], (*base)[i]));
  }
  if (!std::ranges::all_of(floor, [](double m) { return std::isfinite(m); }))
    return give_up("valeur non finie, de TensorRT ou du natif f32");
  auto times_of = piece_times(u, gmfss_mix::candidates(heads));
  if (!times_of) return std::unexpected(std::move(times_of.error()));
  const native_mix::Problem problem = gmfss_mix::problem(std::move(*times_of), heads, peak, floor, min_db);
  auto mix = native_mix::choose(problem, [&](const Options& o) {
    parts.use(gmfss_mix::precisions(o));
    return evaluate(u, *reference, *base);
  });
  if (!mix) return std::unexpected(std::move(mix.error()));
  std::ranges::move(piece_lines(u, problem, *mix), std::back_inserter(out.lines));
  out.lines.push_back(std::format(
      "GMFSS natif, {}, tout le réseau contre TensorRT : f32 {:.1f} dB, f16 {:.1f} dB, mixtes {:.1f} dB",
      u.name, native_mix::worst_db(peak, floor), mix->seed_db.at(0), mix->seed_db.at(1)));
  if (!mix->held) return give_up(std::format("aucun mélange ne tient {:.0f} dB", min_db));
  parts.use(gmfss_mix::precisions(mix->options));
  auto pass_ms = times(u.stream, 2, [&](std::size_t v) { return u.pass(v == 1); });
  if (!pass_ms) return std::unexpected(std::move(pass_ms.error()));
  out.keep = gmfss_mix::beats((*pass_ms)[0], (*pass_ms)[1]);
  out.lines.push_back(std::format(
      "{} ({}×{}, {} ; contre TensorRT {:.1f} dB (prévus {:.1f}), seuil {:.0f} dB ; contre le natif f32 : "
      "mélange {:.1f} dB, TensorRT {:.1f} dB ; une passe : TensorRT {:.2f} ms, mélange {:.2f} ms ; zone {} "
      "Mio ; "
      "réglage {:.1f} s, essai {:.1f} s)",
      out.keep ? std::format("GMFSS natif retenu pour la {}", u.name)
               : std::format("GMFSS natif écarté, TensorRT plus rapide pour la {}", u.name),
      u.width, u.height, gmfss_mix::mix_name(piece_names(parts), mix->options), mix->db, mix->predicted,
      min_db, native_mix::worst_db(base_peak, mix->base_mse), native_mix::worst_db(base_peak, floor),
      (*pass_ms)[0], (*pass_ms)[1], parts.workspace_bytes() >> 20, tuning,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()));
  if (out.keep) {
    parts.trim();
    if (!hint_path.empty()) {
      const auto saved =
          core::write_text_atomically(hint_path, gmfss_mix::hint_text({mix->options, mix->db}));
      if (!saved)
        out.lines.push_back("GMFSS natif : verdict non gardé, l'essai se refera : " + saved.error().detail);
    }
  }
  return out;
}

}  // namespace kirari::gpu::cuda::gmfss_trial
