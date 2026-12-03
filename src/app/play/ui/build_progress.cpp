// Barre de construction d'un moteur TensorRT (build_progress.h) : étapes traduites, journaux de
// construction du cache, durée attendue mise à l'échelle des pixels.
#include "app/play/ui/build_progress.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/charconv.h"
#include "core/dir_entries.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Étapes traduites ---

std::string build_stage_text(std::string_view stage) {
  // Un littéral par étape : le test des traductions les voit (tr de variable, il ne verrait rien).
  if (stage == "Preparing") return i18n::tr("Preparing");
  if (stage == "Waiting for another build on this GPU")
    return i18n::tr("Waiting for another build on this GPU");
  if (stage == "Waiting for another build of this engine")
    return i18n::tr("Waiting for another build of this engine");
  if (stage == "Engine in cache") return i18n::tr("Engine in cache");
  if (stage == "Starting trtexec") return i18n::tr("Starting trtexec");
  if (stage == "Reading the model") return i18n::tr("Reading the model");
  if (stage == "Choosing tactics") return i18n::tr("Choosing tactics");
  if (stage == "Planning memory") return i18n::tr("Planning memory");
  if (stage == "Serializing the engine") return i18n::tr("Serializing the engine");
  if (stage == "Engine built") return i18n::tr("Engine built");
  if (stage == "Done") return i18n::tr("Done");
  // Les étapes du constructeur Vulkan (gpu/vulkan/backend/net/build.cpp, tune/gate.cpp) sont dites en
  // français pour le journal : l'écran en montre le sens.
  if (stage.starts_with("noyaux : ")) return i18n::tr("Measuring kernels");
  if (stage.starts_with("porte : ")) return i18n::tr("Checking quality");
  return std::string(stage);
}

// --- Lecture des journaux ---

namespace {

constexpr double kPixelExponent = 0.8;
constexpr std::int64_t kReferencePixels = std::int64_t{1280} * 720;
constexpr std::size_t kMaxLogs = 128;               // journaux lus au plus
constexpr std::uintmax_t kMaxLogBytes = 4U << 20U;  // un journal plus gros est ignoré
// Ce que read_build_log lit d'un journal : la commande (première ligne) et « Engine built in » vers
// la fin (--skipInference, rapport des couches dans son propre fichier).
constexpr std::size_t kLogEndBytes = 32U << 10U;
constexpr std::string_view kBuiltIn = "Engine built in ";

// Le début et la fin d'un journal, ou tout s'il est court : 128 journaux de 4 Mo lus en entier
// au départ de chaque construction feraient jusqu'à 512 Mo de lecture pour une ligne et un nombre.
std::string log_ends(const std::filesystem::path& path, std::uintmax_t size) {
  std::ifstream file(path, std::ios::binary);
  if (size <= 2 * kLogEndBytes) {
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
  }
  std::string text(2 * kLogEndBytes + 1, '\n');
  file.read(text.data(), static_cast<std::streamsize>(kLogEndBytes));
  file.seekg(-static_cast<std::streamoff>(kLogEndBytes), std::ios::end);
  file.read(text.data() + kLogEndBytes + 1, static_cast<std::streamsize>(kLogEndBytes));
  return file ? text : std::string();
}

// La valeur d'une option « --nom=valeur » de la ligne de commande, jusqu'à l'option suivante.
std::optional<std::string_view> option(std::string_view line, std::string_view name) {
  const std::size_t at = line.find(name);
  if (at == std::string_view::npos) return std::nullopt;
  std::string_view value = line.substr(at + name.size());
  const std::size_t next = value.find(" --");
  if (next != std::string_view::npos) value = value.substr(0, next);
  while (!value.empty() && (value.back() == ' ' || value.back() == '\r')) value.remove_suffix(1);
  return value;
}

// « input:1x3x720x1280 » : hauteur et largeur, les deux dernières dimensions.
std::optional<std::pair<int, int>> shape_size(std::string_view shape) {
  const std::size_t colon = shape.rfind(':');
  if (colon != std::string_view::npos) shape = shape.substr(colon + 1);
  const std::size_t comma = shape.find(',');  // plusieurs entrées : la première
  if (comma != std::string_view::npos) shape = shape.substr(0, comma);
  const std::size_t last = shape.rfind('x');
  if (last == std::string_view::npos || last == 0) return std::nullopt;
  const std::size_t before = shape.rfind('x', last - 1);
  const std::string_view hs = shape.substr(before == std::string_view::npos ? 0 : before + 1,
                                           last - (before == std::string_view::npos ? 0 : before + 1));
  const std::string_view ws = shape.substr(last + 1);
  std::int64_t h = 0;
  std::int64_t w = 0;
  if (std::from_chars(hs.data(), hs.data() + hs.size(), h).ec != std::errc{} ||
      std::from_chars(ws.data(), ws.data() + ws.size(), w).ec != std::errc{} || h <= 0 || w <= 0 ||
      h > 65536 || w > 65536)
    return std::nullopt;
  return std::pair{static_cast<int>(h), static_cast<int>(w)};
}

// Plus de pixels allongent la construction ; moins ne la raccourcissent guère (le temps fixe du
// choix des tactiques domine : SPAN 64 s en 540p contre 60 s en 720p, RIFE 34 s en 960x576 contre
// 23 s en 1280x768 sur la 4070 Ti).
double scaled(double seconds, std::int64_t from_pixels, std::int64_t to_pixels) {
  if (from_pixels <= 0 || to_pixels <= from_pixels) return seconds;
  return seconds *
         std::pow(static_cast<double>(to_pixels) / static_cast<double>(from_pixels), kPixelExponent);
}

}  // namespace

// --- Barre ---

BuildProgress::BuildProgress(double expected_seconds, std::int64_t started_us)
    : expected_s_(expected_seconds > 1.0 ? expected_seconds : 1.0), started_us_(started_us) {}

void BuildProgress::marker(float fraction, std::string_view stage) {
  // Les étapes qui disent l'avancement réel : le choix des tactiques de TensorRT (moniteur), la mesure
  // des noyaux et la porte de qualité de Vulkan (pondérées par le coût des couches mesurées).
  const bool vulkan = stage.starts_with("noyaux : ") || stage.starts_with("porte : ");
  if ((stage == "Choosing tactics" || vulkan) && fraction > 0.10F) stepped_ = true;
  // Sans le moniteur, les repères du milieu de trtexec (plan mémoire, sérialisation) reviennent à chaque
  // sous-moteur Myelin : seuls ceux du début et de la fin sont sûrs.
  if (!stepped_ && fraction > 0.10F && fraction < 0.95F) return;
  marker_ = std::max(marker_, std::min(fraction, 0.99F));
}

double BuildProgress::elapsed_seconds(std::int64_t now_us) const {
  return static_cast<double>(std::max<std::int64_t>(now_us - started_us_, 0)) * 1e-6;
}

float BuildProgress::fraction(std::int64_t now_us) const {
  if (finished_) return 1.0F;
  if (stepped_) return marker_;
  const double p = elapsed_seconds(now_us) / expected_s_;
  // Linéaire jusqu'à 90 % de la durée attendue, puis de plus en plus lent, sans atteindre 99 %.
  const double shaped = p < 0.9 ? p : 0.9 + 0.09 * (1.0 - std::exp(-(p - 0.9) * 4.0));
  return std::max(marker_, static_cast<float>(std::min(shaped, 0.99)));
}

double BuildProgress::remaining_seconds(std::int64_t now_us) const {
  if (finished_) return 0.0;
  const double elapsed = elapsed_seconds(now_us);
  double total = expected_s_;
  // Sous 5 %, la vitesse observée ne dit encore rien (lecture du modèle, premières tactiques).
  if (stepped_ && marker_ >= 0.05F) {
    const double done = marker_;
    total = (1.0 - done) * expected_s_ + done * (elapsed / done);
  }
  return std::max(total - elapsed, 0.0);
}

// --- Constructions passées ---

std::optional<PastBuild> read_build_log(std::string_view text) {
  const std::string_view first = text.substr(0, text.find('\n'));
  const auto onnx = option(first, "--onnx=");
  auto shape = option(first, "--optShapes=");
  if (!shape) shape = option(first, "--shapes=");
  const std::size_t built = text.rfind(kBuiltIn);
  if (!onnx || !shape || built == std::string_view::npos) return std::nullopt;
  const auto size = shape_size(*shape);
  std::string_view number = text.substr(built + kBuiltIn.size());
  number = number.substr(0, number.find(' '));
  double seconds = 0.0;
  // from_chars lit aussi « inf » et « nan » : « Engine built in Inference » donnerait une durée infinie.
  if (!size || core::from_chars(number.data(), number.data() + number.size(), seconds).ec != std::errc{} ||
      !std::isfinite(seconds) || !(seconds > 0.0))
    return std::nullopt;
  return PastBuild{.onnx = core::path_from_utf8(*onnx),
                   .width = size->second,
                   .height = size->first,
                   .pixels = std::int64_t{size->first} * size->second,
                   .seconds = seconds};
}

std::vector<PastBuild> past_builds(const std::filesystem::path& cache_dir) {
  // C24-06 : les plus récents d'abord. L'ordre du dossier est arbitraire : un cache de plus de kMaxLogs
  // journaux pourrait laisser hors de la lecture ceux du modèle en cours.
  struct Candidate {
    std::filesystem::path path;
    std::uintmax_t size = 0;
    std::filesystem::file_time_type time;
  };
  std::vector<Candidate> candidates;
  std::error_code error;
  for (const auto& entry : core::dir_entries(cache_dir, error)) {
    const std::filesystem::path& path = entry.path();
    // Le nom seul, en UTF-8 : path::string() lèverait sous Windows sur un profil hors de la page de code
    // (B24-02).
    if (!core::to_utf8(path.filename()).ends_with(".build.log") || !entry.is_regular_file(error)) continue;
    const std::uintmax_t size = entry.file_size(error);
    if (size > kMaxLogBytes || error) continue;
    const auto time = entry.last_write_time(error);
    candidates.push_back({path, size, error ? std::filesystem::file_time_type{} : time});
  }
  std::ranges::stable_sort(candidates,
                           [](const Candidate& a, const Candidate& b) { return a.time > b.time; });
  if (candidates.size() > kMaxLogs) candidates.resize(kMaxLogs);
  std::vector<PastBuild> builds;
  for (const Candidate& c : candidates) {
    if (auto past = read_build_log(log_ends(c.path, c.size))) builds.push_back(std::move(*past));
  }
  return builds;
}

bool built_from(const LoadedEngine& engine, const PastBuild& past) {
  const std::string ext = core::to_utf8(engine.onnx.extension());
  if (ext == ".rifefused" || ext == ".drbafused") {
    // « rife-fusion3-1088x1920-<empreinte>-image.rifefused » : ses morceaux portent le même début.
    std::string stem = core::to_utf8(engine.onnx.stem());
    for (const std::string_view tail : {"-image", "-motion"}) {
      if (stem.ends_with(tail)) stem.resize(stem.size() - tail.size());
    }
    return !stem.empty() && core::to_utf8(past.onnx.filename()).starts_with(stem + "-");
  }
  return past.onnx.filename() == engine.onnx.filename() && past.width == engine.width &&
         past.height == engine.height;
}

// --- Durée attendue ---

namespace {

// B08-03 : les journaux du cache relus une fois tant que le dossier ne change pas (sa date de modification
// suit l'ajout d'un journal) : sinon chaque moteur d'une ouverture en relirait 128 sur le thread main.
std::vector<PastBuild> past_builds_cached(const std::filesystem::path& cache_dir) {
  static std::mutex mutex;
  static std::filesystem::path seen_dir;
  static std::filesystem::file_time_type seen_at;
  static std::vector<PastBuild> seen;
  std::error_code error;
  const std::filesystem::file_time_type at = std::filesystem::last_write_time(cache_dir, error);
  const std::scoped_lock lock(mutex);
  if (error || seen_dir != cache_dir || seen_at != at) {
    seen = past_builds(cache_dir);
    seen_dir = error ? std::filesystem::path() : cache_dir;  // une date illisible : relu la fois suivante
    seen_at = at;
  }
  return seen;
}

}  // namespace

double expected_build_seconds(const std::filesystem::path& cache_dir, const std::filesystem::path& onnx,
                              std::int64_t pixels, double first_s) {
  std::optional<PastBuild> nearest;
  double nearest_distance = 0.0;
  for (const PastBuild& past : past_builds_cached(cache_dir)) {
    if (past.onnx != onnx && past.onnx.filename() != onnx.filename()) continue;
    const double distance = std::abs(
        std::log(static_cast<double>(std::max<std::int64_t>(pixels, 1)) / static_cast<double>(past.pixels)));
    if (!nearest || distance < nearest_distance) {
      nearest = past;
      nearest_distance = distance;
    }
  }
  if (!nearest) return scaled(first_s, kReferencePixels, pixels);
  return scaled(nearest->seconds, nearest->pixels, pixels);
}

}  // namespace kirari::app::play
