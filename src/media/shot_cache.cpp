// Le cache des plans analysés (shot_cache.h) : un fichier binaire par vidéo et par variante, écrit de façon
// atomique, relu d'un bloc et vérifié champ par champ.
#include "media/shot_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <system_error>
#include <type_traits>
#include <utility>

#include "core/dir_entries.h"
#include "core/file_sync.h"
#include "core/utf8_path.h"

namespace kirari::media {
namespace {

// --- Format et empreinte ---

// La marque porte le numéro de la disposition des octets : un cache d'une autre disposition se refait.
constexpr std::array<char, 8> kMagic{'A', 'J', 'P', 'S', 'H', 'O', 'T', '8'};
constexpr std::uint32_t kMaxFlashes = 100'000;
// Les gains d'atténuation (media/flash_dimmer.h) : un instant, la grille, un octet par case (gain × 255).
constexpr std::uint32_t kMaxDims = 200'000;
constexpr std::size_t kDimBytes = sizeof(std::int64_t) + 2 + kFlashCellsMax;
constexpr std::size_t kHeadBytes = 1 << 20;
constexpr std::uint32_t kMaxShots = 200'000;
constexpr const char* kExtension = ".shots";
// Les octets d'un plan dans le fichier, au moins : quatre instants, deux ShotStats, un ShotMeta, les
// drapeaux, le compte de ses teintes de peau et son rythme. Un compte de plans que le reste du fichier ne
// peut pas tenir est refusé avant d'allouer (B42-06).
constexpr std::size_t kShotBytes =
    (4 * sizeof(std::int64_t)) +
    (sizeof(float) * (22 + 4 + kernels::frame_stats::kPercentiles.size() + 5 + kShotLumBins)) + 2 +
    (4 * sizeof(std::uint32_t)) + (6 * sizeof(float));
// Les restes d'une écriture coupée (B33-07, B36-04) : l'ancien « <clé>.shots.part » et les temporaires de
// core::write_atomic. Retirés passé ce délai, qu'aucune écriture en cours n'atteint.
constexpr auto kOrphanAge = std::chrono::hours(1);

std::uint64_t fnv(std::uint64_t hash, const void* data, std::size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

// --- Champs d'un plan ---

template <class T>
void put(std::string& out, const T& value) {
  out.append(reinterpret_cast<const char*>(&value), sizeof(T));  // NOLINT(*-reinterpret-cast)
}

template <class T>
bool take(const std::string& in, std::size_t& at, T& value) {
  if (in.size() - at < sizeof(T)) return false;
  std::memcpy(&value, in.data() + at, sizeof(T));
  at += sizeof(T);
  // Une mesure NaN ou infinie (fichier abîmé) refuse tout le cache (P2.30) : elle irait au grade sinon.
  if constexpr (std::is_floating_point_v<T>) return std::isfinite(value);
  return true;
}

void put_stats(std::string& out, const ShotStats& s) {
  for (const float v :
       {s.mean, s.p05, s.p50, s.p95, s.p995, s.dark, s.bright, s.blue, s.chroma, s.lit, s.apl_nits})
    put(out, v);
}

bool take_stats(const std::string& in, std::size_t& at, ShotStats& s) {
  return take(in, at, s.mean) && take(in, at, s.p05) && take(in, at, s.p50) && take(in, at, s.p95) &&
         take(in, at, s.p995) && take(in, at, s.dark) && take(in, at, s.bright) && take(in, at, s.blue) &&
         take(in, at, s.chroma) && take(in, at, s.lit) && take(in, at, s.apl_nits);
}

void put_meta(std::string& out, const ShotMeta& m) {
  for (const float v : {m.apl_min_nits, m.apl_mean_nits, m.apl_max_nits, m.max_scl_nits}) put(out, v);
  for (const float v : m.mean.maxrgb_nits) put(out, v);
  for (const float v :
       {m.mean.apl_nits, m.mean.maxrgb_mean_nits, m.mean.bright, m.mean.highlights, m.mean.skin})
    put(out, v);
  for (const float v : m.mean.lum_hist) put(out, v);
  // Le compte des teintes de peau des visages, retirées : toujours 0, le format reste.
  put(out, std::uint8_t{0});
}

bool take_meta(const std::string& in, std::size_t& at, ShotMeta& m) {
  bool ok = take(in, at, m.apl_min_nits) && take(in, at, m.apl_mean_nits) && take(in, at, m.apl_max_nits) &&
            take(in, at, m.max_scl_nits);
  for (float& v : m.mean.maxrgb_nits) ok = ok && take(in, at, v);
  ok = ok && take(in, at, m.mean.apl_nits) && take(in, at, m.mean.maxrgb_mean_nits) &&
       take(in, at, m.mean.bright) && take(in, at, m.mean.highlights) && take(in, at, m.mean.skin);
  for (float& v : m.mean.lum_hist) ok = ok && take(in, at, v);
  // Un cache d'avant le retrait peut porter jusqu'à trois teintes de peau (teinte, saturation) : lues et
  // oubliées.
  std::uint8_t skins = 0;
  ok = ok && take(in, at, skins) && skins <= 3;
  for (std::uint8_t i = 0; ok && i < skins; ++i) {
    float hue = 0.0F;
    float sat = 0.0F;
    ok = take(in, at, hue) && take(in, at, sat);
  }
  return ok;
}

void put_rhythm(std::string& out, const ShotRhythm& r) {
  // Garde la disposition binaire des anciens caches sans NVOF (quatre champs réservés à zéro).
  for (const std::uint32_t v : {r.pairs, r.held, r.strong, 0U}) put(out, v);
  for (const float v : {r.changed, r.grain, r.still, 0.0F, 0.0F, 0.0F}) put(out, v);
}

bool take_rhythm(const std::string& in, std::size_t& at, ShotRhythm& r) {
  std::uint32_t reserved_count = 0;
  float reserved_a = 0.0F, reserved_b = 0.0F, reserved_c = 0.0F;
  return take(in, at, r.pairs) && take(in, at, r.held) && take(in, at, r.strong) &&
         take(in, at, reserved_count) && r.held <= r.pairs && r.strong <= r.pairs && reserved_count == 0 &&
         take(in, at, r.changed) && take(in, at, r.grain) && take(in, at, r.still) &&
         take(in, at, reserved_a) && take(in, at, reserved_b) && take(in, at, reserved_c) &&
         reserved_a == 0.0F && reserved_b == 0.0F && reserved_c == 0.0F;
}

bool take_shot(const std::string& in, std::size_t& at, Shot& shot, std::int64_t& previous_end) {
  std::uint8_t flags = 0;
  if (!take(in, at, shot.start_us) || !take(in, at, shot.end_us) || !take_stats(in, at, shot.first) ||
      !take_stats(in, at, shot.last) || !take_meta(in, at, shot.meta) || !take(in, at, flags) ||
      !take(in, at, shot.ramp_from_us) || !take(in, at, shot.ramp_to_us) || !take_rhythm(in, at, shot.rhythm))
    return false;
  if (shot.ramp_to_us < shot.ramp_from_us) return false;
  if (shot.end_us <= shot.start_us || shot.start_us < previous_end) return false;
  previous_end = shot.end_us;
  shot.fade = (flags & 1) != 0;
  shot.cut_before = (flags & 2) != 0;
  return true;
}

std::optional<std::vector<FlashSpan>> take_flashes(const std::string& in, std::size_t& at) {
  std::uint32_t count = 0;
  if (!take(in, at, count) || count > kMaxFlashes) return std::nullopt;
  if (std::size_t{count} > (in.size() - at) / (2 * sizeof(std::int64_t))) return std::nullopt;
  std::vector<FlashSpan> flashes(count);
  for (FlashSpan& span : flashes) {
    if (!take(in, at, span.from_us) || !take(in, at, span.until_us) || span.until_us <= span.from_us)
      return std::nullopt;
  }
  return flashes;
}

void put_dim(std::string& out, const FlashDim& dim) {
  put(out, dim.pts_us);
  put(out, static_cast<std::uint8_t>(dim.w));
  put(out, static_cast<std::uint8_t>(dim.h));
  for (const float gain : dim.gains)
    put(out, static_cast<std::uint8_t>(std::lround(std::clamp(gain, 0.0F, 1.0F) * 255.0F)));
}

std::optional<std::vector<FlashDim>> take_dims(const std::string& in, std::size_t& at) {
  std::uint32_t count = 0;
  if (!take(in, at, count) || count > kMaxDims) return std::nullopt;
  if (std::size_t{count} > (in.size() - at) / (sizeof(std::int64_t) + 2 + 1)) return std::nullopt;
  std::vector<FlashDim> dims(count);
  std::int64_t previous = INT64_MIN;
  for (FlashDim& dim : dims) {
    std::uint8_t w = 0, h = 0;
    if (!take(in, at, dim.pts_us) || !take(in, at, w) || !take(in, at, h) || dim.pts_us <= previous)
      return std::nullopt;
    previous = dim.pts_us;
    const std::size_t n = std::size_t{w} * h;
    if (n == 0 || n > kFlashCellsMax || n > in.size() - at) return std::nullopt;
    dim.w = w;
    dim.h = h;
    dim.gains.resize(n);
    for (float& gain : dim.gains) {
      std::uint8_t q = 0;
      if (!take(in, at, q)) return std::nullopt;
      gain = static_cast<float>(q) / 255.0F;
    }
  }
  return dims;
}

// --- Fichiers du dossier ---

// Un fichier par variante (C42-05) : un portable qui passe d'un écran à l'autre garde les plans des deux, au
// lieu de réanalyser la vidéo à chaque bascule et d'écraser l'autre variante. La variante 0 garde le nom
// sans suffixe des caches déjà écrits.
std::filesystem::path file_of(const std::filesystem::path& dir, const std::string& key,
                              std::uint32_t variant) {
  if (variant == 0) return dir / (key + kExtension);
  return dir / std::format("{}-{:08x}{}", key, variant, kExtension);
}

// Un reste d'écriture du cache : « <clé>.shots.part » (avant B36-04), ou « .<clé>.shots.<…>.tmp »
// (core::write_atomic).
bool is_orphan(const std::filesystem::path& path) {
  const std::string name = core::to_utf8(path.filename());
  const std::string shots(kExtension);
  if (name.ends_with(shots + ".part")) return true;
  return name.starts_with('.') && name.ends_with(".tmp") && name.find(shots + ".") != std::string::npos;
}

// Les fichiers du cache au-delà de keep, les plus anciens d'abord ; celui qui vient d'être écrit reste
// toujours (deux fichiers écrits dans le même tic d'horloge, sous Windows, auraient sinon la même date).
void trim(const std::filesystem::path& dir, std::size_t keep, const std::filesystem::path& written) {
  std::error_code ec;
  std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> files;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (const auto& entry : core::dir_entries(dir, ec)) {
    const std::filesystem::path& path = entry.path();
    if (path.extension() != kExtension || path == written) {
      if (is_orphan(path) && now - entry.last_write_time(ec) > kOrphanAge) std::filesystem::remove(path, ec);
      continue;
    }
    files.emplace_back(entry.last_write_time(ec), path);
  }
  if (keep > 0) --keep;  // la place du fichier écrit
  if (files.size() <= keep) return;
  std::ranges::sort(files);
  for (std::size_t i = 0; i + keep < files.size(); ++i) std::filesystem::remove(files.at(i).second, ec);
}

}  // namespace

// --- Empreinte, écriture et lecture ---

std::string shot_cache_key(const std::filesystem::path& video) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(video, ec);
  if (ec) return {};
  const auto modified = std::filesystem::last_write_time(video, ec).time_since_epoch().count();
  if (ec) return {};
  std::ifstream in(video, std::ios::binary);
  if (!in) return {};
  std::string head(std::min<std::uintmax_t>(size, kHeadBytes), '\0');
  in.read(head.data(), static_cast<std::streamsize>(head.size()));
  if (in.gcount() != static_cast<std::streamsize>(head.size())) return {};
  std::uint64_t hash = 14695981039346656037ULL;
  hash = fnv(hash, &size, sizeof size);
  hash = fnv(hash, &modified, sizeof modified);
  hash = fnv(hash, head.data(), head.size());
  return std::format("{:016x}", hash);
}

bool save_shot_cache(const std::filesystem::path& dir, const std::string& key, std::span<const Shot> shots,
                     bool complete, std::size_t keep, std::span<const FlashSpan> flashes,
                     std::uint32_t variant, std::span<const FlashDim> dims) {
  if (key.empty() || shots.empty() || shots.size() > kMaxShots || flashes.size() > kMaxFlashes ||
      dims.size() > kMaxDims)
    return false;
  std::string out(kMagic.begin(), kMagic.end());
  put(out, kShotAnalysis);
  put(out, variant);
  put(out, static_cast<std::uint32_t>(shots.size()));
  put(out, static_cast<std::uint8_t>(complete ? 1 : 0));
  for (const Shot& shot : shots) {
    put(out, shot.start_us);
    put(out, shot.end_us);
    put_stats(out, shot.first);
    put_stats(out, shot.last);
    put_meta(out, shot.meta);
    put(out, static_cast<std::uint8_t>((shot.fade ? 1 : 0) | (shot.cut_before ? 2 : 0)));
    put(out, shot.ramp_from_us);
    put(out, shot.ramp_to_us);
    put_rhythm(out, shot.rhythm);
  }
  put(out, static_cast<std::uint32_t>(flashes.size()));
  for (const FlashSpan& span : flashes) {
    put(out, span.from_us);
    put(out, span.until_us);
  }
  put(out, static_cast<std::uint32_t>(dims.size()));
  for (const FlashDim& dim : dims) put_dim(out, dim);
  // B36-04, B33-07 : l'écriture atomique du projet (temporaire au nom unique, écrit sur le disque, retiré sur
  // un échec) : deux lecteurs qui gardent la même vidéo n'écrivent pas le même fichier, et une coupure ne
  // laisse ni fichier vide ni reste.
  const std::filesystem::path file = file_of(dir, key, variant);
  if (!core::write_atomic(file, std::as_bytes(std::span(out)))) return false;
  trim(dir, keep, file);
  return true;
}

std::optional<CachedShots> load_shot_cache(const std::filesystem::path& dir, const std::string& key,
                                           std::uint32_t variant) {
  if (key.empty()) return std::nullopt;
  const std::filesystem::path file = file_of(dir, key, variant);
  std::ifstream stream(file, std::ios::binary);
  if (!stream) return std::nullopt;
  // Lu d'un bloc à sa taille (B42-06), au plus ce que kMaxShots et kMaxFlashes permettent.
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(file, ec);
  constexpr std::uintmax_t kMaxBytes = kMagic.size() + 64 + (std::uintmax_t{kMaxShots} * kShotBytes) +
                                       (std::uintmax_t{kMaxFlashes} * 16) +
                                       (std::uintmax_t{kMaxDims} * kDimBytes);
  if (ec || size > kMaxBytes) return std::nullopt;
  std::string in(static_cast<std::size_t>(size), '\0');
  if (!stream.read(in.data(), static_cast<std::streamsize>(in.size()))) return std::nullopt;
  if (in.size() < kMagic.size() || !std::equal(kMagic.begin(), kMagic.end(), in.begin())) return std::nullopt;
  std::size_t at = kMagic.size();
  std::uint32_t analysis = 0, decoded = 0;
  if (!take(in, at, analysis) || !take(in, at, decoded) || analysis != kShotAnalysis || decoded != variant)
    return std::nullopt;
  std::uint32_t count = 0;
  std::uint8_t complete = 0;
  if (!take(in, at, count) || count == 0 || count > kMaxShots || !take(in, at, complete)) return std::nullopt;
  if (std::size_t{count} > (in.size() - at) / kShotBytes) return std::nullopt;  // tronqué : rien n'est alloué
  std::vector<Shot> shots(count);
  std::int64_t previous_end = 0;
  for (Shot& shot : shots)
    if (!take_shot(in, at, shot, previous_end)) return std::nullopt;
  auto flashes = take_flashes(in, at);
  if (!flashes) return std::nullopt;
  auto dims = take_dims(in, at);
  if (!dims || at != in.size()) return std::nullopt;
  std::filesystem::last_write_time(file, std::filesystem::file_time_type::clock::now(), ec);
  return CachedShots{.shots = std::move(shots),
                     .flashes = std::move(*flashes),
                     .dims = std::move(*dims),
                     .complete = complete == 1};
}

}  // namespace kirari::media
