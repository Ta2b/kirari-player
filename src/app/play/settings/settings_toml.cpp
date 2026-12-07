// Le fichier play.toml des réglages : lecture (parse_settings, load_settings) et écriture (save_settings) ;
// la mise en forme (format_settings) est dans settings_schema.cpp. Les valeurs lues passent par validate()
// (settings.cpp).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "app/play/settings/invalid_copies.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_refuse.h"
#include "app/play/settings/settings_schema_toml.h"
#include "app/play/settings/settings_toml_lenient.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/interp_retired.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/text_file.h"
#include "core/utf8_path.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

namespace kirari::app::play {

// --- Lecture de play.toml ---

std::expected<PlaySettings, Refusal> parse_settings(std::string_view toml_text) {
  toml::parse_result parsed = toml::parse(toml_text);
  if (!parsed) {
    return refuse(RefusalCode::ProfileUnreadable,
                  std::format("play.toml ligne {} : {}", parsed.error().source().begin.line,
                              parsed.error().description()));
  }
  return settings_from_table(parsed.table());
}

// --- Lecture lâche ---

std::expected<PlaySettings, Refusal> parse_settings_lenient(std::string_view toml_text,
                                                            std::vector<std::string>* dropped) {
  toml::parse_result parsed = toml::parse(toml_text);
  if (!parsed) {
    return refuse(RefusalCode::ProfileUnreadable,
                  std::format("play.toml ligne {} : {}", parsed.error().source().begin.line,
                              parsed.error().description()));
  }
  toml::table root = std::move(parsed).table();
  return read_settings_lenient(root, dropped);
}

std::expected<PlaySettings, Refusal> read_settings_lenient(toml::table& root,
                                                           std::vector<std::string>* dropped) {
  // Une valeur fautive est écartée seule (le défaut la remplace) : le reste du fichier reste en vigueur.
  constexpr int kMaxDropped = 64;
  for (int attempt = 0; attempt <= kMaxDropped; ++attempt) {
    auto settings = settings_from_table(root);
    if (settings) return settings;
    const Refusal& refusal = settings.error();
    const std::size_t dot = refusal.key.find('.');
    toml::table* table = nullptr;
    std::string key_name;
    if (dot != std::string::npos && dot > 0 && dot + 1 < refusal.key.size()) {
      toml::node* node = root.get(refusal.key.substr(0, dot));
      table = node != nullptr ? node->as_table() : nullptr;
      key_name = refusal.key.substr(dot + 1);
    }
    if (table != nullptr && table->erase(key_name)) {
      if (dropped != nullptr) dropped->push_back(refusal.detail);
      continue;
    }
    // Le refus ne nomme pas une clé du fichier (une règle entre deux valeurs, une liste) : la première clé
    // dont le retrait le lève est écartée, puis, à défaut, la première section. Une nouvelle version du
    // lecteur ne remet jamais tout le fichier aux défauts pour une valeur qu'elle n'accepte plus.
    if (!drop_offending(root, refusal, dropped, settings_from_table)) return settings;
  }
  return settings_from_table(root);
}

// --- Fichiers lus et écrits par ce processus ---

namespace {

// La version écrite dans le fichier ; 0 sans version (avant 2). Un TOML invalide compte comme la version
// actuelle : sa copie est gardée à la réécriture (keep_invalid_copy).
std::int64_t file_version(std::string_view text) {
  const toml::parse_result parsed = toml::parse(text);
  if (!parsed) return kSettingsVersion;
  return parsed.table()["version"].value_or(std::int64_t{0});
}

// Ce que ce processus a lu ou écrit en dernier pour chaque fichier, mis en forme (P2.14) : la base de la
// fusion à la réécriture, quand un autre lancement a réécrit le fichier entre-temps.
struct SeenSettings {
  std::mutex mutex;
  std::map<std::filesystem::path, toml::table> tables;
  std::set<std::filesystem::path> unreadable;  // lus sans succès : jamais réécrits (B22-02)
};

SeenSettings& seen() {
  static SeenSettings instance;
  return instance;
}

void remember(const std::filesystem::path& path, toml::table table) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  s.tables.insert_or_assign(path, std::move(table));
}

std::optional<toml::table> remembered(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  const auto found = s.tables.find(path);
  if (found == s.tables.end()) return std::nullopt;
  return found->second;
}

void set_unreadable(const std::filesystem::path& path, bool unreadable) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  if (unreadable)
    s.unreadable.insert(path);
  else
    s.unreadable.erase(path);
}

bool is_unreadable(const std::filesystem::path& path) {
  SeenSettings& s = seen();
  const std::scoped_lock lock(s.mutex);
  return s.unreadable.contains(path);
}

// Le texte du fichier, absent (nullopt) ou refusé. Un verrou passager (antivirus, indexeur sous Windows : le
// fichier est ouvert sans partage de lecture) se réessaie quelques fois ; un fichier qui reste illisible est
// refusé, jamais lu comme « absent » (B22-02).
std::expected<std::optional<std::string>, Refusal> read_file(const std::filesystem::path& path) {
  // Un play.toml normal tient dans quelques Ko : au-delà d'un Mo, ce n'est pas le nôtre, et la lecture lâche
  // (une copie de la table par clé) coûterait des minutes. Refusé, nommé, jamais écrasé (C22-07).
  constexpr std::uintmax_t kMaxBytes = std::uintmax_t{1} << 20;
  std::error_code size_error;
  if (const auto size = std::filesystem::file_size(path, size_error); !size_error && size > kMaxBytes)
    return refuse(RefusalCode::FileUnreadable,
                  std::format("{} : {} octets, au-delà de {} (pas un fichier de réglages)",
                              core::to_utf8(path), size, kMaxBytes));
  constexpr int kAttempts = 4;
  constexpr auto kPause = std::chrono::milliseconds(120);
  auto text = core::read_text_file_if_present(path);
  for (int attempt = 1; !text && attempt < kAttempts; ++attempt) {
    std::this_thread::sleep_for(kPause);
    text = core::read_text_file_if_present(path);
  }
  return text;
}

// Un play.toml au TOML invalide va être remplacé : une copie le garde d'abord (« play.toml.invalide-AAAAMMJJ-
// HHMMSS »), pour qu'une édition à la main faite en séance ne se perde pas (B22-04). Refusé sans copie.
std::expected<void, Refusal> keep_invalid_copy(const std::filesystem::path& path) {
  // Au plus kKept copies, les plus récentes ; une copie identique déjà gardée suffit (C22-06) : un disque qui
  // refuse l'écriture ne remplit pas le dossier d'une copie toutes les dix secondes.
  constexpr std::size_t kKept = 5;
  const std::string prefix = core::to_utf8(path.filename()) + ".invalide-";
  std::vector<std::filesystem::path> copies;
  std::error_code error;
  for (const auto& entry : std::filesystem::directory_iterator(path.parent_path(), error)) {
    if (core::to_utf8(entry.path().filename()).starts_with(prefix)) copies.push_back(entry.path());
  }
  std::ranges::sort(copies);  // l'horodatage trie les noms
  const auto current = core::read_text_file_if_present(path);
  for (const std::filesystem::path& copy : copies) {
    const auto kept = core::read_text_file_if_present(copy);
    if (current && kept && *current == *kept) return {};
  }
  const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
  std::filesystem::path aside = path;
  aside += std::format(".invalide-{:%Y%m%d-%H%M%S}", now);
  std::filesystem::copy_file(path, aside, std::filesystem::copy_options::overwrite_existing, error);
  if (error)
    return refuse(RefusalCode::FileUnwritable, std::format("{} : copie de l'ancien fichier impossible ({})",
                                                           core::to_utf8(path), error.message()));
  log_channel("app")->warn("{} invalide : copie gardée dans {}", core::to_utf8(path.filename()),
                           core::to_utf8(aside.filename()));
  prune_invalid_copies(path, kKept);  // C36-10 : le plafond commun, ici celui de C22-06
  return {};
}

}  // namespace

// --- Chargement ---

std::expected<PlaySettings, Refusal> load_settings(const std::filesystem::path& path,
                                                   std::vector<std::string>* ignored) {
  auto read_text = read_file(path);
  if (!read_text) {
    // Réglages par défaut pour la séance, mais le fichier n'est pas à eux : save_settings ne l'écrase pas.
    set_unreadable(path, true);
    return std::unexpected(read_text.error());
  }
  // Lu, ou absent : le verrou passager est tombé, les écritures reprennent (C22-01, C36-01).
  set_unreadable(path, false);
  if (!*read_text) return PlaySettings{};  // absent
  const std::string& text = **read_text;
  // Un fichier d'avant la version 2 (sections et clés d'alors) n'est pas relu : les défauts le remplacent.
  // Il est mis de côté sous play.toml.v<N> plutôt que supprimé, pour qu'on puisse y relire ses réglages.
  if (const auto version = file_version(text); version < kSettingsVersion) {
    std::filesystem::path kept = path;
    kept += std::format(".v{}", version);
    std::error_code moved;
    std::filesystem::rename(path, kept, moved);
    // Le renommage refusé (fichier tenu, droits) : une copie du texte déjà lu, sinon le premier
    // enregistrement l'écraserait ; rien n'est effacé.
    if (moved) {
      if (const auto copied = core::write_text_atomically(kept, text); !copied) {
        log_channel("app")->warn("{} : ancienne version {}, ni renommée ni copiée ({}) ; réglages par défaut",
                                 core::to_utf8(path.filename()), version, copied.error().detail);
        return PlaySettings{};
      }
    }
    log_channel("app")->info("{} : ancienne version {}, mise de côté sous {} ; réglages par défaut",
                             core::to_utf8(path.filename()), version, core::to_utf8(kept.filename()));
    return PlaySettings{};
  }
  std::vector<std::string> dropped;
  auto settings = parse_settings_lenient(text, &dropped);
  if (const toml::parse_result parsed = toml::parse(text); parsed) {
    // La version lue (P2.22) : une plus récente garde ses clés à la réécriture, et se dit au journal.
    if (const auto version = parsed.table()["version"].value<std::int64_t>();
        version && *version > kSettingsVersion)
      log_channel("app")->warn("{} : version {} plus récente que {}, clés inconnues gardées",
                               core::to_utf8(path.filename()), *version, kSettingsVersion);
  }
  for (const std::string& why : dropped)
    log_channel("app")->warn("{} : valeur écartée, défaut gardé ({})", core::to_utf8(path.filename()), why);
  if (ignored != nullptr) *ignored = std::move(dropped);
  if (!settings)
    return std::unexpected(
        Refusal{.code = settings.error().code,
                .detail = std::format("{} : {}", core::to_utf8(path), settings.error().detail),
                .key = settings.error().key});
  if (toml::parse_result seen_now = toml::parse(format_settings(*settings)); seen_now)
    remember(path, std::move(seen_now).table());
  return settings;
}

std::expected<core::Settings, Refusal> load_engine_settings(const std::filesystem::path& path,
                                                            std::vector<std::string>* skipped) {
  if (auto text = read_file(path); !text) return std::unexpected(text.error());
  return core::load_settings(path, skipped);
}

std::expected<PlaySettings, Refusal> peek_settings(const std::filesystem::path& path) {
  auto text = core::read_text_file_if_present(path);
  if (!text) return std::unexpected(text.error());
  if (!*text || file_version(**text) < kSettingsVersion) return PlaySettings{};
  return parse_settings_lenient(**text);
}

// --- Écriture ---

namespace {

// L'ordre des écritures de play.toml (C30-03) : le fil « écriture » et le thread principal écrivent le même
// fichier. Une écriture n'a lieu que sous ce verrou, et jamais par-dessus un instantané plus récent.
struct SaveOrder {
  std::mutex mutex;
  std::atomic<std::uint64_t> next{1};
  std::map<std::filesystem::path, std::uint64_t> written;
};

SaveOrder& save_order() {
  static SaveOrder order;
  return order;
}

std::expected<void, Refusal> save_settings_locked(const std::filesystem::path& path,
                                                  const PlaySettings& settings);

}  // namespace

std::uint64_t settings_ticket() {
  return save_order().next.fetch_add(1, std::memory_order_relaxed);
}

std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings) {
  return save_settings(path, settings, settings_ticket());
}

std::expected<void, Refusal> save_settings(const std::filesystem::path& path, const PlaySettings& settings,
                                           std::uint64_t ticket) {
  SaveOrder& order = save_order();
  const std::scoped_lock lock(order.mutex);
  if (const auto at = order.written.find(path); at != order.written.end() && at->second > ticket) {
    log_channel("app")->debug("{} : écriture plus ancienne que la dernière, sautée",
                              core::to_utf8(path.filename()));
    return {};
  }
  auto written = save_settings_locked(path, settings);
  if (written) order.written[path] = ticket;
  return written;
}

namespace {

std::expected<void, Refusal> save_settings_locked(const std::filesystem::path& path,
                                                  const PlaySettings& settings) {
  if (auto valid = validate(settings); !valid) return std::unexpected(valid.error());
  // Un fichier qui ne s'est pas lu au lancement : la séance tourne sur les défauts, les écrire le
  // remplacerait (B22-02).
  // C36-01 : relu à chaque essai ; un refus passager (antivirus, indexeur) ne bloque pas toute la séance.
  if (is_unreadable(path)) {
    if (auto again = read_file(path); !again)
      return refuse(RefusalCode::FileUnwritable,
                    std::format("{} : illisible au lancement, non réécrit", core::to_utf8(path)));
    set_unreadable(path, false);
    log_channel("app")->info("{} se lit de nouveau : les changements de la séance y sont écrits",
                             core::to_utf8(path.filename()));
    // La séance a démarré sur les défauts : ils sont la base de la fusion, et seules les valeurs changées
    // depuis remplacent celles du fichier.
    if (!remembered(path))
      if (toml::parse_result base = toml::parse(format_settings(PlaySettings{})); base)
        remember(path, std::move(base).table());
  }
  std::string text = format_settings(settings);
  // Mis en forme et lu une seule fois : la fusion et la base de la suivante partent de la même table
  // (A22-16).
  toml::parse_result fresh = toml::parse(text);
  // Les clés d'une version plus récente restent (P2.22) : revenir à celle-ci ne les efface pas. Un fichier
  // qui existe sans se lire n'est pas écrasé : l'écriture est refusée, et reprise au tour suivant.
  auto existing = read_file(path);
  if (!existing) return std::unexpected(existing.error());
  set_unreadable(path, false);
  // Un ancien fichier (avant la version 2) ne se fusionne pas : il est remplacé.
  if (*existing && file_version(**existing) >= kSettingsVersion) {
    toml::parse_result old = toml::parse(**existing);
    if (!old) {
      if (auto copy = keep_invalid_copy(path); !copy) return copy;
    }
    if (old && fresh) {
      toml::table merged = fresh.table();
      // Le fichier lu comme au chargement : une valeur qu'il ne connaît pas (version plus récente) est
      // écartée, sans faire échouer la base de keep_unknown_keys (A36-01).
      toml::table pruned = old.table();
      const auto on_disk = read_settings_lenient(pruned, nullptr);
      toml::parse_result disk = on_disk ? toml::parse(format_settings(*on_disk)) : toml::parse_result{};
      // Réécrit entre-temps par un autre lancement (P2.14) : ses clés restent, seules les nôtres changent.
      if (const auto before = remembered(path); before && disk) {
        merged = disk.table();
        apply_own_changes(merged, *before, fresh.table());
      }
      if (on_disk) {
        keep_unknown_keys(merged, pruned, settings_from_table);
        // La valeur écartée revient telle quelle tant que ce processus ne l'a pas changée (A22-06).
        if (disk) keep_rejected_values(merged, old.table(), pruned, disk.table());
      }
      // Jamais abaissée : la version récente, relancée, sait qu'un lecteur plus ancien est passé (A36-01).
      if (const auto version = old.table()["version"].value<std::int64_t>();
          version && *version > kSettingsVersion)
        merged.insert_or_assign("version", *version);
      text = ordered_text(merged);
    }
  }
  auto written = core::write_text_atomically(path, text);
  // La base de la fusion suivante ne change qu'une fois l'écriture faite : refusée, la suivante reporte
  // encore ce changement (A22-02).
  if (!written) return written;
  if (fresh) remember(path, std::move(fresh).table());
  return written;
}

}  // namespace

}  // namespace kirari::app::play
