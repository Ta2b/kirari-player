// L'épisode regardé montré sur Discord (lot 9, réglage désactivé par défaut) : « Regarde Kirari », la série
// et l'épisode, avec le temps écoulé. La série vient d'AniList quand elle y est trouvée (series_lookup.h),
// sinon du titre lu dans le nom du fichier, entier ; le nom du fichier seulement si aucun épisode n'y est lu
// (un nom tronqué tromperait plus qu'il n'aide). L'application Discord est cherchée en local toutes les 15 s
// (discord_ipc.h), sans attendre le réseau ; un fil à part lui parle, la boucle de lecture ne fait que poser
// ce qu'elle montre.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

// L'application « Kirari » déclarée chez Discord (portail des développeurs de Discord) ; un
// identifiant public, comme chez tous les lecteurs qui le font.
inline constexpr std::string_view kDiscordClientId = "1578330862087307296";
// L'image de l'activité : la ressource « kirari » de l'application.
inline constexpr std::string_view kDiscordImage = "kirari";

// Les deux lignes de l'activité : la série (ou le fichier), puis la saison et l'épisode.
struct DiscordLines {
  std::string details;
  std::string state;
  bool operator==(const DiscordLines&) const = default;
};

// Le titre dit déjà la saison (« Season 2 », « Part 2 », « II », « 2nd Season », un « 2 » final) : on ne
// l'écrit pas une seconde fois.
bool title_says_season(std::string_view title, int season);
DiscordLines discord_lines(const std::filesystem::path& file, const std::optional<EpisodeName>& name,
                           const std::optional<AniListSeries>& series, bool paused);

// Ce que la lecture montre : les lignes, et le début de l'épisode si elle avance (rien en pause). Discord en
// compte le temps écoulé ; sans fin donnée, il ne montre pas le temps restant.
struct DiscordShown {
  DiscordLines lines;
  std::optional<std::int64_t> start_ms;  // heure Unix du début de l'épisode, à cette vitesse
  bool operator==(const DiscordShown&) const = default;
};

// La commande SET_ACTIVITY ; sans shown, l'activité effacée.
std::string discord_activity_command(const std::optional<DiscordShown>& shown, long pid,
                                     std::string_view nonce);

class DiscordPresence {
 public:
  DiscordPresence() = default;
  ~DiscordPresence();
  DiscordPresence(const DiscordPresence&) = delete;
  DiscordPresence& operator=(const DiscordPresence&) = delete;

  // Ce qu'il faut montrer ; rien : l'activité effacée (réglage coupé, accueil). Le fil part au premier appel
  // qui montre quelque chose. Un temps qui glisse de moins de 2 s ne renvoie rien.
  void show(std::optional<DiscordShown> shown);

 private:
  void run(const std::stop_token& stop);

  std::mutex mutex_;
  std::condition_variable_any changed_;
  std::optional<DiscordShown> wanted_;
  bool asked_ = false;  // wanted_ a changé depuis le dernier envoi
  std::jthread thread_;
};

}  // namespace kirari::app::play
