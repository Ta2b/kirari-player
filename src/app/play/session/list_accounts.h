// Les comptes d'AniList et de MyAnimeList auxquels Kirari est connecté (lot 9, suivi des listes) : le jeton
// de chacun, son renouvellement (MyAnimeList seul) et le nom de l'utilisateur, que le menu montre. Rangés
// dans list-accounts.tsv, à côté de play.toml mais à part : un fichier lisible du seul utilisateur
// (private_file.h), jamais copié dans un rapport de problème. Une ligne par service : service, jeton, jeton
// de renouvellement ou vide, fin de validité (secondes Unix, 0 : inconnue), nom.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

enum class ListService : std::uint8_t { AniList, MyAnimeList };

std::string_view service_key(ListService service);  // « anilist », « myanimelist »

struct ListAccount {
  std::string token;
  std::string refresh;         // MyAnimeList : renouvelle le jeton sans repasser par le navigateur
  std::int64_t expires_s = 0;  // secondes Unix ; 0 : inconnue
  std::string user;            // le nom du compte, pour « Connected as … »
  bool operator==(const ListAccount&) const = default;
};

struct ListAccounts {
  std::optional<ListAccount> anilist;
  std::optional<ListAccount> mal;
  std::optional<ListAccount>& of(ListService service) {
    return service == ListService::AniList ? anilist : mal;
  }
  const std::optional<ListAccount>& of(ListService service) const {
    return service == ListService::AniList ? anilist : mal;
  }
  bool operator==(const ListAccounts&) const = default;
};

// Ce que le fichier garde ; une ligne illisible est ignorée (le compte se reconnecte), un fichier absent ne
// donne aucun compte.
ListAccounts read_list_accounts(const std::filesystem::path& file);
std::expected<void, Refusal> save_list_accounts(const std::filesystem::path& file,
                                                const ListAccounts& accounts);
// Lit, change et réécrit sous le même verrou : une connexion, une déconnexion et un jeton renouvelé en même
// temps ne s'effacent pas l'un l'autre. Un fichier présent mais illisible est refusé sans réécriture (il
// garde les autres comptes). Rend les comptes écrits.
std::expected<ListAccounts, Refusal> update_list_accounts(const std::filesystem::path& file,
                                                          const std::function<void(ListAccounts&)>& change);

// Un jeton n'a que les caractères d'un JWT ou d'un jeton opaque : rien qui casse une ligne du fichier ou
// l'en-tête que curl envoie.
bool plausible_token(std::string_view token);

}  // namespace kirari::app::play
