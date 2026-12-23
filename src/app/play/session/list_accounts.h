// The AniList and MyAnimeList accounts Kirari is connected to (list tracking): each one's token, its renewal
// (MyAnimeList only) and the user's name, which the menu shows. Kept in list-accounts.tsv, next to play.toml
// but apart: a file readable by the user alone (private_file.h), never copied into a problem report. One line
// per service: service, token, renewal token or empty, expiry (Unix seconds, 0: unknown), name.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::app::play {

enum class ListService : std::uint8_t { AniList, MyAnimeList };

std::string_view service_key(ListService service);  // "anilist", "myanimelist"

struct ListAccount {
  std::string token;
  std::string refresh;         // MyAnimeList: renews the token without going through the browser again
  std::int64_t expires_s = 0;  // Unix seconds; 0: unknown
  std::string user;            // the account's name, for "Connected as …"
  // The fields a later version added to its line (tsv_store.h), written back as they are.
  std::string later;
  bool operator==(const ListAccount&) const = default;
};

struct ListAccounts {
  std::optional<ListAccount> anilist;
  std::optional<ListAccount> mal;
  // The lines of services only a later version knows, written back as they are: going back to this one does
  // not disconnect them.
  std::vector<std::string> unknown;
  std::optional<ListAccount>& of(ListService service) {
    return service == ListService::AniList ? anilist : mal;
  }
  const std::optional<ListAccount>& of(ListService service) const {
    return service == ListService::AniList ? anilist : mal;
  }
  bool operator==(const ListAccounts&) const = default;
};

// What the file keeps; an unreadable line is ignored (the account reconnects), a missing file gives no
// account.
ListAccounts read_list_accounts(const std::filesystem::path& file);
std::expected<void, Refusal> save_list_accounts(const std::filesystem::path& file,
                                                const ListAccounts& accounts);
// Reads, changes and rewrites under the same lock: a connection, a disconnection and a renewed token at the
// same time do not erase one another. A file present but unreadable is refused without rewriting (it keeps
// the other accounts). Returns the written accounts.
std::expected<ListAccounts, Refusal> update_list_accounts(const std::filesystem::path& file,
                                                          const std::function<void(ListAccounts&)>& change);

// A token only has the characters of a JWT or an opaque token: nothing that breaks a line of the file or the
// header curl sends.
bool plausible_token(std::string_view token);

}  // namespace kirari::app::play
