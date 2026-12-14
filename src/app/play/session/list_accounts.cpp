// Les comptes des listes d'anime (list_accounts.h).
#include "app/play/session/list_accounts.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "app/play/system/private_file.h"
#include "core/text_file.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kMaxTokenBytes = 4096;

std::vector<std::string_view> split_tabs(std::string_view line) {
  std::vector<std::string_view> fields;
  for (std::size_t at = 0;;) {
    const std::size_t tab = line.find('\t', at);
    fields.push_back(line.substr(at, tab == std::string_view::npos ? std::string_view::npos : tab - at));
    if (tab == std::string_view::npos) break;
    at = tab + 1;
  }
  return fields;
}

std::optional<ListService> service_of(std::string_view key) {
  if (key == service_key(ListService::AniList)) return ListService::AniList;
  if (key == service_key(ListService::MyAnimeList)) return ListService::MyAnimeList;
  return std::nullopt;
}

std::string one_line(std::string_view text) {
  std::string out(text);
  std::ranges::replace_if(out, [](char c) { return c == '\t' || c == '\n' || c == '\r'; }, ' ');
  return out;
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

// Une ligne illisible est ignorée : son compte se reconnecte.
ListAccounts parse_accounts(std::string_view text) {
  ListAccounts accounts;
  std::istringstream in{std::string(text)};
  std::string line;
  while (std::getline(in, line)) {
    const auto fields = split_tabs(line);
    if (fields.size() != 5) continue;
    const auto service = service_of(fields[0]);
    std::int64_t expires = 0;
    const auto [end, error] = std::from_chars(fields[3].data(), fields[3].data() + fields[3].size(), expires);
    if (!service || error != std::errc{} || end != fields[3].data() + fields[3].size() ||
        !plausible_token(fields[1]) || (!fields[2].empty() && !plausible_token(fields[2])))
      continue;
    accounts.of(*service) = ListAccount{.token = std::string(fields[1]),
                                        .refresh = std::string(fields[2]),
                                        .expires_s = expires,
                                        .user = std::string(fields[4])};
  }
  return accounts;
}

std::expected<std::string, Refusal> format_accounts(const ListAccounts& accounts) {
  std::string text;
  for (const ListService service : {ListService::AniList, ListService::MyAnimeList}) {
    const auto& account = accounts.of(service);
    if (!account) continue;
    if (!plausible_token(account->token) || (!account->refresh.empty() && !plausible_token(account->refresh)))
      return refuse(RefusalCode::FieldOutOfRange, "jeton de liste : caractères inattendus");
    text += std::format("{}\t{}\t{}\t{}\t{}\n", service_key(service), account->token, account->refresh,
                        account->expires_s, one_line(account->user));
  }
  return text;
}

}  // namespace

std::string_view service_key(ListService service) {
  return service == ListService::AniList ? "anilist" : "myanimelist";
}

bool plausible_token(std::string_view token) {
  return !token.empty() && token.size() <= kMaxTokenBytes && std::ranges::all_of(token, [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
           std::string_view("-._~+/=").find(c) != std::string_view::npos;
  });
}

ListAccounts read_list_accounts(const std::filesystem::path& file) {
  const std::scoped_lock lock(writers());
  auto text = core::read_text_file_if_present(file);
  return text ? parse_accounts(text->value_or(std::string())) : ListAccounts{};
}

std::expected<void, Refusal> save_list_accounts(const std::filesystem::path& file,
                                                const ListAccounts& accounts) {
  auto text = format_accounts(accounts);
  if (!text) return std::unexpected(std::move(text.error()));
  const std::scoped_lock lock(writers());
  return write_private_file(file, *text);
}

std::expected<ListAccounts, Refusal> update_list_accounts(const std::filesystem::path& file,
                                                          const std::function<void(ListAccounts&)>& change) {
  const std::scoped_lock lock(writers());
  auto read = core::read_text_file_if_present(file);
  if (!read) return std::unexpected(std::move(read.error()));
  ListAccounts accounts = parse_accounts(read->value_or(std::string()));
  change(accounts);
  auto text = format_accounts(accounts);
  if (!text) return std::unexpected(std::move(text.error()));
  if (auto written = write_private_file(file, *text); !written) return std::unexpected(written.error());
  return accounts;
}

}  // namespace kirari::app::play
