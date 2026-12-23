// The anime list accounts (list_accounts.h).
#include "app/play/session/list_accounts.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include "app/play/session/tsv_store.h"
#include "app/play/system/private_file.h"

namespace kirari::app::play {
namespace {

constexpr std::size_t kMaxTokenBytes = 4096;

std::optional<ListService> service_of(std::string_view key) {
  if (key == service_key(ListService::AniList)) return ListService::AniList;
  if (key == service_key(ListService::MyAnimeList)) return ListService::MyAnimeList;
  return std::nullopt;
}

std::mutex& writers() {
  static std::mutex mutex;
  return mutex;
}

// An unreadable line is ignored: its account reconnects.
ListAccounts parse_accounts(std::string_view text) {
  ListAccounts accounts;
  for (const std::string_view line : tsv::lines(text)) {
    const auto fields = tsv::fields(line);
    if (fields.size() < 5) continue;
    const auto service = service_of(fields[0]);
    if (!service) {
      accounts.unknown.emplace_back(line);
      continue;
    }
    std::int64_t expires = 0;
    if (!tsv::number(fields[3], expires) || !plausible_token(fields[1]) ||
        (!fields[2].empty() && !plausible_token(fields[2])))
      continue;
    accounts.of(*service) = ListAccount{.token = std::string(fields[1]),
                                        .refresh = std::string(fields[2]),
                                        .expires_s = expires,
                                        .user = std::string(fields[4]),
                                        .later = tsv::later_fields(line, 5)};
  }
  return accounts;
}

std::expected<std::string, Refusal> format_accounts(const ListAccounts& accounts) {
  std::string text;
  for (const ListService service : {ListService::AniList, ListService::MyAnimeList}) {
    const auto& account = accounts.of(service);
    if (!account) continue;
    if (!plausible_token(account->token) || (!account->refresh.empty() && !plausible_token(account->refresh)))
      return refuse(RefusalCode::FieldOutOfRange, "list token: unexpected characters");
    text += std::format("{}\t{}\t{}\t{}\t{}{}\n", service_key(service), account->token, account->refresh,
                        account->expires_s, tsv::one_line(account->user), account->later);
  }
  for (const std::string& line : accounts.unknown) text += line + '\n';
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
  auto text = tsv::read_text(file, tsv::ReadFor::Lookup);
  return text ? parse_accounts(*text) : ListAccounts{};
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
  auto read = tsv::read_text(file, tsv::ReadFor::Rewrite);
  if (!read) return std::unexpected(std::move(read.error()));
  ListAccounts accounts = parse_accounts(*read);
  change(accounts);
  auto text = format_accounts(accounts);
  if (!text) return std::unexpected(std::move(text.error()));
  if (auto written = write_private_file(file, *text); !written) return std::unexpected(written.error());
  return accounts;
}

}  // namespace kirari::app::play
