// Connecting an AniList or MyAnimeList account from the menu (General > Application > Advanced, anime lists),
// in the background so that the menu stays smooth: the pasted token is checked (AniList), or the return from
// the authorization page is awaited on 127.0.0.1 and exchanged for a token (MyAnimeList, list_login.h). The
// account found is kept in list-accounts.tsv (list_accounts.h). One connection at a time.
#pragma once

#include <expected>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "app/play/session/list_accounts.h"
#include "app/play/session/list_login.h"

namespace kirari::app::play {

struct ListLoginState {
  std::optional<ListService> busy;  // a connection in progress
  bool waiting_browser = false;     // MyAnimeList: the return from the page has not come yet
  std::optional<ListService> failed;
  std::string error;  // the last refused connection, readable
  int serial = 0;     // counts the successful connections and disconnections: enough to read the accounts
                      // again
};

class ListLoginJob {
 public:
  explicit ListLoginJob(std::filesystem::path settings_dir);
  ~ListLoginJob();
  ListLoginJob(const ListLoginJob&) = delete;
  ListLoginJob& operator=(const ListLoginJob&) = delete;

  // AniList: the token (or the address) pasted from the page the menu opened (anilist_login_url).
  void paste_anilist(std::string pasted);
  // MyAnimeList: the wait for the return begins; the address to open in the browser.
  std::string start_mal();
  // MyAnimeList: the address of the error page, if the return could not come (port taken).
  void paste_mal(std::string pasted);
  void cancel();
  // Quick, as the rest: the file is written in the background, and the account leaves accounts() then.
  void disconnect(ListService service);

  ListLoginState state() const;
  ListAccounts accounts() const;

 private:
  // browser: the wait for MyAnimeList's return, which paste_mal stops.
  void launch(ListService service, std::function<void(const std::stop_token&)> work,
              std::optional<std::stop_source> browser = std::nullopt);
  void finish(ListService service, std::expected<ListAccount, Refusal> found);
  // The accounts of leaving_, one after the other until there is none.
  void write_departures();
  void forget_account(ListService service);

  std::filesystem::path settings_dir_;
  std::filesystem::path accounts_file_;
  std::mutex file_mutex_;  // one write of accounts_file_ at a time, outside mutex_
  mutable std::mutex mutex_;
  ListLoginState state_;
  ListAccounts accounts_;
  std::optional<std::string> mal_pasted_;
  std::stop_source browser_wait_;  // stopped by paste_mal: the pasted address takes the place of the return
  std::vector<ListService> leaving_;  // to disconnect
  bool departing_ = false;            // departures_ is running
  // Last: stopped and joined before the rest. A disconnection asked for just before the closing is written.
  std::jthread thread_;
  std::jthread departures_;
};

}  // namespace kirari::app::play
