// Connecting an account from the menu (list_login_job.h).
#include "app/play/session/list_login_job.h"

#include <condition_variable>
#include <expected>
#include <format>
#include <mutex>
#include <string>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/list_client.h"
#include "app/play/system/background_thread.h"
#include "app/play/system/loopback_http.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// The page the browser shows on return from MyAnimeList: Kirari takes back control, and the menu says whether
// the connection succeeded (the page goes out before the code exchange). In the interface's language, its
// text escaped for HTML.
std::string return_page() {
  std::string text;
  for (const char c : std::string_view(i18n::tr("Back to Kirari. You can close this tab."))) {
    if (c == '<')
      text += "&lt;";
    else if (c == '>')
      text += "&gt;";
    else if (c == '&')
      text += "&amp;";
    else
      text += c;
  }
  return std::format(
      "<!doctype html><meta charset=utf-8><title>Kirari</title>"
      "<body style=\"font-family:sans-serif;background:#111;color:#eee;text-align:center;padding-top:20vh\">"
      "<h1>Kirari</h1><p>{}</p></body>",
      text);
}

// What the menu says about a refused connection; the detail goes to the log.
std::string login_failure(ListService service, const Refusal& refusal) {
  if (signed_out(refusal)) return i18n::tr("the service refused the key; connect again");
  // The port taken and nothing pasted within the same patience: the same wait, run out.
  if (loopback_timed_out(refusal) || loopback_port_taken(refusal))
    return i18n::tr("the browser did not come back in time");
  if (refusal.code == RefusalCode::FieldOutOfRange)
    return service == ListService::AniList ? i18n::tr("this is not the code AniList shows")
                                           : i18n::tr("this address has no answer from MyAnimeList");
  if (refusal.code == RefusalCode::LibraryUnavailable) return i18n::tr("curl was not found on this computer");
  if (refusal.code == RefusalCode::FileUnwritable) return i18n::tr("the key could not be saved");
  return i18n::tr("the service did not answer (Internet connection?)");
}

// Until the token is stopped, or kLoopbackPatience at most.
void wait_for_paste(const std::stop_token& token) {
  std::mutex mutex;
  std::condition_variable_any woken;
  std::unique_lock lock(mutex);
  woken.wait_for(lock, token, kLoopbackPatience, [] { return false; });
}

}  // namespace

ListLoginJob::ListLoginJob(std::filesystem::path settings_dir)
    : settings_dir_(std::move(settings_dir)),
      accounts_file_(settings_dir_ / "list-accounts.tsv"),
      accounts_(read_list_accounts(accounts_file_)) {}

ListLoginJob::~ListLoginJob() {
  browser_wait_.request_stop();
  thread_.request_stop();
}

ListLoginState ListLoginJob::state() const {
  const std::scoped_lock lock(mutex_);
  return state_;
}

ListAccounts ListLoginJob::accounts() const {
  const std::scoped_lock lock(mutex_);
  return accounts_;
}

// --- Connections ---

void ListLoginJob::launch(ListService service, std::function<void(const std::stop_token&)> work,
                          std::optional<std::stop_source> browser) {
  browser_wait_.request_stop();
  thread_ = {};  // the previous attempt, stopped: it only hands back control
  {
    const std::scoped_lock lock(mutex_);
    state_.busy = service;
    state_.failed.reset();
    state_.error.clear();
    state_.waiting_browser = browser.has_value();
    mal_pasted_.reset();
    if (browser) browser_wait_ = *browser;
  }
  thread_ = background_thread("lists", std::move(work));
  if (!thread_.joinable())
    finish(service, std::unexpected(Refusal{RefusalCode::ThreadUnavailable, "thread refused"}));
}

void ListLoginJob::finish(ListService service, std::expected<ListAccount, Refusal> found) {
  // The file is written before the state's lock is taken: the menu reads the state at every frame, and a
  // slow write (an antivirus holding the file) would freeze it.
  std::optional<std::expected<ListAccounts, Refusal>> updated;
  if (found) {
    const std::scoped_lock file_lock(file_mutex_);
    updated =
        update_list_accounts(accounts_file_, [&](ListAccounts& accounts) { accounts.of(service) = *found; });
  }
  const std::scoped_lock lock(mutex_);
  state_.busy.reset();
  state_.waiting_browser = false;
  if (!found) {
    if (found.error().code == RefusalCode::Cancelled) return;
    state_.failed = service;
    state_.error = login_failure(service, found.error());
    log_channel("app")->warn("lists: connection to {} refused: {}", service_key(service),
                             found.error().detail);
    return;
  }
  if (!*updated) {
    state_.failed = service;
    state_.error = login_failure(service, updated->error());
    log_channel("app")->warn("lists: account not kept: {}", updated->error().detail);
    return;
  }
  accounts_ = std::move(**updated);
  ++state_.serial;
  log_channel("app")->info("lists: connected to {}", service_key(service));
}

void ListLoginJob::paste_anilist(std::string pasted) {
  launch(ListService::AniList, [this, pasted = std::move(pasted)](const std::stop_token& stop) {
    finish(ListService::AniList, connect_anilist(pasted, settings_dir_, stop));
  });
}

std::string ListLoginJob::start_mal() {
  const MalLogin login = new_mal_login();
  // Not const: the mutable lambda that copies it stops it (request_stop), which MSVC refuses on a const.
  std::stop_source wait;  // NOLINT(misc-const-correctness)
  launch(
      ListService::MyAnimeList,
      [this, login, wait](const std::stop_token& stop) {
        const std::stop_callback forward(stop, [wait]() mutable { wait.request_stop(); });
        auto back = await_loopback_return(
            kMalRedirectPort, kMalRedirectPath, return_page(), wait.get_token(), kLoopbackPatience,
            [&login](std::string_view query) { return mal_return_is_ours(query, login); });
        if (!back && loopback_port_taken(back.error())) {
          // The browser's return cannot come: the menu keeps its field open for the address of the error
          // page, which paste_mal hands over by stopping this wait.
          log_channel("app")->info("lists: {}; waiting for the pasted address", back.error().detail);
          wait_for_paste(wait.get_token());
        }
        std::optional<std::string> pasted;
        {
          const std::scoped_lock lock(mutex_);
          state_.waiting_browser = false;
          pasted = std::exchange(mal_pasted_, std::nullopt);
        }
        if (stop.stop_requested())
          return finish(ListService::MyAnimeList, refuse(RefusalCode::Cancelled, ""));
        // The port taken or the wait stopped by a paste: the pasted address stands in for the return.
        const std::string returned = back ? *back : pasted.value_or(std::string());
        if (!back && !pasted) return finish(ListService::MyAnimeList, std::unexpected(back.error()));
        const auto code = mal_returned_code(returned, login);
        if (!code)
          return finish(ListService::MyAnimeList, refuse(RefusalCode::FieldOutOfRange,
                                                         "MyAnimeList: no authorization code in the reply"));
        const WebQueries web = system_queries();
        finish(ListService::MyAnimeList, connect_mal(*code, login, {web, settings_dir_, stop}));
      },
      wait);
  return mal_login_url(login);
}

void ListLoginJob::paste_mal(std::string pasted) {
  const std::scoped_lock lock(mutex_);
  mal_pasted_ = std::move(pasted);
  browser_wait_.request_stop();
}

void ListLoginJob::cancel() {
  browser_wait_.request_stop();
  thread_.request_stop();
}

void ListLoginJob::disconnect(ListService service) {
  {
    const std::scoped_lock lock(mutex_);
    leaving_.push_back(service);
    if (std::exchange(departing_, true)) return;
  }
  departures_ = background_thread("lists", [this](const std::stop_token&) { write_departures(); });
  if (!departures_.joinable()) write_departures();
}

void ListLoginJob::write_departures() {
  while (true) {
    ListService service{};
    {
      const std::scoped_lock lock(mutex_);
      if (leaving_.empty()) {
        departing_ = false;
        return;
      }
      service = leaving_.front();
      leaving_.erase(leaving_.begin());
    }
    forget_account(service);
  }
}

void ListLoginJob::forget_account(ListService service) {
  std::expected<ListAccounts, Refusal> updated;
  {
    const std::scoped_lock file_lock(file_mutex_);
    updated =
        update_list_accounts(accounts_file_, [&](ListAccounts& accounts) { accounts.of(service).reset(); });
  }
  const std::scoped_lock lock(mutex_);
  if (!updated) {
    state_.failed = service;
    state_.error = login_failure(service, updated.error());
    log_channel("app")->warn("lists: account not kept: {}", updated.error().detail);
    return;
  }
  accounts_ = std::move(*updated);
  ++state_.serial;
}

}  // namespace kirari::app::play
