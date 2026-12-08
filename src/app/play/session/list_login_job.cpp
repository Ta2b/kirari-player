// La connexion d'un compte depuis le menu (list_login_job.h).
#include "app/play/session/list_login_job.h"

#include <expected>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/list_client.h"
#include "app/play/system/background_thread.h"
#include "app/play/system/loopback_http.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

// La page que le navigateur montre au retour de MyAnimeList : Kirari reprend la main, et le menu dit si la
// connexion a abouti (la page part avant l'échange du code).
constexpr std::string_view kReturnPage =
    "<!doctype html><meta charset=utf-8><title>Kirari</title>"
    "<body style=\"font-family:sans-serif;background:#111;color:#eee;text-align:center;padding-top:20vh\">"
    "<h1>Kirari</h1><p>Back to Kirari. You can close this tab.</p></body>";

// Ce que le menu dit d'une connexion refusée ; le détail, en français, va au journal.
std::string login_failure(ListService service, const Refusal& refusal) {
  if (signed_out(refusal)) return i18n::tr("the service refused the key; connect again");
  if (refusal.code == RefusalCode::FieldOutOfRange)
    return service == ListService::AniList ? i18n::tr("this is not the code AniList shows")
                                           : i18n::tr("this address has no answer from MyAnimeList");
  if (refusal.code == RefusalCode::LibraryUnavailable) return i18n::tr("curl was not found on this computer");
  if (refusal.code == RefusalCode::FileUnwritable) return i18n::tr("the key could not be saved");
  return i18n::tr("the service did not answer (Internet connection?)");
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

// --- Connexions ---

void ListLoginJob::launch(ListService service, std::function<void(const std::stop_token&)> work,
                          std::optional<std::stop_source> browser) {
  browser_wait_.request_stop();
  thread_ = {};  // l'essai précédent, arrêté : il ne fait plus que rendre la main
  {
    const std::scoped_lock lock(mutex_);
    state_.busy = service;
    state_.failed.reset();
    state_.error.clear();
    state_.waiting_browser = browser.has_value();
    mal_pasted_.reset();
    if (browser) browser_wait_ = *browser;
  }
  thread_ = background_thread("listes", std::move(work));
  if (!thread_.joinable())
    finish(service, std::unexpected(Refusal{RefusalCode::ThreadUnavailable, "fil refusé"}));
}

void ListLoginJob::finish(ListService service, std::expected<ListAccount, Refusal> found) {
  const std::scoped_lock lock(mutex_);
  state_.busy.reset();
  state_.waiting_browser = false;
  if (!found) {
    if (found.error().code == RefusalCode::Cancelled) return;
    state_.failed = service;
    state_.error = login_failure(service, found.error());
    log_channel("app")->warn("listes : connexion à {} refusée : {}", service_key(service),
                             found.error().detail);
    return;
  }
  ListAccounts updated = read_list_accounts(accounts_file_);
  updated.of(service) = std::move(*found);
  if (auto saved = save_list_accounts(accounts_file_, updated); !saved) {
    state_.failed = service;
    state_.error = login_failure(service, saved.error());
    log_channel("app")->warn("listes : compte non gardé : {}", saved.error().detail);
    return;
  }
  accounts_ = std::move(updated);
  ++state_.serial;
  log_channel("app")->info("listes : connecté à {}", service_key(service));
}

void ListLoginJob::paste_anilist(std::string pasted) {
  launch(ListService::AniList, [this, pasted = std::move(pasted)](const std::stop_token& stop) {
    finish(ListService::AniList, connect_anilist(pasted, settings_dir_, stop));
  });
}

std::string ListLoginJob::start_mal() {
  const MalLogin login = new_mal_login();
  // Pas const : le lambda mutable qui la copie l'arrête (request_stop), ce que MSVC refuse sur un const.
  std::stop_source wait;  // NOLINT(misc-const-correctness)
  launch(
      ListService::MyAnimeList,
      [this, login, wait](const std::stop_token& stop) {
        const std::stop_callback forward(stop, [wait]() mutable { wait.request_stop(); });
        auto back = await_loopback_return(kMalRedirectPort, kMalRedirectPath, kReturnPage, wait.get_token());
        std::optional<std::string> pasted;
        {
          const std::scoped_lock lock(mutex_);
          state_.waiting_browser = false;
          pasted = std::exchange(mal_pasted_, std::nullopt);
        }
        if (stop.stop_requested())
          return finish(ListService::MyAnimeList, refuse(RefusalCode::Cancelled, ""));
        // Le port pris ou l'attente arrêtée par un collage : l'adresse collée tient lieu de retour.
        const std::string returned = back ? *back : pasted.value_or(std::string());
        if (!back && !pasted) return finish(ListService::MyAnimeList, std::unexpected(back.error()));
        const auto code = mal_returned_code(returned, login);
        if (!code)
          return finish(ListService::MyAnimeList,
                        refuse(RefusalCode::FieldOutOfRange,
                               "MyAnimeList : pas de code d'autorisation dans le retour"));
        finish(ListService::MyAnimeList, connect_mal(*code, login, settings_dir_, stop));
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
  const std::scoped_lock lock(mutex_);
  ListAccounts updated = read_list_accounts(accounts_file_);
  updated.of(service).reset();
  if (auto saved = save_list_accounts(accounts_file_, updated); !saved) {
    state_.failed = service;
    state_.error = login_failure(service, saved.error());
    log_channel("app")->warn("listes : compte non gardé : {}", saved.error().detail);
    return;
  }
  accounts_ = std::move(updated);
  ++state_.serial;
}

}  // namespace kirari::app::play
