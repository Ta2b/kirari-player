// L'épisode regardé montré sur Discord (discord_presence.h).
#include "app/play/session/discord_presence.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <format>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "app/play/i18n/i18n.h"
#include "app/play/system/discord_ipc.h"
#include "app/play/system/json_scan.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::chrono::seconds kRejoinEvery{15};  // Discord cherché de nouveau, s'il ne tourne pas
constexpr std::int64_t kDriftMs = 2000;           // un temps qui glisse moins ne vaut pas un envoi
constexpr int kActivityWatching = 3;              // type d'activité « Regarde »
constexpr int kStatusShowsDetails = 2;            // la liste des membres montre la série, pas « Kirari »

std::string lower(std::string_view text) {
  std::string out(text);
  std::ranges::transform(out, out.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

std::string roman(int n) {
  constexpr std::array<std::string_view, 10> kRoman{"",  "i",  "ii",  "iii",  "iv",
                                                    "v", "vi", "vii", "viii", "ix"};
  return n >= 1 && n <= 9 ? std::string(kRoman[static_cast<std::size_t>(n)]) : std::string();
}

bool within_drift(const std::optional<std::int64_t>& a, const std::optional<std::int64_t>& b) {
  if (a.has_value() != b.has_value()) return false;
  return !a || std::llabs(*a - *b) < kDriftMs;
}

// Le même affichage, au glissement du temps près.
bool same_shown(const std::optional<DiscordShown>& a, const std::optional<DiscordShown>& b) {
  if (a.has_value() != b.has_value()) return false;
  return !a || (a->lines == b->lines && within_drift(a->start_ms, b->start_ms) &&
                within_drift(a->end_ms, b->end_ms));
}

long process_id() {
#ifdef _WIN32
  return static_cast<long>(GetCurrentProcessId());
#else
  return static_cast<long>(::getpid());
#endif
}

}  // namespace

bool title_says_season(std::string_view title, int season) {
  const std::string t = lower(title);
  for (const std::string_view word : {"season", "saison", "part ", "cour", "2nd", "3rd", "4th", "5th"})
    if (t.find(word) != std::string::npos) return true;
  // Un mot seul qui vaut le numéro : « Mushoku Tensei II: … », « Oshi no Ko 2 ».
  const std::string number = std::to_string(season);
  const std::string numeral = roman(season);
  std::string word;
  for (const char c : t + " ") {
    if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
      word.push_back(c);
      continue;
    }
    if (!word.empty() && (word == number || (!numeral.empty() && word == numeral))) return true;
    word.clear();
  }
  return false;
}

DiscordLines discord_lines(const std::filesystem::path& file, const std::optional<EpisodeName>& name,
                           const std::optional<AniListSeries>& series, bool paused) {
  DiscordLines lines;
  if (!name) {
    lines.details = core::to_utf8(file.stem());
    if (paused) lines.state = i18n::tr("Paused");
    return lines;
  }
  lines.details = series ? series->title : name->title;
  if (name->season > 1 && !title_says_season(lines.details, name->season))
    lines.state = i18n::tr_format("Season {} · ", name->season);
  lines.state += i18n::tr_format("Episode {}", name->episode);
  if (paused) lines.state += std::string(" · ") + i18n::tr("Paused");
  return lines;
}

std::string discord_activity_command(const std::optional<DiscordShown>& shown, long pid,
                                     std::string_view nonce) {
  std::string activity = "null";
  if (shown) {
    activity = std::format(R"({{"type":{},"status_display_type":{},"details":{})", kActivityWatching,
                           kStatusShowsDetails, json_quoted(shown->lines.details));
    if (!shown->lines.state.empty())
      activity += std::format(R"(,"state":{})", json_quoted(shown->lines.state));
    if (shown->start_ms && shown->end_ms)
      activity += std::format(R"(,"timestamps":{{"start":{},"end":{}}})", *shown->start_ms, *shown->end_ms);
    activity +=
        std::format(R"(,"assets":{{"large_image":{},"large_text":"Kirari"}}}})", json_quoted(kDiscordImage));
  }
  return std::format(R"({{"cmd":"SET_ACTIVITY","args":{{"pid":{},"activity":{}}},"nonce":{}}})", pid,
                     activity, json_quoted(nonce));
}

// --- Le fil qui parle à Discord ---

DiscordPresence::~DiscordPresence() {
  thread_.request_stop();
}

void DiscordPresence::show(std::optional<DiscordShown> shown) {
  {
    const std::scoped_lock lock(mutex_);
    if (same_shown(wanted_, shown)) return;
    wanted_ = std::move(shown);
    asked_ = true;
  }
  if (!thread_.joinable() && wanted_)
    thread_ = std::jthread([this](const std::stop_token& stop) { run(stop); });
  changed_.notify_all();
}

void DiscordPresence::run(const std::stop_token& stop) {
  DiscordIpc discord;
  const std::vector<std::filesystem::path> places = discord_ipc_paths();
  std::optional<std::chrono::steady_clock::time_point> tried;
  long sent = 0;
  const auto log = log_channel("app");
  while (!stop.stop_requested()) {
    std::optional<DiscordShown> wanted;
    bool asked = false;
    {
      std::unique_lock lock(mutex_);
      changed_.wait_for(lock, stop, kRejoinEvery, [this] { return asked_; });
      if (stop.stop_requested()) break;
      wanted = wanted_;
      asked = asked_;
    }
    const auto now = std::chrono::steady_clock::now();
    // Discord rejoint (lancé après Kirari, ou relancé) : l'activité est renvoyée, même inchangée.
    if (!discord.is_open() && wanted && (!tried || now - *tried >= kRejoinEvery)) {
      tried = now;
      if (auto opened = discord.open(kDiscordClientId, places); opened) {
        log->info("Discord rejoint : l'activité y est montrée");
        asked = true;
      } else {
        log->debug("{}", opened.error().detail);
      }
    }
    if (!discord.is_open() || !asked) continue;
    if (auto answer = discord.command(discord_activity_command(wanted, process_id(), std::to_string(++sent)));
        !answer) {
      log->info("{} ; nouvel essai dans {} s", answer.error().detail, kRejoinEvery.count());
      continue;
    }
    const std::scoped_lock lock(mutex_);
    if (same_shown(wanted_, wanted)) asked_ = false;
  }
  if (discord.is_open()) discord.command(discord_activity_command(std::nullopt, process_id(), "fin"));
}

}  // namespace kirari::app::play
