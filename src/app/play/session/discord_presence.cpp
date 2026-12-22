// The episode being watched shown on Discord (discord_presence.h).
#include "app/play/session/discord_presence.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <format>
#include <tuple>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "app/play/i18n/i18n.h"
#include "app/play/system/background_thread.h"
#include "app/play/system/discord_ipc.h"
#include "app/play/system/json_scan.h"
#include "core/log.h"
#include "core/text.h"
#include "core/utf8.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

constexpr std::chrono::seconds kRejoinEvery{15};  // Discord looked for again, if it is not running
constexpr std::int64_t kDriftMs = 2000;           // a time that slides less is not worth a send
constexpr int kActivityWatching = 3;              // "Watching" activity type
constexpr int kStatusShowsDetails = 2;            // the member list shows the series, not "Kirari"
constexpr std::size_t kLoggedAnswerBytes = 200;   // of a refusal, in the log

std::string roman(int n) {
  constexpr std::array<std::string_view, 10> kRoman{"",  "i",  "ii",  "iii",  "iv",
                                                    "v", "vi", "vii", "viii", "ix"};
  return n >= 1 && n <= 9 ? std::string(kRoman[static_cast<std::size_t>(n)]) : std::string();
}

bool within_drift(const std::optional<std::int64_t>& a, const std::optional<std::int64_t>& b) {
  if (a.has_value() != b.has_value()) return false;
  return !a || std::llabs(*a - *b) < kDriftMs;
}

// The same display, apart from the sliding of time.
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
  const std::string t = core::ascii_lower(title);
  // Whole words only: "Encourage" or "Counterpart" say nothing of a season. A single word can also be worth
  // the number: "Mushoku Tensei II: …", "Oshi no Ko 2".
  const std::string number = std::to_string(season);
  const std::string numeral = roman(season);
  std::string word;
  for (const char c : t + " ") {
    if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
      word.push_back(c);
      continue;
    }
    for (const std::string_view says : {"season", "saison", "part", "cour", "2nd", "3rd", "4th", "5th"})
      if (word == says) return true;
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
  lines.state += name->film ? i18n::tr("Movie") : i18n::tr_format("Episode {}", name->episode);
  if (paused) lines.state += std::string(" · ") + i18n::tr("Paused");
  return lines;
}

std::string discord_field(std::string_view text) {
  std::size_t end = 0;
  for (std::size_t i = 0; i < text.size();) {
    const std::size_t length = std::max<std::size_t>(core::utf8_sequence_length(text, i), 1);
    if (i + length > kDiscordFieldBytes) break;
    i += length;
    end = i;
  }
  return std::string(text.substr(0, end));
}

std::string discord_activity_command(const std::optional<DiscordShown>& shown, long pid,
                                     std::string_view nonce) {
  std::string activity = "null";
  if (shown) {
    activity = std::format(R"({{"type":{},"status_display_type":{},"details":{})", kActivityWatching,
                           kStatusShowsDetails, json_quoted(discord_field(shown->lines.details)));
    if (!shown->lines.state.empty())
      activity += std::format(R"(,"state":{})", json_quoted(discord_field(shown->lines.state)));
    if (shown->start_ms && shown->end_ms)
      activity += std::format(R"(,"timestamps":{{"start":{},"end":{}}})", *shown->start_ms, *shown->end_ms);
    activity +=
        std::format(R"(,"assets":{{"large_image":{},"large_text":"Kirari"}}}})", json_quoted(kDiscordImage));
  }
  return std::format(R"({{"cmd":"SET_ACTIVITY","args":{{"pid":{},"activity":{}}},"nonce":{}}})", pid,
                     activity, json_quoted(nonce));
}

// --- The thread that talks to Discord ---

DiscordPresence::DiscordPresence() : DiscordPresence(discord_ipc_paths()) {}

DiscordPresence::DiscordPresence(std::vector<std::filesystem::path> places) : places_(std::move(places)) {}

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
    thread_ = background_thread("discord", [this](const std::stop_token& stop) { run(stop); });
  changed_.notify_all();
}

void DiscordPresence::run(const std::stop_token& stop) {
  DiscordIpc discord;
  std::optional<std::chrono::steady_clock::time_point> tried;
  long sent = 0;
  bool refused = false;  // the last activity sent was refused: not sent again until it changes
  const auto log = log_channel("app");
  while (!stop.stop_requested()) {
    std::optional<DiscordShown> wanted;
    bool asked = false;
    bool check = false;
    {
      std::unique_lock lock(mutex_);
      if (discord.is_open()) {
        // Bounded: Discord closed or restarted is only seen by a send, so the activity is sent again every
        // kRejoinEvery even unchanged, and a lost channel is joined again as the header says.
        check = !changed_.wait_for(lock, stop, kRejoinEvery, [this] { return asked_; }) && !refused;
      } else if (!wanted_) {
        // Nothing to show and no channel: nothing to do until playback shows something.
        changed_.wait(lock, stop, [this] { return wanted_.has_value(); });
      } else {
        // No channel: asked_ stays true until a send succeeds, so it cannot wake this wait, or the thread
        // would spin on a full core; Discord is only looked for again at the next attempt.
        const auto due = tried ? *tried + kRejoinEvery : std::chrono::steady_clock::now();
        changed_.wait_until(lock, stop, due, [] { return false; });
      }
      if (stop.stop_requested()) break;
      wanted = wanted_;
      asked = asked_ || (check && wanted_.has_value());
      if (asked_) refused = false;
    }
    const auto now = std::chrono::steady_clock::now();
    // Discord joined (started after Kirari, or restarted): the activity is sent again, even unchanged.
    if (!discord.is_open() && wanted && (!tried || now - *tried >= kRejoinEvery)) {
      tried = now;
      if (auto opened = discord.open(kDiscordClientId, places_); opened) {
        log->info("Discord joined: the activity is shown there");
        asked = true;
      } else {
        log->debug("{}", opened.error().detail);
      }
    }
    if (!discord.is_open() || !asked) continue;
    const auto answer =
        discord.command(discord_activity_command(wanted, process_id(), std::to_string(++sent)));
    if (!answer) {
      log->info("{}; retrying in {} s", answer.error().detail, kRejoinEvery.count());
      continue;
    }
    if (json_string(*answer, "evt") == "ERROR") {
      // Refused (a field too long, a rate limit): said once in the log, not sent again until it changes.
      if (!refused) log->info("Discord refused the activity: {}", answer->substr(0, kLoggedAnswerBytes));
      refused = true;
    }
    const std::scoped_lock lock(mutex_);
    if (same_shown(wanted_, wanted)) asked_ = false;
  }
  if (discord.is_open())
    std::ignore = discord.command(discord_activity_command(std::nullopt, process_id(), "end"));
}

}  // namespace kirari::app::play
