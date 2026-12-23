// libass library (ass_library.h): its messages to the "subs" channel, attached fonts.
#include "subs/ass_library.h"

#include <array>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <format>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ass/ass.h>
#include <spdlog/logger.h>

#include "core/error_folder.h"
#include "subs/log.h"

namespace kirari::subs {
namespace {

// libass levels: 0 fatal, 1 error, 2 warning, 4 info, 6 detail, 7 debug.
spdlog::level::level_enum level_of(int libass_level) {
  if (libass_level <= 1) return spdlog::level::err;
  if (libass_level <= 3) return spdlog::level::warn;
  if (libass_level <= 5) return spdlog::level::debug;
  return spdlog::level::trace;
}

}  // namespace

// libass's messages on their way to the log. A glyph no font carries is said at each image it is on, by
// whichever rendering thread meets it.
class AssLibrary::Messages {
 public:
  explicit Messages(std::shared_ptr<spdlog::logger> log) : log_(std::move(log)) {}
  Messages(const Messages&) = delete;
  Messages& operator=(const Messages&) = delete;
  Messages(Messages&&) = delete;
  Messages& operator=(Messages&&) = delete;
  ~Messages() {
    for (const std::string& line : folder_.take_counts()) log_->warn("{}", line);
  }

  static void forward(int libass_level, const char* format, va_list args, void* messages) {
    static_cast<Messages*>(messages)->write(level_of(libass_level), format, args);
  }

  spdlog::logger& log() { return *log_; }

 private:
  void write(spdlog::level::level_enum level, const char* format, va_list args) {
    if (!log_->should_log(level)) return;
    std::array<char, 1024> text{};
    if (std::vsnprintf(text.data(), text.size(), format, args) < 0) return;
    // libass ends its messages with a line feed: without trimming, a blank line follows each one in the log.
    std::string_view message(text.data());
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) message.remove_suffix(1);
    if (level < spdlog::level::warn) {  // --log-debug wants them all
      log_->log(level, "libass: {}", message);
      return;
    }
    std::vector<std::string> lines;
    {
      const std::scoped_lock lock(mutex_);
      lines = folder_.push(message, std::chrono::steady_clock::now());
    }
    for (const std::string& line : lines) log_->log(level, "{}", line);
  }

  std::shared_ptr<spdlog::logger> log_;
  std::mutex mutex_;
  ErrorFolder folder_{"libass: "};  // under mutex_
};

void AssLibrary::Free::operator()(ass_library* library) const {
  ass_library_done(library);
}

AssLibrary::AssLibrary(std::unique_ptr<Messages> messages, std::unique_ptr<ass_library, Free> library)
    : messages_(std::move(messages)), library_(std::move(library)) {}
AssLibrary::AssLibrary(AssLibrary&&) noexcept = default;
AssLibrary::~AssLibrary() = default;

std::expected<AssLibrary, Refusal> AssLibrary::create() {
  auto messages = std::make_unique<Messages>(make_logger());
  std::unique_ptr<ass_library, Free> library(ass_library_init());
  if (library == nullptr) return std::unexpected(Refusal{RefusalCode::LibassFailed, "ass_library_init"});
  ass_set_message_cb(library.get(), &Messages::forward, messages.get());
  // Fonts from the scripts' [Fonts] sections: attached at reading, like mpv (embeddedfonts=yes by default).
  // Without this libass decodes them then drops them.
  ass_set_extract_fonts(library.get(), 1);
  return AssLibrary(std::move(messages), std::move(library));
}

std::expected<void, Refusal> AssLibrary::add_font(std::string_view name, std::span<const std::byte> data) {
  if (name.empty() || data.empty() || data.size() > kMaxFontBytes) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange,
                                   std::format("attached font \"{}\": {} bytes", name, data.size())});
  }
  const std::string terminated(name);  // libass expects a zero-terminated string
  ass_add_font(library_.get(), terminated.c_str(), reinterpret_cast<const char*>(data.data()),
               static_cast<int>(data.size()));
  messages_->log().debug("attached font \"{}\", {} bytes", name, data.size());
  return {};
}

}  // namespace kirari::subs
