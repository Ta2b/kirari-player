// libass library (ass_library.h): its messages to the "subs" channel, attached fonts.
#include "subs/ass_library.h"

#include <array>
#include <cstdarg>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>

#include <ass/ass.h>
#include <spdlog/logger.h>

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

void forward_message(int level, const char* format, va_list args, void* data) {
  auto* log = static_cast<spdlog::logger*>(data);
  if (!log->should_log(level_of(level))) return;
  std::array<char, 1024> text{};
  if (std::vsnprintf(text.data(), text.size(), format, args) < 0) return;
  // libass ends its messages with a line feed: without trimming, a blank line follows each one in the log.
  std::string_view message(text.data());
  while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) message.remove_suffix(1);
  log->log(level_of(level), "libass: {}", message);
}

}  // namespace

void AssLibrary::Free::operator()(ass_library* library) const {
  ass_library_done(library);
}

AssLibrary::AssLibrary(std::shared_ptr<spdlog::logger> log, std::unique_ptr<ass_library, Free> library)
    : log_(std::move(log)), library_(std::move(library)) {}

std::expected<AssLibrary, Refusal> AssLibrary::create() {
  std::shared_ptr<spdlog::logger> log = make_logger();
  std::unique_ptr<ass_library, Free> library(ass_library_init());
  if (library == nullptr) return std::unexpected(Refusal{RefusalCode::LibassFailed, "ass_library_init"});
  ass_set_message_cb(library.get(), forward_message, log.get());
  // Fonts from the scripts' [Fonts] sections: attached at reading, like mpv (embeddedfonts=yes by default).
  // Without this libass decodes them then drops them.
  ass_set_extract_fonts(library.get(), 1);
  return AssLibrary(std::move(log), std::move(library));
}

std::expected<void, Refusal> AssLibrary::add_font(std::string_view name, std::span<const std::byte> data) {
  if (name.empty() || data.empty() || data.size() > kMaxFontBytes) {
    return std::unexpected(Refusal{RefusalCode::FieldOutOfRange,
                                   std::format("attached font \"{}\": {} bytes", name, data.size())});
  }
  const std::string terminated(name);  // libass expects a zero-terminated string
  ass_add_font(library_.get(), terminated.c_str(), reinterpret_cast<const char*>(data.data()),
               static_cast<int>(data.size()));
  log_->debug("attached font \"{}\", {} bytes", name, data.size());
  return {};
}

}  // namespace kirari::subs
