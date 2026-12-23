// libass library: messages to the log (the repeated ones counted), fonts from attachments. It must outlive
// the tracks and renderers created with it.
#pragma once

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <string_view>

#include "core/types.h"

struct ass_library;

namespace kirari::subs {

// Maximum size of an attached font.
inline constexpr std::size_t kMaxFontBytes = std::size_t{64} << 20;

class AssLibrary {
 public:
  static std::expected<AssLibrary, Refusal> create();
  AssLibrary(AssLibrary&& other) noexcept;
  AssLibrary(const AssLibrary&) = delete;
  AssLibrary& operator=(const AssLibrary&) = delete;
  AssLibrary& operator=(AssLibrary&&) = delete;
  ~AssLibrary();

  // Font from a Matroska attachment. libass copies it; renderers find it by its family name from their next
  // image on. Refused: empty name, empty data or beyond kMaxFontBytes.
  std::expected<void, Refusal> add_font(std::string_view name, std::span<const std::byte> data);

  ass_library* get() const { return library_.get(); }

 private:
  struct Free {
    void operator()(ass_library* library) const;
  };
  class Messages;
  AssLibrary(std::unique_ptr<Messages> messages, std::unique_ptr<ass_library, Free> library);

  std::unique_ptr<Messages> messages_;  // receives libass's: outlives library_
  std::unique_ptr<ass_library, Free> library_;
};

}  // namespace kirari::subs
