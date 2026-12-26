// What the player takes from sd-bus (libsystemd.so.0), loaded at run time: a system without systemd goes
// without what uses it (the sleep announcement, sleep_notice.h; GNOME's HDR, mutter_hdr.h).
#pragma once

#if defined(__linux__)

#include <cstdint>

namespace kirari::app::play {

// The names and the signatures of <systemd/sd-bus.h>, which the build does not need.
struct SdBus {
  using Bus = void;
  using Message = void;
  using Slot = void;
  struct Error {
    const char* name = nullptr;
    const char* message = nullptr;
    int need_free = 0;
  };
  using Handler = int (*)(Message*, void*, Error*);
  int (*open_system)(Bus**) = nullptr;
  int (*open_user)(Bus**) = nullptr;
  Bus* (*flush_close_unref)(Bus*) = nullptr;
  int (*match_signal)(Bus*, Slot**, const char*, const char*, const char*, const char*, Handler,
                      void*) = nullptr;
  int (*call_method)(Bus*, const char*, const char*, const char*, const char*, Error*, Message**, const char*,
                     ...) = nullptr;
  int (*call)(Bus*, Message*, std::uint64_t timeout_us, Error*, Message**) = nullptr;
  int (*message_new_method_call)(Bus*, Message**, const char*, const char*, const char*,
                                 const char*) = nullptr;
  int (*message_set_auto_start)(Message*, int) = nullptr;
  int (*message_append)(Message*, const char*, ...) = nullptr;
  int (*message_open_container)(Message*, char, const char*) = nullptr;
  int (*message_close_container)(Message*) = nullptr;
  int (*message_read)(Message*, const char*, ...) = nullptr;
  int (*message_enter_container)(Message*, char, const char*) = nullptr;
  int (*message_exit_container)(Message*) = nullptr;
  int (*message_peek_type)(Message*, char*, const char**) = nullptr;
  int (*message_skip)(Message*, const char*) = nullptr;
  Message* (*message_unref)(Message*) = nullptr;
  int (*process)(Bus*, Message**) = nullptr;
  int (*get_fd)(Bus*) = nullptr;
  int (*get_events)(Bus*) = nullptr;
  void (*error_free)(Error*) = nullptr;
  void* library = nullptr;

  SdBus() = default;
  SdBus(const SdBus&) = delete;
  SdBus& operator=(const SdBus&) = delete;
  ~SdBus();

  // False without the library or one of its functions: nothing may then be called.
  bool load();
};

}  // namespace kirari::app::play

#endif
