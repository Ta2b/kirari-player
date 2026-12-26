// Loading sd-bus (sd_bus.h).
#include "app/play/system/sd_bus.h"

#if defined(__linux__)

#include <dlfcn.h>
#include <type_traits>

namespace kirari::app::play {

bool SdBus::load() {
  library = dlopen("libsystemd.so.0", RTLD_NOW | RTLD_LOCAL);
  if (library == nullptr) return false;
  const auto get = [&](auto& into, const char* name) {
    into = reinterpret_cast<std::remove_reference_t<decltype(into)>>(dlsym(library, name));
    return into != nullptr;
  };
  return get(open_system, "sd_bus_open_system") && get(open_user, "sd_bus_open_user") &&
         get(flush_close_unref, "sd_bus_flush_close_unref") && get(match_signal, "sd_bus_match_signal") &&
         get(call_method, "sd_bus_call_method") && get(call, "sd_bus_call") &&
         get(message_new_method_call, "sd_bus_message_new_method_call") &&
         get(message_set_auto_start, "sd_bus_message_set_auto_start") &&
         get(message_append, "sd_bus_message_append") &&
         get(message_open_container, "sd_bus_message_open_container") &&
         get(message_close_container, "sd_bus_message_close_container") &&
         get(message_read, "sd_bus_message_read") &&
         get(message_enter_container, "sd_bus_message_enter_container") &&
         get(message_exit_container, "sd_bus_message_exit_container") &&
         get(message_peek_type, "sd_bus_message_peek_type") && get(message_skip, "sd_bus_message_skip") &&
         get(message_unref, "sd_bus_message_unref") && get(process, "sd_bus_process") &&
         get(get_fd, "sd_bus_get_fd") && get(get_events, "sd_bus_get_events") &&
         get(error_free, "sd_bus_error_free");
}

SdBus::~SdBus() {
  if (library != nullptr) dlclose(library);
}

}  // namespace kirari::app::play

#endif
