// The HDR switch of GNOME (mutter_hdr.h).
#include "app/play/screen/mutter_hdr.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/screen/wayland_output.h"
#include "app/play/system/sd_bus.h"
#include "core/charconv.h"
#include "core/log.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kDesktop = "mutter:";

// The connector of a screen of ours; empty for another desktop's.
std::string_view connector_of(const HdrScreen& screen) {
  const std::string_view monitor = screen.monitor;
  return monitor.starts_with(kDesktop) ? monitor.substr(kDesktop.size()) : std::string_view();
}

template <class Monitors>
auto monitor_at(Monitors& monitors, std::string_view connector) {
  return std::ranges::find(monitors, connector, &MutterMonitor::connector);
}

#if defined(__linux__)

// --- The session bus ---

constexpr const char* kService = "org.gnome.Mutter.DisplayConfig";
constexpr const char* kPath = "/org/gnome/Mutter/DisplayConfig";

// One conversation with Mutter. Every read or write past the first refusal does nothing: `ok` says it at the
// end.
class Mutter {
 public:
  Mutter() {
    if (!sd_.load() || sd_.open_user(&bus_) < 0) bus_ = nullptr;
  }
  ~Mutter() {
    if (bus_ != nullptr) sd_.flush_close_unref(bus_);
  }
  Mutter(const Mutter&) = delete;
  Mutter& operator=(const Mutter&) = delete;

  std::optional<MutterState> read() {
    const Message reply = call(request("GetCurrentState"));
    if (!reply) return std::nullopt;
    in_ = reply.get();
    ok_ = true;
    MutterState state;
    take("u", &state.serial);
    each('a', "((ssss)a(siiddada{sv})a{sv})", [&] { state.monitors.push_back(read_monitor()); });
    each('a', "(iiduba(ssss)a{sv})", [&] { state.logical.push_back(read_logical()); });
    std::optional<std::uint32_t> layout;
    bool settable = false;
    properties([&](std::string_view key, std::string_view type) {
      if (key == "layout-mode" && type == "u") return take_into(layout);
      if (key == "supports-changing-layout-mode" && type == "b") return take_into(settable);
      return false;
    });
    if (settable) state.layout_mode = layout;
    if (ok_) return state;
    log_channel("app")->warn("system HDR: Mutter's display state does not read");
    return std::nullopt;
  }

  bool apply(const MutterState& state) {
    constexpr std::uint32_t kTemporary = 1;
    const Message message = request("ApplyMonitorsConfig");
    if (!message) return false;
    out_ = message.get();
    ok_ = true;
    put("uu", state.serial, kTemporary);
    inside('a', "(iiduba(ssa{sv}))", [&] {
      for (const MutterLogicalMonitor& logical : state.logical) write_logical(state, logical);
    });
    inside('a', "{sv}", [&] {
      if (state.layout_mode) put("{sv}", "layout-mode", "u", *state.layout_mode);
      if (std::ranges::any_of(state.monitors, &MutterMonitor::for_lease)) write_leases(state);
    });
    if (!ok_) {
      log_channel("app")->warn("system HDR: the configuration for Mutter could not be written");
      return false;
    }
    return call(message) != nullptr;
  }

 private:
  using Message = std::shared_ptr<SdBus::Message>;

  Message own(SdBus::Message* message) {
    return {message, [this](SdBus::Message* m) {
              if (m != nullptr) sd_.message_unref(m);
            }};
  }

  Message request(const char* method) {
    if (bus_ == nullptr) return nullptr;
    SdBus::Message* message = nullptr;
    if (sd_.message_new_method_call(bus_, &message, kService, kPath, kService, method) < 0) return nullptr;
    sd_.message_set_auto_start(message, 0);
    return own(message);
  }

  Message call(const Message& message) {
    if (!message) return nullptr;
    constexpr std::chrono::microseconds kLimit = std::chrono::seconds(10);  // a switch waits for the screen
    SdBus::Error error;
    SdBus::Message* reply = nullptr;
    const int r = sd_.call(bus_, message.get(), static_cast<std::uint64_t>(kLimit.count()), &error, &reply);
    if (r < 0)
      log_channel("app")->warn("system HDR: Mutter refuses ({})",
                               error.message != nullptr ? error.message : "no answer");
    sd_.error_free(&error);
    return r < 0 ? nullptr : own(reply);
  }

  // --- Reading ---

  template <class... Into>
  void take(const char* types, Into*... into) {
    ok_ = ok_ && sd_.message_read(in_, types, into...) > 0;
  }
  std::string take_string() {
    const char* text = nullptr;
    take("s", &text);
    return ok_ && text != nullptr ? text : std::string();
  }
  bool take_bool() {
    int value = 0;  // sd-bus writes a boolean as an int
    take("b", &value);
    return value != 0;
  }
  bool take_into(std::optional<std::uint32_t>& into) {
    std::uint32_t value = 0;
    take("u", &value);
    into = value;
    return true;
  }
  bool take_into(bool& into) {
    into = take_bool();
    return true;
  }
  void skip(const char* types) { ok_ = ok_ && sd_.message_skip(in_, types) >= 0; }

  // The body runs inside the container, then the container is left.
  template <class Body>
  void enter(char kind, const char* contents, Body body) {
    ok_ = ok_ && sd_.message_enter_container(in_, kind, contents) > 0;
    if (ok_) body();
    ok_ = ok_ && sd_.message_exit_container(in_) >= 0;
  }
  // The body runs once per element of the array.
  template <class Body>
  void each(char kind, const char* contents, Body body) {
    enter(kind, contents, [&] {
      char type = 0;
      while (ok_ && sd_.message_peek_type(in_, &type, nullptr) > 0) body();
    });
  }
  // take(key, type) reads the value and returns true, or leaves it and returns false.
  template <class Take>
  void properties(Take take_value) {
    each('a', "{sv}", [&] {
      enter('e', "sv", [&] {
        const std::string key = take_string();
        char kind = 0;
        const char* type = nullptr;
        ok_ = ok_ && sd_.message_peek_type(in_, &kind, &type) > 0 && type != nullptr;
        if (!ok_) return;
        enter('v', type, [&] {
          if (!take_value(std::string_view(key), std::string_view(type))) skip(type);
        });
      });
    });
  }

  MutterMonitor read_monitor() {
    MutterMonitor out;
    enter('r', "(ssss)a(siiddada{sv})a{sv}", [&] {
      enter('r', "ssss", [&] {
        out.connector = take_string();
        out.vendor = take_string();
        out.product = take_string();
        out.serial = take_string();
      });
      each('a', "(siiddada{sv})", [&] {
        enter('r', "siiddada{sv}", [&] {
          const std::string id = take_string();
          skip("iiddad");
          bool current = false;
          properties([&](std::string_view key, std::string_view type) {
            return key == "is-current" && type == "b" && take_into(current);
          });
          if (current) out.mode = id;
        });
      });
      properties([&](std::string_view key, std::string_view type) {
        if (key == "color-mode" && type == "u") return take_into(out.color_mode);
        if (key == "rgb-range" && type == "u") return take_into(out.rgb_range);
        if (key == "is-underscanning" && type == "b") return take_into(out.underscanning);
        if (key == "is-for-lease" && type == "b") return take_into(out.for_lease);
        if (key != "supported-color-modes" || type != "au") return false;
        each('a', "u", [&] {
          std::uint32_t mode = 0;
          take("u", &mode);
          out.color_modes.push_back(mode);
        });
        return true;
      });
    });
    return out;
  }

  MutterLogicalMonitor read_logical() {
    MutterLogicalMonitor out;
    enter('r', "iiduba(ssss)a{sv}", [&] {
      take("iidu", &out.x, &out.y, &out.scale, &out.transform);
      out.primary = take_bool();
      each('a', "(ssss)", [&] {
        enter('r', "ssss", [&] {
          out.connectors.push_back(take_string());
          skip("sss");
        });
      });
      skip("a{sv}");
    });
    return out;
  }

  // --- Writing ---

  template <class... Values>
  void put(const char* types, Values... values) {
    ok_ = ok_ && sd_.message_append(out_, types, values...) >= 0;
  }
  template <class Body>
  void inside(char kind, const char* contents, Body body) {
    ok_ = ok_ && sd_.message_open_container(out_, kind, contents) >= 0;
    if (ok_) body();
    ok_ = ok_ && sd_.message_close_container(out_) >= 0;
  }

  void write_logical(const MutterState& state, const MutterLogicalMonitor& logical) {
    inside('r', "iiduba(ssa{sv})", [&] {
      put("iidub", logical.x, logical.y, logical.scale, logical.transform, logical.primary ? 1 : 0);
      inside('a', "(ssa{sv})", [&] {
        for (const std::string& connector : logical.connectors) {
          const auto monitor = monitor_at(state.monitors, connector);
          // A monitor left out would be turned off.
          ok_ = ok_ && monitor != state.monitors.end() && !monitor->mode.empty();
          if (ok_) write_monitor(*monitor);
        }
      });
    });
  }

  void write_monitor(const MutterMonitor& monitor) {
    inside('r', "ssa{sv}", [&] {
      put("ss", monitor.connector.c_str(), monitor.mode.c_str());
      inside('a', "{sv}", [&] {
        if (monitor.color_mode) put("{sv}", "color-mode", "u", *monitor.color_mode);
        if (monitor.rgb_range) put("{sv}", "rgb-range", "u", *monitor.rgb_range);
        if (monitor.underscanning) put("{sv}", "underscanning", "b", 1);
      });
    });
  }

  void write_leases(const MutterState& state) {
    inside('e', "sv", [&] {
      put("s", "monitors-for-lease");
      inside('v', "a(ssss)", [&] {
        inside('a', "(ssss)", [&] {
          for (const MutterMonitor& monitor : state.monitors) {
            if (monitor.for_lease)
              put("(ssss)", monitor.connector.c_str(), monitor.vendor.c_str(), monitor.product.c_str(),
                  monitor.serial.c_str());
          }
        });
      });
    });
  }

  SdBus sd_;
  SdBus::Bus* bus_ = nullptr;
  SdBus::Message* in_ = nullptr;
  SdBus::Message* out_ = nullptr;
  bool ok_ = false;
};

#endif

}  // namespace

// --- The rules ---

std::optional<HdrScreen> mutter_hdr_screen(const MutterState& state, std::string_view connector) {
  const auto monitor = monitor_at(state.monitors, connector);
  if (connector.empty() || monitor == state.monitors.end()) return std::nullopt;
  return HdrScreen{
      .monitor = std::string(kDesktop) + std::string(connector),
      .supported = monitor->color_mode && std::ranges::contains(monitor->color_modes, kMutterBt2100),
      .active = monitor->color_mode == kMutterBt2100,
      .before = std::to_string(monitor->color_mode.value_or(0))};
}

std::optional<MutterState> mutter_with_hdr(MutterState state, const HdrScreen& screen, bool on) {
  const auto monitor = monitor_at(state.monitors, connector_of(screen));
  if (monitor == state.monitors.end()) return std::nullopt;
  const auto before = static_cast<std::uint32_t>(std::max(core::parse_int(screen.before).value_or(0), 0));
  const std::uint32_t mode = on ? kMutterBt2100 : before;
  if (!std::ranges::contains(monitor->color_modes, mode)) return std::nullopt;
  monitor->color_mode = mode;
  return state;
}

// --- The switch ---

HdrSystem mutter_hdr_system(const MutterDisplays& displays) {
  if (!displays.read || !displays.apply) return {};
  return {
      .screen = [displays](SDL_Window*, const std::string& connector) -> std::optional<HdrScreen> {
        if (connector.empty()) return std::nullopt;
        const std::optional<MutterState> state = displays.read();
        return state ? mutter_hdr_screen(*state, connector) : std::nullopt;
      },
      .set = [displays](const HdrScreen& screen, bool on, std::optional<HdrApi>) -> std::optional<HdrApi> {
        // Twice: Mutter refuses a state read before a change of the monitors (its serial).
        for (int attempt = 0; attempt < 2; ++attempt) {
          std::optional<MutterState> state = displays.read();
          if (!state) return std::nullopt;
          const std::optional<HdrScreen> now = mutter_hdr_screen(*state, connector_of(screen));
          if (!now) return std::nullopt;
          if (now->active == on) return HdrApi::Desktop;
          const std::optional<MutterState> switched = mutter_with_hdr(std::move(*state), screen, on);
          if (!switched) return std::nullopt;
          if (displays.apply(*switched)) return HdrApi::Desktop;
        }
        return std::nullopt;
      },
      .connector = [](SDL_Window* window) { return wayland_connector(SDL_GetDisplayForWindow(window)); }};
}

HdrSystem mutter_hdr_system() {
#if defined(__linux__)
  return mutter_hdr_system({.read = [] { return Mutter().read(); },
                            .apply = [](const MutterState& state) { return Mutter().apply(state); }});
#else
  return {};
#endif
}

}  // namespace kirari::app::play
