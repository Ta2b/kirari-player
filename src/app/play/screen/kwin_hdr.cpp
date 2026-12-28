// The HDR switch of KDE Plasma (kwin_hdr.h).
#include "app/play/screen/kwin_hdr.h"

#include <chrono>
#include <filesystem>
#include <stop_token>
#include <utility>

#include <SDL3/SDL_video.h>

#include "app/play/engines/engine_tools.h"
#include "app/play/screen/wayland_output.h"
#include "app/play/system/json_scan.h"
#include "core/log.h"
#include "core/process.h"

namespace kirari::app::play {
namespace {

constexpr std::string_view kDesktop = "kwin:";

// The connector of a screen of ours; empty for another desktop's.
std::string_view connector_of(const HdrScreen& screen) {
  const std::string_view monitor = screen.monitor;
  return monitor.starts_with(kDesktop) ? monitor.substr(kDesktop.size()) : std::string_view();
}

std::optional<std::string> run_doctor(const std::filesystem::path& program,
                                      const std::vector<std::string>& args) {
  // It answers in a fraction of a second; a switch waits for the screen, which can take seconds to follow.
  constexpr std::chrono::seconds kLimit{10};
  std::string output;
  const auto exit = core::run_process(
      {.program = program, .args = args, .timeout = kLimit, .working_dir = {}},
      [&](std::string_view line) {
        output += line;
        output += '\n';
      },
      std::stop_token());
  if (exit && exit->kind == core::ExitKind::Exited && exit->code == 0) return output;
  log_channel("app")->warn("system HDR: kscreen-doctor: {}",
                           exit ? core::describe(*exit) : exit.error().detail);
  return std::nullopt;
}

}  // namespace

std::optional<HdrScreen> kwin_hdr_screen(std::string_view json, std::string_view connector) {
  if (connector.empty()) return std::nullopt;
  // The modes of an output carry a "name" too: only the output says whether it is "connected".
  constexpr std::string_view kName = "\"name\"";
  for (std::size_t at = json.find(kName); at != std::string_view::npos; at = json.find(kName, at + 1)) {
    if (json_string(json.substr(at), "name") != connector) continue;
    const std::string_view output = json_enclosing_object(json, at);
    if (!json_bool(output, "connected")) continue;
    const std::optional<bool> hdr = json_bool(output, "hdr");
    return HdrScreen{
        .monitor = std::string(kDesktop) + std::string(connector),
        .supported = hdr.has_value(),
        .active = hdr.value_or(false),
        .before = json_bool(output, "wcg").value_or(false) ? std::string(kKwinWasWide) : std::string()};
  }
  return std::nullopt;
}

std::vector<std::string> kwin_hdr_args(const HdrScreen& screen, bool on) {
  const std::string_view connector = connector_of(screen);
  if (connector.empty()) return {};
  const std::string output = "output." + std::string(connector);
  const std::string state = on ? ".enable" : ".disable";
  std::vector<std::string> args{output + ".hdr" + state};
  if (screen.before != kKwinWasWide) args.push_back(output + ".wcg" + state);
  return args;
}

HdrSystem kwin_hdr_system(const KscreenDoctor& doctor) {
  if (!doctor) return {};
  const auto read = [doctor](std::string_view connector) -> std::optional<HdrScreen> {
    if (connector.empty()) return std::nullopt;
    const std::optional<std::string> json = doctor({"--json"});
    return json ? kwin_hdr_screen(*json, connector) : std::nullopt;
  };
  return {.screen = [read](SDL_Window*, const std::string& connector) { return read(connector); },
          .set = [doctor, read](const HdrScreen& screen, bool on,
                                std::optional<HdrApi>) -> std::optional<HdrApi> {
            const std::string_view connector = connector_of(screen);
            const std::optional<HdrScreen> now = read(connector);
            if (!now) return std::nullopt;
            // Already there: turned off by hand since, and the wide gamut is then the person's choice.
            if (now->active == on) return HdrApi::Desktop;
            if (!doctor(kwin_hdr_args(screen, on))) return std::nullopt;
            // It exits with 0 even when KWin refuses the configuration: the state read again says it.
            const std::optional<HdrScreen> after = read(connector);
            return after && after->active == on ? std::optional(HdrApi::Desktop) : std::nullopt;
          },
          .connector = [](SDL_Window* window) { return wayland_connector(SDL_GetDisplayForWindow(window)); }};
}

HdrSystem kwin_hdr_system() {
  const std::optional<std::filesystem::path> program = system_tool("kscreen-doctor");
  if (!program) return {};
  return kwin_hdr_system(
      [program = *program](const std::vector<std::string>& args) { return run_doctor(program, args); });
}

}  // namespace kirari::app::play
