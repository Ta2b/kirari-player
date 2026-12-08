// Le HDR de Windows le temps de la lecture (windows_hdr.h).
#include "app/play/screen/windows_hdr.h"

#include <fstream>
#include <span>
#include <system_error>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/file_sync.h"
#include "core/log.h"
#include "core/utf8_path.h"

#if defined(_WIN32)
#include "app/play/screen/windows_display.h"
#endif

namespace kirari::app::play {

// --- La règle ---

HdrMove hdr_move(bool wanted, const std::optional<std::string>& switched,
                 const std::optional<HdrScreen>& here) {
  const bool elsewhere = switched && (!here || here->monitor != *switched);
  const bool turn_on = wanted && here && here->supported && !here->active && (!switched || elsewhere);
  if (switched && (!wanted || elsewhere)) return turn_on ? HdrMove::Swap : HdrMove::Restore;
  return turn_on ? HdrMove::TurnOn : HdrMove::None;
}

std::filesystem::path hdr_marker(const std::filesystem::path& settings_dir) {
  return settings_dir / "windows-hdr.txt";
}

// --- Windows ---

namespace {

#if defined(_WIN32)

// Les structures de Windows 11 24H2 (wingdi.h, SDK 10.0.26100), redites ici : un SDK plus ancien ne les a
// pas, et le lecteur les essaie avant l'ancienne bascule.
constexpr auto kGetAdvancedColorInfo2 = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(15);
constexpr auto kSetHdrState = static_cast<DISPLAYCONFIG_DEVICE_INFO_TYPE>(16);
struct AdvancedColorInfo2 {
  DISPLAYCONFIG_DEVICE_INFO_HEADER header;
  UINT32 value;  // bit 4 : highDynamicRangeSupported, bit 5 : highDynamicRangeUserEnabled
  UINT32 color_encoding;
  UINT32 bits_per_channel;
  UINT32 active_color_mode;
};
struct SetHdrState {
  DISPLAYCONFIG_DEVICE_INFO_HEADER header;
  UINT32 value;  // bit 0 : enableHdr
};

std::string monitor_of(const DISPLAYCONFIG_PATH_INFO& path) {
  DISPLAYCONFIG_TARGET_DEVICE_NAME target{};
  target.header = {DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME, sizeof(target), path.targetInfo.adapterId,
                   path.targetInfo.id};
  if (DisplayConfigGetDeviceInfo(&target.header) != ERROR_SUCCESS) return {};
  return core::to_utf8(std::filesystem::path(std::wstring(target.monitorDevicePath)));
}

// Le HDR de la cible : celui de 24H2 s'il répond (le HDR seul, pas la couleur avancée d'un écran SDR) ;
// sinon la couleur avancée, sans un écran SDR qui la force (wideColorEnforced).
HdrScreen screen_of(const DISPLAYCONFIG_PATH_INFO& path) {
  HdrScreen out{.monitor = monitor_of(path)};
  AdvancedColorInfo2 info2{};
  info2.header = {kGetAdvancedColorInfo2, sizeof(info2), path.targetInfo.adapterId, path.targetInfo.id};
  if (DisplayConfigGetDeviceInfo(&info2.header) == ERROR_SUCCESS) {
    out.supported = (info2.value & (1U << 4)) != 0;
    out.active = (info2.value & (1U << 5)) != 0;
    return out;
  }
  if (const auto color = advanced_color(path)) {
    out.supported = color->advancedColorSupported != 0 && color->wideColorEnforced == 0;
    out.active = color->advancedColorEnabled != 0 && color->wideColorEnforced == 0;
  }
  return out;
}

std::optional<HdrScreen> window_screen(SDL_Window* window) {
  const auto monitor = window_monitor(window);
  const auto active = active_paths();
  if (!monitor || !active) return std::nullopt;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (path_on(path, monitor->info.szDevice)) return screen_of(path);
  }
  return std::nullopt;
}

bool set_hdr(const std::string& monitor, bool on) {
  const auto active = active_paths();
  if (!active) return false;
  for (const DISPLAYCONFIG_PATH_INFO& path : active->paths) {
    if (monitor_of(path) != monitor) continue;
    SetHdrState state{};
    state.header = {kSetHdrState, sizeof(state), path.targetInfo.adapterId, path.targetInfo.id};
    state.value = on ? 1U : 0U;
    if (DisplayConfigSetDeviceInfo(&state.header) == ERROR_SUCCESS) return true;
    DISPLAYCONFIG_SET_ADVANCED_COLOR_STATE color{};
    color.header = {DISPLAYCONFIG_DEVICE_INFO_SET_ADVANCED_COLOR_STATE, sizeof(color),
                    path.targetInfo.adapterId, path.targetInfo.id};
    color.enableAdvancedColor = on ? 1U : 0U;
    return DisplayConfigSetDeviceInfo(&color.header) == ERROR_SUCCESS;
  }
  return false;
}

#else

std::optional<HdrScreen> window_screen(SDL_Window*) {
  return std::nullopt;
}
bool set_hdr(const std::string&, bool) {
  return false;
}

#endif

void write_marker(const std::filesystem::path& marker, const std::string& monitor) {
  const std::string text = monitor + "\n";
  if (auto written = core::write_atomic(marker, std::as_bytes(std::span(text))); !written)
    log_channel("app")->warn("HDR de Windows : {} non écrit ({})", core::to_utf8(marker.filename()),
                             written.error().detail);
}

void remove_marker(const std::filesystem::path& marker) {
  std::error_code ignored;
  std::filesystem::remove(marker, ignored);
}

}  // namespace

// --- La bascule ---

WindowsHdr::~WindowsHdr() {
  thread_ = {};  // arrêté et rejoint : la bascule en cours finit, celle en attente tombe
  restore();
}

void WindowsHdr::follow(SDL_Window* window, bool wanted, const std::filesystem::path& settings_dir) {
  {
    const std::scoped_lock lock(mutex_);
    pending_ = Request{.window = window, .wanted = wanted, .settings_dir = settings_dir};
  }
  if (!thread_.joinable())
    thread_ = background_thread("hdr windows", [this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
}

void WindowsHdr::run(const std::stop_token& stop) {
  while (true) {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, stop, [&] { return pending_.has_value(); });
    if (stop.stop_requested()) return;
    const std::optional<Request> request = std::exchange(pending_, std::nullopt);
    lock.unlock();
    if (request) apply(*request);
  }
}

void WindowsHdr::apply(const Request& request) {
  marker_ = hdr_marker(request.settings_dir);
  const std::optional<HdrScreen> here =
      request.window != nullptr ? window_screen(request.window) : std::nullopt;
  const HdrMove move = hdr_move(request.wanted, switched_, here);
  if (move == HdrMove::Restore || move == HdrMove::Swap) restore();
  if ((move != HdrMove::TurnOn && move != HdrMove::Swap) || !here) return;
  // Le fichier d'abord : un plantage pendant la bascule laisse de quoi rendre l'écran au lancement suivant.
  write_marker(marker_, here->monitor);
  if (!set_hdr(here->monitor, true)) {
    log_channel("app")->warn("HDR de Windows : l'écran {} refuse la bascule", here->monitor);
    remove_marker(marker_);
    return;
  }
  log_channel("app")->info("HDR de Windows allumé le temps de la lecture ({})", here->monitor);
  switched_ = here->monitor;
}

void WindowsHdr::restore() {
  if (!switched_) return;
  if (set_hdr(*switched_, false))
    log_channel("app")->info("HDR de Windows rendu tel qu'il était ({})", *switched_);
  else
    log_channel("app")->warn("HDR de Windows : l'écran {} n'a pas pu être rendu en SDR", *switched_);
  switched_.reset();
  remove_marker(marker_);
}

void restore_left_hdr(const std::filesystem::path& settings_dir) {
  const std::filesystem::path marker = hdr_marker(settings_dir);
  std::ifstream in(marker, std::ios::binary);
  if (!in) return;
  std::string monitor;
  std::getline(in, monitor);
  in.close();
  if (!monitor.empty() && set_hdr(monitor, false))
    log_channel("app")->info("HDR de Windows laissé allumé par la séance d'avant : rendu ({})", monitor);
  remove_marker(marker);
}

}  // namespace kirari::app::play
