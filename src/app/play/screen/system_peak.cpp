// The peak calibrated by the system (interface in system_peak.h): a minimal reading of KWin's JSON, without a
// library, and the enumeration of DXGI outputs.
#include "app/play/screen/system_peak.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <mutex>
#include <ranges>
#include <string>
#include <string_view>

#include "app/play/screen/display_edid.h"
#include "app/play/system/config_home.h"
#include "app/play/system/json_scan.h"
#include "core/log.h"
#include "render/display_model.h"

#if defined(_WIN32)
#include <dxgi1_6.h>
#include <windows.h>
#endif

namespace kirari::app::play {
namespace {

// --- KWin's JSON ---

// A luminance from KWin's JSON: positive, otherwise nothing (null or 0: no setting).
std::optional<double> number_after(std::string_view text, std::string_view key) {
  const std::optional<double> value = json_number(text, key);
  if (!value || !(*value > 0.0)) return std::nullopt;
  return value;
}

// ""highDynamicRange": true" in the object.
bool hdr_on(std::string_view object) {
  const std::size_t at = object.find("\"highDynamicRange\"");
  if (at == std::string_view::npos) return false;
  const std::size_t colon = object.find(':', at);
  if (colon == std::string_view::npos) return false;
  const std::size_t value = object.find_first_not_of(" \t\r\n", colon + 1);
  return value != std::string_view::npos && object.substr(value).starts_with("true");
}

// The reference white KWin shows, in nits: the white set for HDR, under the brightness slider (0 to 1), which
// brings it down to KWin's darkest white. A file without the slider: the white as set.
std::optional<double> reference_white(std::string_view object) {
  constexpr double kDarkestNits = 5.0;
  std::optional<double> white = number_after(object, "sdrBrightness");
  if (!white) white = number_after(object, "referenceLuminance");
  const std::optional<double> slider = json_number(object, "brightness");
  if (!white || !slider) return white;
  return kDarkestNits + ((*white - kDarkestNits) * std::clamp(*slider, 0.0, 1.0));
}

// The object's ""edidIdentifier": "MSI 15066 …"", from its first character; empty without one.
std::string_view edid_identifier(std::string_view object) {
  const std::size_t at = object.find("\"edidIdentifier\"");
  const std::size_t colon = at == std::string_view::npos ? at : object.find(':', at);
  const std::size_t quote = colon == std::string_view::npos ? colon : object.find('"', colon);
  if (quote == std::string_view::npos || object.substr(quote + 1).starts_with('"')) return {};
  return object.substr(quote + 1);
}

}  // namespace

std::string kwin_edid_key(std::string_view manufacturer, std::uint16_t product) {
  return manufacturer.empty() ? std::string() : std::format("{} {}", manufacturer, product);
}

std::optional<KwinOutput> parse_kwin_output(std::string_view json, std::string_view connector,
                                            std::string_view edid) {
  if (connector.empty()) return std::nullopt;
  // KWin keeps one entry per screen ever connected: several can carry the same connector. The connected
  // screen's wins; without it, the one where HDR is active, otherwise the first.
  std::optional<KwinOutput> first;
  std::optional<KwinOutput> hdr;
  for (std::size_t from = 0;;) {
    const std::size_t at = json.find("\"connectorName\"", from);
    if (at == std::string_view::npos) break;
    from = at + 1;
    const std::size_t colon = json.find(':', at);
    const std::size_t q1 = colon == std::string_view::npos ? colon : json.find('"', colon);
    const std::size_t q2 = q1 == std::string_view::npos ? q1 : json.find('"', q1 + 1);
    if (q2 == std::string_view::npos) break;
    if (json.substr(q1 + 1, q2 - q1 - 1) != connector) continue;
    const std::string_view object = json_enclosing_object(json, at);
    if (object.empty()) continue;
    KwinOutput out;
    out.peak_override = number_after(object, "maxPeakBrightnessOverride");
    out.reference = reference_white(object);
    out.hdr = hdr_on(object);
    if (const std::string_view named = edid_identifier(object); !named.empty() && !edid.empty()) {
      out.this_screen = named.starts_with(edid) && named.size() > edid.size() && named[edid.size()] == ' ';
      out.other_screen = !out.this_screen;
    }
    if (out.this_screen) return out;
    if (!hdr && out.hdr) hdr = out;
    if (!first) first = out;
  }
  return hdr ? hdr : first;
}

// --- System peak ---

std::optional<ContentPeak> pq_ceiling_peak(double headroom, double white_nits,
                                           std::optional<double> edid_peak) {
  // The headroom is a division in single precision: its product comes back to 10,000 within a nit.
  constexpr double kPqCeilingNits = 10'000.0;
  if (headroom * white_nits < kPqCeilingNits - 1.0) return std::nullopt;
  if (edid_peak) return ContentPeak{.nits = *edid_peak, .source = ContentPeak::Source::Edid};
  return ContentPeak{.nits = kUnknownPeakNits, .source = ContentPeak::Source::Default};
}

namespace {

// The peak is read again often (the screen can change): the line only enters the log when it changes, and not
// at each sample.
[[maybe_unused]] void tell_peak(const std::string& line) {
  static std::mutex mutex;
  static std::string last;
  const std::scoped_lock lock(mutex);
  if (line == last) return;
  last = line;
  const auto log = log_channel("app");
  log->info("{}", line);
}

#if defined(_WIN32)
// MaxLuminance (and the full field) of this screen's DXGI output, or of the brightest one in HDR without it.
std::optional<double> dxgi_peak(HMONITOR monitor, double* full_frame_nits) {
  IDXGIFactory1* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
    return std::nullopt;
  std::optional<double> best;
  double full_frame = 0.0;
  // Any error stops the enumeration: only S_OK returns an object. During a driver reset,
  // DXGI_ERROR_NOT_CURRENTLY_AVAILABLE or E_FAIL would let the loop run with a null pointer (or the previous
  // round's, already released), and the sample would crash the player.
  IDXGIAdapter1* adapter = nullptr;
  for (UINT a = 0; SUCCEEDED(factory->EnumAdapters1(a, &adapter)) && adapter != nullptr; ++a) {
    IDXGIOutput* output = nullptr;
    for (UINT o = 0; SUCCEEDED(adapter->EnumOutputs(o, &output)) && output != nullptr; ++o) {
      IDXGIOutput6* output6 = nullptr;
      if (SUCCEEDED(output->QueryInterface(__uuidof(IDXGIOutput6), reinterpret_cast<void**>(&output6)))) {
        DXGI_OUTPUT_DESC1 desc{};
        if (SUCCEEDED(output6->GetDesc1(&desc)) &&
            desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 &&
            plausible_nits(static_cast<double>(desc.MaxLuminance)) &&
            (monitor == nullptr || desc.Monitor == monitor) && (!best || desc.MaxLuminance > *best)) {
          best = static_cast<double>(desc.MaxLuminance);
          full_frame = plausible_nits(static_cast<double>(desc.MaxFullFrameLuminance))
                           ? static_cast<double>(desc.MaxFullFrameLuminance)
                           : 0.0;
        }
        output6->Release();
      }
      output->Release();
      output = nullptr;
    }
    adapter->Release();
    adapter = nullptr;
  }
  factory->Release();
  if (best && full_frame_nits != nullptr && full_frame > 0.0) *full_frame_nits = full_frame;
  if (best)
    tell_peak(std::format("system peak (DXGI MaxLuminance): {:.0f} nits, full field {:.0f} nits", *best,
                          full_frame));
  return best;
}
#endif

}  // namespace

std::optional<double> system_peak_nits([[maybe_unused]] std::string_view connector,
                                       [[maybe_unused]] double headroom, [[maybe_unused]] const void* monitor,
                                       [[maybe_unused]] std::string_view edid,
                                       [[maybe_unused]] double* full_frame_nits) {
#if defined(_WIN32)
  return dxgi_peak(static_cast<HMONITOR>(const_cast<void*>(monitor)), full_frame_nits);
#elif defined(__linux__)
  std::string_view port = connector;
  if (port.starts_with("card")) {
    if (const std::size_t dash = port.find('-'); dash != std::string_view::npos) port.remove_prefix(dash + 1);
  }
  const std::optional<KwinOutput> output = read_kwin_output(connector, edid);
  if (!output) {
    // Only KDE keeps a readable calibrated peak; elsewhere, SDL's headroom assumes a white of 203 nits.
    tell_peak(
        std::format("system peak: no output {} in kwinoutputconfig.json (KDE "
                    "session only): peak = SDL headroom × 203 nits, or the EDID's when it is PQ's ceiling",
                    port));
    return std::nullopt;
  }
  // KWin displays content × reference white / 203 (render/display_model.h); the peak is targeted in content
  // units.
  const double reference = output->reference.value_or(render::kContentReferenceNits);
  if (output->peak_override) {
    const render::DisplayModel model{.panel_peak_nits = *output->peak_override, .reference_nits = reference};
    tell_peak(
        std::format("system peak (KDE, {}): {:.0f} nits displayed, white {:.0f}: {:.0f} nits from content",
                    port, *output->peak_override, reference, model.content_peak_nits()));
    return model.content_peak_nits();
  }
  if (output->reference && headroom > 1.0) {
    const render::DisplayModel model{.panel_peak_nits = headroom * reference, .reference_nits = reference};
    tell_peak(
        std::format("system peak (KDE, {}): headroom {:.2f} × white {:.0f} = {:.0f} nits displayed, {:.0f} "
                    "nits from content",
                    port, headroom, reference, model.panel_peak_nits, model.content_peak_nits()));
    return model.content_peak_nits();
  }
  return std::nullopt;
#else
  return std::nullopt;
#endif
}

// --- KWin's file ---

namespace {

bool session_of(std::string_view name) {
  const char* desktops = std::getenv("XDG_CURRENT_DESKTOP");  // env: system
  return desktops != nullptr &&
         std::ranges::any_of(std::views::split(std::string_view(desktops), ':'),
                             [&](const auto& desktop) { return std::string_view(desktop) == name; });
}

}  // namespace

bool kde_session() {
  return session_of("KDE");
}

bool gnome_session() {
  return session_of("GNOME");
}

namespace {

// KWin's file stays in the user's folder after a Plasma session: under another compositor, it says nothing of
// the screen's state.
[[maybe_unused]] std::optional<std::filesystem::path> kwin_config_path() {  // Linux only
  if (!kde_session()) return std::nullopt;
  const auto config = config_home();
  if (!config) return std::nullopt;
  return *config / "kwinoutputconfig.json";
}

}  // namespace

std::optional<KwinOutput> read_kwin_output(std::string_view connector,
                                           [[maybe_unused]] std::string_view edid) {
#ifdef __linux__
  std::string_view port = connector;
  if (port.starts_with("card")) {
    if (const std::size_t dash = port.find('-'); dash != std::string_view::npos) port.remove_prefix(dash + 1);
  }
  const auto path = kwin_config_path();
  if (!path || port.empty()) return std::nullopt;
  std::ifstream in(*path, std::ios::binary);
  if (!in) return std::nullopt;
  const std::string json{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  std::optional<KwinOutput> output = parse_kwin_output(json, port, edid);
  if (output && output->other_screen) {
    output->peak_override.reset();
    output->reference.reset();
  }
  return output;
#else
  (void)connector;
  return std::nullopt;
#endif
}

std::optional<std::int64_t> kwin_config_stamp() {
#ifdef __linux__
  const auto path = kwin_config_path();
  if (!path) return std::nullopt;
  std::error_code error;
  const auto stamp = std::filesystem::last_write_time(*path, error);
  if (error) return std::nullopt;
  return static_cast<std::int64_t>(stamp.time_since_epoch().count());
#else
  return std::nullopt;
#endif
}

}  // namespace kirari::app::play
