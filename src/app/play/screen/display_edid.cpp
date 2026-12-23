// Reading the EDID (interface in display_edid.h): base blocks, CTA-861 and DisplayID 2.0, connected screens
// (SetupAPI under Windows, sysfs and DRM ioctl under Linux) and choosing the window's screen.
#include "app/play/screen/display_edid.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <system_error>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "core/dir_entries.h"

#if defined(__linux__)
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <drm/drm.h>
#include <drm/drm_mode.h>
#include <fcntl.h>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// SetupAPI after windows.h.
#include <setupapi.h>
#endif

namespace kirari::app::play {

bool plausible_nits(double nits) {
  return std::isfinite(nits) && nits > 0.0 && nits <= 10'000.0;
}

namespace {

// --- EDID blocks ---

constexpr std::size_t kBlock = 128;
constexpr std::uint8_t kCtaTag = 0x02;
constexpr std::uint8_t kDisplayIdTag = 0x70;
constexpr std::uint8_t kDisplayId2 = 0x20;             // version byte of the section: 2.0 and later
constexpr std::uint8_t kCtaVendor = 3;                 // vendor-specific block (tag 3)
constexpr std::uint8_t kDisplayIdAdaptiveSync = 0x2B;  // DisplayID 2.0
constexpr int kMinVrrSpanHz = 10;                      // a narrower range is not VRR
constexpr std::uint8_t kCtaExtended = 7;               // "extended" tag of a CTA data block
constexpr std::uint8_t kCtaHdrStatic = 0x06;           // static HDR metadata
constexpr std::uint8_t kDisplayParameters = 0x21;      // DisplayID 2.0
constexpr std::size_t kTechnologyByte = 0x1E;          // in block 0x21, header included
constexpr std::uint8_t kAmoled = 0b010;
constexpr std::uint8_t kLcd = 0b001;
constexpr double kOledBlackNits = 0.001;
constexpr int kOledBlackCode = 2;
constexpr double kOledFullScreenRatio = 0.5;

// IEEE 754 half float (DisplayID 2.0 luminances, in nits).
double half_to_double(std::uint16_t h) {
  const int exponent = (h >> 10U) & 0x1F;
  const int mantissa = h & 0x3FF;
  const double sign = (h & 0x8000U) != 0 ? -1.0 : 1.0;
  if (exponent == 0) return sign * std::ldexp(mantissa, -24);
  if (exponent == 31) return sign * INFINITY;
  return sign * std::ldexp(mantissa + 1024, exponent - 25);
}

std::string monitor_name(std::span<const std::uint8_t> base) {
  for (std::size_t at = 54; at + 18 <= 126; at += 18) {
    if (base[at] != 0 || base[at + 1] != 0 || base[at + 3] != 0xFC) continue;
    std::string name;
    for (std::size_t i = at + 5; i < at + 18 && base[i] != 0x0A; ++i) name += static_cast<char>(base[i]);
    while (!name.empty() && name.back() == ' ') name.pop_back();
    return name;
  }
  return {};
}

// The VRR ranges found, by source; parse_edid keeps the first one that holds, in field order.
struct VrrSources {
  std::optional<DisplayFacts::VrrRange> displayid;
  std::optional<DisplayFacts::VrrRange> freesync;
  std::optional<DisplayFacts::VrrRange> hdmi;
  std::optional<DisplayFacts::VrrRange> descriptor;  // 0xFD, if the EDID says it is continuous-frequency
};

// A VRR range that holds (max − min > kMinVrrSpanHz); the first one found from a source stays.
void offer_range(std::optional<DisplayFacts::VrrRange>& slot, int min_hz, int max_hz) {
  if (slot || min_hz <= 0 || max_hz - min_hz <= kMinVrrSpanHz) return;
  slot = DisplayFacts::VrrRange{.min_hz = min_hz, .max_hz = max_hz};
}

bool has_oui(std::span<const std::uint8_t> payload, std::uint8_t a, std::uint8_t b, std::uint8_t c) {
  return payload.size() >= 3 && payload[0] == a && payload[1] == b && payload[2] == c;
}

// The CTA-861 vendor-specific blocks that state a VRR range: AMD FreeSync (OUI 00-00-1A, payload bytes 5 and
// 6) and HDMI Forum (OUI C4-5D-D8, HF-VSDB: VRRmin byte 8 bits 5:0, VRRmax byte 8 bits 7:6 and byte 9).
void read_vendor_vrr(std::span<const std::uint8_t> payload, VrrSources& vrr) {
  if (has_oui(payload, 0x1A, 0x00, 0x00) && payload.size() >= 7)
    offer_range(vrr.freesync, payload[5], payload[6]);
  if (has_oui(payload, 0xD8, 0x5D, 0xC4) && payload.size() >= 10) {
    const int max_hz = static_cast<int>(((payload[8] & 0xC0U) << 2U) | payload[9]);
    offer_range(vrr.hdmi, static_cast<int>(payload[8] & 0x3FU), max_hz);
  }
}

void read_cta(std::span<const std::uint8_t> block, DisplayFacts& out, VrrSources& vrr) {
  const std::size_t end = std::min<std::size_t>(block[2], kBlock - 1);
  for (std::size_t at = 4; at < end;) {
    const std::uint8_t tag = block[at] >> 5U;
    const std::size_t length = block[at] & 0x1FU;
    if (at + 1 + length > end) break;
    if (tag == kCtaVendor) read_vendor_vrr(block.subspan(at + 1, length), vrr);
    if (tag == kCtaExtended && length >= 3 && block[at + 1] == kCtaHdrStatic) {
      const std::span<const std::uint8_t> hdr = block.subspan(at + 2, length - 1);
      out.pq = (hdr[0] & 0x04U) != 0;
      if (hdr.size() >= 3 && hdr[2] != 0) out.peak_nits = out.cta_peak_nits = 50.0 * std::exp2(hdr[2] / 32.0);
      if (hdr.size() >= 4 && hdr[3] != 0) out.frame_average_nits = 50.0 * std::exp2(hdr[3] / 32.0);
      if (hdr.size() >= 5) {
        out.min_code = hdr[4];
        if (out.cta_peak_nits) out.cta_min_nits = *out.cta_peak_nits * std::pow(hdr[4] / 255.0, 2.0) / 100.0;
      }
    }
    at += 1 + length;
  }
}

void read_displayid(std::span<const std::uint8_t> block, DisplayFacts& out, VrrSources& vrr) {
  // Tags 0x21 and 0x2B are those of DisplayID 2.x (version byte 0x20, 0x21…): a DisplayID 1.x section is not
  // read with them (otherwise bits taken for "AMOLED" would give a "definitive" OLED).
  if (block[1] < kDisplayId2) return;
  const std::size_t end = std::min<std::size_t>(5 + block[2], kBlock - 1);
  for (std::size_t at = 5; at + 3 <= end;) {
    const std::uint8_t tag = block[at];
    const std::size_t length = block[at + 2];
    if (at + 3 + length > end) break;
    if (tag == kDisplayIdAdaptiveSync) {
      // Descriptors of 6 bytes plus those the block's revision states (bits 6:4): minimum (byte 2), maximum −
      // 1 on 10 bits (bytes 3 and 4, bits 1:0).
      const std::size_t step = 6 + ((block[at + 1] >> 4U) & 0x7U);
      for (std::size_t d = at + 3; d + step <= at + 3 + length; d += step)
        offer_range(vrr.displayid, block[d + 2],
                    static_cast<int>(((block[d + 4] & 0x03U) << 8U) | block[d + 3]) + 1);
    }
    if (tag == kDisplayParameters && 3 + length > kTechnologyByte) {
      const std::span<const std::uint8_t> params = block.subspan(at, 3 + length);
      // 000b says nothing (unspecified) and the reserved values neither: the known models and the heuristic
      // decide then. Only LCD and AMOLED are said here.
      const unsigned technology = (params[kTechnologyByte] >> 4U) & 0x7U;
      if (technology == kAmoled || technology == kLcd) out.displayid_oled = technology == kAmoled;
      const auto nits = [&](std::size_t lo) {
        return half_to_double(static_cast<std::uint16_t>(params[lo] | (params[lo + 1] << 8U)));
      };
      if (const double peak = nits(0x1A); plausible_nits(peak)) {
        out.displayid_peak_nits = peak;
        if (!out.peak_nits) out.peak_nits = peak;
      }
      if (const double black = nits(0x1C); plausible_nits(black)) out.displayid_min_nits = black;
      // The luminance held at full field: the end of the limiter curve of the screen contract.
      if (const double full = nits(0x18); plausible_nits(full)) out.full_frame_nits = full;
    }
    at += 3 + length;
  }
}

// Models whose EDID does not state the technology (no 0x21 block).
struct KnownPanel {
  std::string_view manufacturer;
  std::uint16_t product;
  std::string_view name;
  std::string_view panel;
  bool oled;
};
constexpr std::array kKnownPanels{
    // MSI MAG 272U E16 (EDID CND 0x8CD7): "penta tandem" QD-OLED. It announces 1037 nits, 265 at full screen
    // and a black of code 2 (0.00064 nit).
    KnownPanel{
        .manufacturer = "CND", .product = 0x8CD7, .name = "MAG 272U E16", .panel = "QD-OLED", .oled = true},
};

std::string pnp_id(std::uint8_t high, std::uint8_t low) {
  const unsigned code = (static_cast<unsigned>(high) << 8U) | low;
  std::string id;
  for (const unsigned shift : {10U, 5U, 0U}) id += static_cast<char>('@' + ((code >> shift) & 0x1FU));
  return id;
}

#ifndef _WIN32
std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string first_line(const std::filesystem::path& path) {
  std::ifstream file(path);
  std::string text;
  std::getline(file, text);
  return text;
}
#endif

}  // namespace

namespace {

std::optional<render::Chromaticities> edid_primaries(std::span<const std::uint8_t> base) {
  const std::uint8_t low_rg = base[0x19];
  const std::uint8_t low_bw = base[0x1A];
  const auto at = [&](std::size_t high, std::uint8_t low, unsigned shift) {
    return static_cast<double>((static_cast<unsigned>(base[high]) << 2U) |
                               (static_cast<unsigned>(low >> shift) & 0x03U)) /
           1024.0;
  };
  const render::Chromaticities c{.rx = at(0x1B, low_rg, 6),
                                 .ry = at(0x1C, low_rg, 4),
                                 .gx = at(0x1D, low_rg, 2),
                                 .gy = at(0x1E, low_rg, 0),
                                 .bx = at(0x1F, low_bw, 6),
                                 .by = at(0x20, low_bw, 4),
                                 .wx = at(0x21, low_bw, 2),
                                 .wy = at(0x22, low_bw, 0)};
  if (std::abs(c.wx - 0.3127) > 0.01 || std::abs(c.wy - 0.3290) > 0.01) return std::nullopt;
  return c;
}

}  // namespace

// --- EDID parsing ---

namespace {

// The black comes from the block that gives the peak: CTA's is computed on its peak, and keeping DisplayID's
// black under CTA's peak would mix two screens. The other block only if that one says nothing.
std::optional<double> black_of(const DisplayFacts& d) {
  const bool cta_peak = d.cta_peak_nits.has_value() && d.peak_nits == d.cta_peak_nits;
  const std::optional<double>& first = cta_peak ? d.cta_min_nits : d.displayid_min_nits;
  const std::optional<double>& second = cta_peak ? d.displayid_min_nits : d.cta_min_nits;
  return first ? first : second;
}

// The heuristic only judges on an announced black, peak and average picture level: a 0 byte for the peak or
// MaxFALL means "not indicated" in CTA-861.3, and an LCD that announces a black of 0 without MaxFALL would
// pass for an OLED (the grade's true black on, crushed shadows). A value is missing: unknown. A black byte
// of 0 is a value there (0 nit) and counts as a deep black.
void judge_oled(DisplayFacts& d) {
  if ((!d.min_code && !d.min_nits) || !d.peak_nits || !d.frame_average_nits) return;
  const bool black =
      (d.min_code && *d.min_code <= kOledBlackCode) || (d.min_nits && *d.min_nits <= kOledBlackNits);
  d.oled = black && *d.frame_average_nits <= kOledFullScreenRatio * *d.peak_nits;
  d.source = OledSource::Heuristic;
}

}  // namespace

DisplayFacts parse_edid(std::span<const std::uint8_t> edid) {
  DisplayFacts out;
  if (edid.size() < kBlock) return out;
  out.name = monitor_name(edid.first(kBlock));
  out.manufacturer = pnp_id(edid[8], edid[9]);
  out.product = static_cast<std::uint16_t>(edid[10] | (edid[11] << 8U));
  out.primaries = edid_primaries(edid.first(kBlock));
  // Four 18-byte descriptors in the base block, from byte 54: 00 00 00 FD is the frequency range. The 0xFD
  // descriptor only states a variable frequency on a continuous-frequency EDID 1.4: a fixed 60 Hz screen
  // often announces 56 to 76 Hz there.
  const bool continuous = edid[0x12] == 1 && edid[0x13] >= 4 && (edid[0x18] & 0x01U) != 0;
  VrrSources vrr;
  for (std::size_t at = 54; at + 18 <= kBlock; at += 18) {
    if (edid[at] == 0 && edid[at + 1] == 0 && edid[at + 2] == 0 && edid[at + 3] == 0xFD) {
      // Byte 4, bits 1:0: 2 = the vertical maximum reads +255, 3 = the minimum too.
      const int min_offset = (edid[at + 4] & 0x03U) == 0x03U ? 255 : 0;
      const int max_offset = (edid[at + 4] & 0x02U) != 0 ? 255 : 0;
      if (edid[at + 5] != 0) {
        out.vrr_min_hz = edid[at + 5] + min_offset;
        if (continuous) offer_range(vrr.descriptor, *out.vrr_min_hz, edid[at + 6] + max_offset);
      }
    }
  }
  for (std::size_t at = kBlock; at + kBlock <= edid.size(); at += kBlock) {
    const std::span<const std::uint8_t> block = edid.subspan(at, kBlock);
    if (block[0] == kCtaTag) read_cta(block, out, vrr);
    if (block[0] == kDisplayIdTag) read_displayid(block, out, vrr);
  }
  out.min_nits = black_of(out);
  out.vrr_range = vrr.displayid  ? vrr.displayid
                  : vrr.freesync ? vrr.freesync
                  : vrr.hdmi     ? vrr.hdmi
                                 : vrr.descriptor;
  if (out.displayid_oled) {
    out.oled = *out.displayid_oled;
    out.source = OledSource::DisplayId;
    return out;
  }
  for (const KnownPanel& known : kKnownPanels) {
    if ((known.manufacturer == out.manufacturer && known.product == out.product) || known.name == out.name) {
      out.panel = known.panel;
      out.oled = known.oled;
      out.source = OledSource::KnownModel;
      return out;
    }
  }
  judge_oled(out);
  return out;
}

// --- Descriptions for the log ---

std::string luminance_sources(const DisplayFacts& d) {
  const bool cta = d.cta_peak_nits || d.cta_min_nits;
  const bool displayid = d.displayid_peak_nits || d.displayid_min_nits;
  if (!cta || !displayid) return {};
  const auto nits = [](const std::optional<double>& value, int digits) {
    return value ? std::format("{:.{}f}", *value, digits) : std::string("none");
  };
  return std::format(
      "; EDID, two sources: CTA peak {} and DisplayID {}, CTA black {} and DisplayID {}; "
      "kept peak {} and black {}; DisplayID first would give peak {} and black {}",
      nits(d.cta_peak_nits, 0), nits(d.displayid_peak_nits, 0), nits(d.cta_min_nits, 5),
      nits(d.displayid_min_nits, 5), nits(d.peak_nits, 0), nits(d.min_nits, 5),
      nits(d.displayid_peak_nits ? d.displayid_peak_nits : d.cta_peak_nits, 0),
      nits(d.displayid_min_nits ? d.displayid_min_nits : d.cta_min_nits, 5));
}

std::string describe_for_log(const DisplayFacts& d) {
  return describe(d) + luminance_sources(d);
}

std::string describe(const DisplayFacts& d) {
  std::string text = d.name.empty() ? std::string(i18n::tr("unnamed display")) : d.name;
  if (d.pq) text += i18n::tr(" · HDR10");
  if (d.peak_nits) text += i18n::tr_format(", peak {:.0f} nits", *d.peak_nits);
  if (d.frame_average_nits) text += i18n::tr_format(", average {:.0f}", *d.frame_average_nits);
  if (d.min_nits) text += i18n::tr_format(", black {:.5f} nit", *d.min_nits);
  switch (d.source) {
    case OledSource::DisplayId:
      text += d.oled ? i18n::tr(" · OLED (DisplayID)") : i18n::tr(" · not OLED (DisplayID)");
      break;
    case OledSource::KnownModel:
      text += i18n::tr_format(" · {} (known model)", d.panel);
      break;
    case OledSource::Heuristic:
      text += d.oled ? i18n::tr(" · probably OLED (EDID)") : i18n::tr(" · not OLED (EDID)");
      break;
    case OledSource::Unknown:
      text += i18n::tr(" · OLED: unknown");
      break;
  }
  if (d.vrr) text += *d.vrr ? i18n::tr(" · VRR supported") : i18n::tr(" · no VRR");
  return text;
}

// --- Connected screens ---

namespace {

#ifdef _WIN32
// The present screens (Monitor device class) and the EDID Windows keeps for each one in the registry
// (Enum\DISPLAY\…\Device Parameters\EDID), readable without privileges.
std::vector<DisplayFacts> connected_displays() {
  constexpr GUID kMonitorClass{0x4d36e96e, 0xe325, 0x11ce, {0xbf, 0xc1, 0x08, 0x00, 0x2b, 0xe1, 0x03, 0x18}};
  constexpr std::size_t kMaxEdid = 256 * kBlock;
  std::vector<DisplayFacts> found;
  HDEVINFO set = SetupDiGetClassDevsW(&kMonitorClass, nullptr, nullptr, DIGCF_PRESENT);
  if (set == INVALID_HANDLE_VALUE) return found;
  SP_DEVINFO_DATA device{};
  device.cbSize = sizeof(device);
  for (DWORD i = 0; SetupDiEnumDeviceInfo(set, i, &device) != FALSE; ++i) {
    HKEY key = SetupDiOpenDevRegKey(set, &device, DICS_FLAG_GLOBAL, 0, DIREG_DEV, KEY_READ);
    if (key == INVALID_HANDLE_VALUE) continue;
    std::vector<std::uint8_t> edid(kMaxEdid);
    DWORD size = static_cast<DWORD>(edid.size());
    DWORD type = 0;
    const LSTATUS read = RegQueryValueExW(key, L"EDID", nullptr, &type, edid.data(), &size);
    RegCloseKey(key);
    if (read != ERROR_SUCCESS || type != REG_BINARY || size < kBlock) continue;
    edid.resize(size);
    DisplayFacts facts = parse_edid(edid);
    // The monitor's instance identifier ("DISPLAY\GSM5B08\5&2A0B3E4C&0&UID4352"): what pick_display matches
    // against the window's screen. Without it, a name specific to this list.
    std::array<wchar_t, 512> id{};
    if (SetupDiGetDeviceInstanceIdW(set, &device, id.data(), static_cast<DWORD>(id.size()), nullptr) !=
        FALSE) {
      for (const wchar_t c : std::wstring_view(id.data()))
        facts.connector.push_back(c > 0 && c < 0x80 ? static_cast<char>(c) : '?');
    }
    if (facts.connector.empty()) facts.connector = std::format("monitor{}", i);
    // The capability, never tearing; armed or not: NVAPI (window_display) or the presentation feedback.
    facts.vrr = facts.vrr_range.has_value();
    found.push_back(std::move(facts));
  }
  SetupDiDestroyDeviceInfoList(set);
  return found;
}
#else
#if defined(__linux__)
}  // namespace

// libdrm's drmModeGetConnectorCurrent: count_modes == 0 asks the kernel for a probe of the connector (EDID
// read again over DDC/AUX under the mode configuration lock, for the DRM master; logged and demoted for the
// others by recent kernels, still under the lock); one slot for a mode is the "current state" read.
void prepare_current_connector_read(drm_mode_get_connector& connector, drm_mode_modeinfo& mode,
                                    std::uint32_t connector_id) {
  connector = {};
  connector.connector_id = connector_id;
  connector.count_modes = 1;
  connector.modes_ptr = std::bit_cast<std::uintptr_t>(&mode);
}

namespace {

// The value of a DRM property of an object (connector, CRTC), by its name; nothing if it is missing.
std::optional<std::uint64_t> drm_property(int fd, std::uint32_t object, std::uint32_t type,
                                          std::string_view name) {
  drm_mode_obj_get_properties get{};
  get.obj_id = object;
  get.obj_type = type;
  if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &get) < 0 || get.count_props == 0) return std::nullopt;
  std::vector<std::uint32_t> ids(get.count_props);
  std::vector<std::uint64_t> values(get.count_props);
  get.props_ptr = std::bit_cast<std::uintptr_t>(ids.data());
  get.prop_values_ptr = std::bit_cast<std::uintptr_t>(values.data());
  if (ioctl(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &get) < 0) return std::nullopt;
  for (std::size_t i = 0; i < std::min<std::size_t>(get.count_props, ids.size()); ++i) {
    drm_mode_get_property prop{};
    prop.prop_id = ids[i];
    if (ioctl(fd, DRM_IOCTL_MODE_GETPROPERTY, &prop) < 0) continue;
    if (name == std::string_view(static_cast<const char*>(prop.name), strnlen(prop.name, sizeof(prop.name))))
      return values[i];
  }
  return std::nullopt;
}

// The DRM node of an output ("card1-DP-1": /dev/dri/card1) and its connector's identifier, opened once for
// the two VRR reads. Read-only, without being master.
class DrmOutput {
 public:
  static std::optional<DrmOutput> open(const std::filesystem::path& dir) {
    const std::string name = dir.filename().string();
    const std::size_t dash = name.find('-');
    if (dash == std::string::npos) return std::nullopt;
    const std::string connector_text = first_line(dir / "connector_id");
    if (connector_text.empty()) return std::nullopt;
    std::uint32_t connector = 0;
    if (std::from_chars(connector_text.data(), connector_text.data() + connector_text.size(), connector).ec !=
        std::errc{})
      return std::nullopt;
    const int fd = ::open(("/dev/dri/" + name.substr(0, dash)).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    return DrmOutput(fd, connector);
  }
  DrmOutput(DrmOutput&& other) noexcept
      : fd_(std::exchange(other.fd_, -1)), connector_(other.connector_), atomic_(other.atomic_) {}
  DrmOutput(const DrmOutput&) = delete;
  DrmOutput& operator=(const DrmOutput&) = delete;
  DrmOutput& operator=(DrmOutput&&) = delete;
  ~DrmOutput() {
    if (fd_ >= 0) close(fd_);
  }

  // The connector's vrr_capable (ordinary property).
  std::optional<bool> capable() const {
    const auto value = drm_property(fd_, connector_, DRM_MODE_OBJECT_CONNECTOR, "vrr_capable");
    if (!value) return std::nullopt;
    return *value != 0;
  }

  // VRR_ENABLED of the CRTC the output's encoder feeds: what the compositor has armed right now. It is an
  // atomic property: the kernel only lists it to a descriptor that requested DRM_CLIENT_CAP_ATOMIC (allowed
  // without being master). Without this, it would always be missing and read as "not armed".
  std::optional<bool> armed() {
    if (!atomic_) {
      drm_set_client_cap cap{.capability = DRM_CLIENT_CAP_ATOMIC, .value = 1};
      atomic_ = ioctl(fd_, DRM_IOCTL_SET_CLIENT_CAP, &cap) == 0;
    }
    drm_mode_get_connector connector{};
    drm_mode_modeinfo mode{};
    prepare_current_connector_read(connector, mode, connector_);
    if (ioctl(fd_, DRM_IOCTL_MODE_GETCONNECTOR, &connector) < 0) return std::nullopt;
    std::uint32_t crtc = 0;
    if (connector.encoder_id != 0) {
      drm_mode_get_encoder encoder{};
      encoder.encoder_id = connector.encoder_id;
      if (ioctl(fd_, DRM_IOCTL_MODE_GETENCODER, &encoder) < 0) return std::nullopt;
      crtc = encoder.crtc_id;
    }
    return vrr_armed_from(crtc, crtc != 0 && atomic_
                                    ? drm_property(fd_, crtc, DRM_MODE_OBJECT_CRTC, "VRR_ENABLED")
                                    : std::nullopt);
  }

 private:
  DrmOutput(int fd, std::uint32_t connector) : fd_(fd), connector_(connector) {}
  int fd_ = -1;
  std::uint32_t connector_ = 0;
  bool atomic_ = false;
};
#endif

// DRM's connected outputs and their EDID (/sys/class/drm/<output>/edid). On macOS, nothing: OLED stays
// unknown there and the peak comes from SDL (host_facts.cpp).
std::vector<DisplayFacts> connected_displays() {
  std::vector<DisplayFacts> found;
  std::error_code error;
  for (const auto& entry : core::dir_entries("/sys/class/drm", error)) {
    const std::filesystem::path& dir = entry.path();
    if (first_line(dir / "status") != "connected") continue;
    const std::vector<std::uint8_t> edid = read_file(dir / "edid");
    if (edid.size() < kBlock) continue;
    DisplayFacts facts = parse_edid(edid);
    facts.connector = dir.filename().string();
#if defined(__linux__)
    // The armed state is only read for the window's screen (read_display): each read locks the mode
    // configuration the compositor commits under.
    if (auto output = DrmOutput::open(dir)) facts.vrr = output->capable();
#endif
    found.push_back(std::move(facts));
  }
  return found;
}
#endif

}  // namespace

// --- The window's screen ---

namespace {

// "DP-1" named in full in wanted: neither inside a word ("eDP-1") nor followed by a digit ("DP-10").
bool names_output(std::string_view wanted, std::string_view output) {
  const auto alnum = [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  for (std::size_t at = wanted.find(output); at != std::string_view::npos; at = wanted.find(output, at + 1)) {
    const std::size_t end = at + output.size();
    if (at > 0 && alnum(wanted[at - 1])) continue;
    if (end < wanted.size() && wanted[end] >= '0' && wanted[end] <= '9') continue;
    return true;
  }
  return false;
}

// The name of an output, as the compositors give it (a DRM connector, "HEADLESS-1" for a virtual one):
// "Unknown (HDMI-A-1)". A model may look like one ("HDP-1000", "LCD-27").
bool names_an_output(std::string_view wanted) {
  constexpr std::string_view kKinds[] = {"VGA",    "DVI-I", "DVI-D",   "DVI-A", "LVDS", "DP",      "HDMI-A",
                                         "HDMI-B", "eDP",   "Virtual", "DSI",   "USB",  "HEADLESS"};
  constexpr int kMostOutputs = 32;
  for (const std::string_view kind : kKinds) {
    for (int number = 1; number <= kMostOutputs; ++number) {
      if (names_output(wanted, std::format("{}-{}", kind, number))) return true;
    }
  }
  return false;
}

char upper(char c) {
  return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c;
}

}  // namespace

std::string monitor_instance_from_interface(std::string_view path) {
  if (path.starts_with("\\\\?\\")) path.remove_prefix(4);
  if (const std::size_t guid = path.rfind("#{"); guid != std::string_view::npos) path = path.substr(0, guid);
  std::string out;
  out.reserve(path.size());
  for (const char c : path) out.push_back(c == '#' ? '\\' : upper(c));
  return out;
}

std::optional<DisplayFacts> pick_display(const std::vector<DisplayFacts>& found, std::string_view wanted,
                                         std::string_view instance) {
  if (found.empty()) return std::nullopt;
  // Windows: the window's screen by its device, without going through the names.
  if (!instance.empty()) {
    const std::string key = monitor_instance_from_interface(instance);
    for (const DisplayFacts& facts : found) {
      if (monitor_instance_from_interface(facts.connector) == key) return facts;
    }
  }
  // The only screen whose EDID reads, unless the system named another one: its output, or its device.
  const bool other_device = !instance.empty() && found.front().connector.starts_with("DISPLAY\\");
  if (found.size() == 1 && !other_device && !names_an_output(wanted)) return found.front();
  // "card1-DP-2": the output's name is what follows the first dash. Two cards (iGPU and dGPU) can each carry
  // a "DP-1": SDL does not say the card, the EDID's name then separates those outputs.
  std::vector<const DisplayFacts*> by_output;
  for (const DisplayFacts& facts : found) {
    const std::size_t dash = facts.connector.find('-');
    if (dash == std::string::npos || dash + 1 >= facts.connector.size()) continue;
    if (names_output(wanted, std::string_view(facts.connector).substr(dash + 1))) by_output.push_back(&facts);
  }
  if (by_output.size() == 1) return *by_output.front();
  std::optional<DisplayFacts> named;
  for (const DisplayFacts& facts : found) {
    if (!by_output.empty() && std::ranges::find(by_output, &facts) == by_output.end()) continue;
    if (facts.name.empty() || wanted.find(facts.name) == std::string_view::npos) continue;
    if (!named) {
      named = facts;
      continue;
    }
    named->connector.clear();  // a second screen with the same name: which output carries the window is
                               // unknown
    named->vrr_armed.reset();
    // The capability is the output's (DRM vrr_capable): kept only when both outputs say the same.
    if (named->vrr != facts.vrr) named->vrr.reset();
  }
  if (named) return named;
  // None recognised (a name with neither the output nor the EDID's, the same output on two cards, or an
  // output whose EDID does not read): unknown rather than another screen's peak, black and VRR floor.
  return std::nullopt;
}

std::optional<DisplayFacts> read_display(std::string_view wanted, std::string_view instance) {
  std::optional<DisplayFacts> picked = pick_display(connected_displays(), wanted, instance);
#if defined(__linux__)
  if (picked && !picked->connector.empty()) picked->vrr_armed = vrr_armed_now(picked->connector);
#endif
  return picked;
}

// --- VRR armed right now ---

std::optional<bool> vrr_armed_now([[maybe_unused]] std::string_view connector) {
#if defined(__linux__)
  if (connector.empty()) return std::nullopt;
  auto output = DrmOutput::open(std::filesystem::path("/sys/class/drm") / std::string(connector));
  return output ? output->armed() : std::nullopt;
#else
  return std::nullopt;
#endif
}

}  // namespace kirari::app::play
