// The display model: what the panel shows, and in which units the player must target it.
//
// - Content → panel scale. KWin shows the reference white of PQ content (203 cd/m², BT.2408) at the reference
//   white set by the user (the "SDR brightness"): the panel shows content × reference / 203. The panel's
//   peak, in content units, is therefore peak × 203 / reference. Windows shows PQ as is (scale 1).
// - Small-window peak and limiter (ABL): L_max(area), the highest luminance the panel holds when a share
//   `area` of the image is white. An OLED panel follows the curve of a QD-OLED 27" 4K (RTINGS, PG27UCDM, the
//   panel of the MAG 272U E16): 1016 / 460 / 367 / 310 / 261 cd/m² at 2 / 10 / 25 / 50 / 100%, scaled to its
//   peak; an LCD holds its peak over the whole area.
#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace kirari::render {

inline constexpr double kContentReferenceNits = 203.0;

// The per-area limiter is in the display contract (DisplayContract::abl, default_abl).
struct DisplayModel {
  double panel_peak_nits = 1000.0;                // the panel's peak, in displayed cd/m²
  double reference_nits = kContentReferenceNits;  // the compositor's reference white

  // Panneau = contenu × scale().
  double scale() const;
  // The peak to target in the PQ signal.
  double content_peak_nits() const;
};

// --hdr-metadata: what the output announces to KWin and what the grade's "kwin" pass targets.
// max_content_nits is the content peak (announced to the swapchain: KWin scales it to its white, panel =
// content × reference / 203); panel_peak_nits, the same peak in displayed nits, which the pass clips.
struct KwinHint {
  double panel_peak_nits = 0.0;
  double max_content_nits = 0.0;
};
KwinHint kwin_hint(double content_peak_nits, double reference_nits);

// The display contract: what the player knows about the panel, in displayed nits, and what follows from it in
// content units. k = reference / 203: KWin shows content × k (see above).
struct Chromaticities {
  double rx = 0.0, ry = 0.0, gx = 0.0, gy = 0.0, bx = 0.0, by = 0.0, wx = 0.0, wy = 0.0;
  friend bool operator==(const Chromaticities&, const Chromaticities&) = default;
};
inline constexpr std::array<double, 5> kAblAreas{0.02, 0.10, 0.25, 0.50, 1.00};
struct DisplayContract {
  double reference_nits = kContentReferenceNits;  // the compositor's reference white
  double panel_peak_nits = 1000.0;                // panel peak, displayed cd/m²
  std::array<double, 5> abl{};                    // L_max at the kAblAreas areas, displayed cd/m²
  std::optional<Chromaticities> primaries;        // from the EDID; nothing: unknown
  double min_nits = 0.0;                          // announced black, displayed cd/m²
  bool oled = false;
  bool from_compositor = false;  // the reference and the peak read from the compositor (KDE), not assumed
  // Where the peak comes from, for the log: without KDE, SDL headroom or EDID, the 1000 nits are only a
  // default value.
  enum class PeakSource : std::uint8_t { Default, Compositor, Headroom, Edid };
  PeakSource peak_source = PeakSource::Default;
  // Where the limiter curve comes from: the system's full-field value (DXGI), DisplayID, the EDID's MaxFALL,
  // or the default QD-OLED table.
  enum class AblSource : std::uint8_t { Default, System, DisplayId, Edid };
  AblSource abl_source = AblSource::Default;

  double k() const { return reference_nits > 0.0 ? reference_nits / kContentReferenceNits : 1.0; }
  double content_peak_nits() const { return panel_peak_nits / k(); }      // C_pk
  double content_frame_average_nits() const { return abl.back() / k(); }  // content MaxFALL
  friend bool operator==(const DisplayContract&, const DisplayContract&) = default;
};
// The HDR10 metadata of the v2 contract, in content units: KWin shows content × k, so it scales them back to
// the display as they are. Primaries from the EDID, otherwise Display P3; black and MaxFALL divided by k;
// max_luma = max_cll = C_pk.
struct ContractMetadata {
  Chromaticities primaries;
  double min_luma = 0.0;
  double max_luma = 0.0;
  double max_cll = 0.0;
  double max_fall = 0.0;
  friend bool operator==(const ContractMetadata&, const ContractMetadata&) = default;
};
inline constexpr Chromaticities kDisplayP3{0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290};
ContractMetadata contract_metadata(const DisplayContract& contract);

// L_max per area without a measurement: for an OLED, the measured QD-OLED curve scaled to the panel's peak
// (peak × oled_abl_ratio: an 800 cd/m² panel does not hold at full field the 261 of a 1016 QD-OLED); the peak
// everywhere for an LCD.
std::array<double, 5> default_abl(double panel_peak_nits, bool oled);
// L_max per area when the display says what it holds at full field (DXGI MaxFullFrameLuminance, DisplayID,
// the EDID's MaxFALL): the shape of the QD-OLED curve, in log, fitted between the peak (2%) and this value
// (100%). Full field at the peak or above: the peak everywhere.
std::array<double, 5> abl_to_full_frame(double panel_peak_nits, double full_frame_nits);

// The share of L_max(2%) that the QD-OLED curve keeps at this area (1 at 2% and below, 0.257 at 100%).
double oled_abl_ratio(double area);

}  // namespace kirari::render
