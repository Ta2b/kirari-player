// What an HDR10 output announces to the display and what the grade's last pass compresses for
// (--hdr-metadata), from what the system, the option, the grade and the swapchain give. The swapchain's
// format itself is libplacebo's choice, among those the surface offers. Pure.
#pragma once

#include <optional>

namespace kirari::app::play {

// The SDR white the display gives to an application's PQ.
struct ReferenceFacts {
  bool windows = false;              // the player runs under Windows
  bool automatic = false;            // --hdr-metadata without a value: the compositor's white
  std::optional<double> option;      // --hdr-metadata=<nits>, or its default next to `automatic`
  std::optional<double> compositor;  // the white the compositor gives (KDE)
};
double sdr_reference_nits(const ReferenceFacts& facts);

struct OutputFacts {
  bool metadata = false;              // --hdr-metadata, automatic or with a value
  bool hdr10 = false;                 // the acquired swapchain image is in PQ
  bool graded = false;                // the loaded grade writes PQ
  double graded_nits = 0.0;           // the grade's peak, in content units
  std::optional<double> screen_nits;  // the screen contract's peak, in content units
};
struct OutputAnnouncement {
  bool compress = false;  // the last pass runs, towards the panel's peak
  double max_nits = 0.0;  // the announced maximum; 0: plain HDR10, which libplacebo announces at 10,000 nits
  friend bool operator==(const OutputAnnouncement&, const OutputAnnouncement&) = default;
};
OutputAnnouncement output_announcement(const OutputFacts& facts);

}  // namespace kirari::app::play
