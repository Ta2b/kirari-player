// What an HDR10 output announces (output_announcement.h), system by system: the reference white the last pass
// imitates, and the peak told to the display.
#include "app/play/screen/output_announcement.h"

#include <optional>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("HDR10 announcement: the reference white, system by system", "[app][screen]") {
  struct Case {
    const char* what;
    ReferenceFacts facts;
    double nits;
  };
  const Case cases[] = {
      {"KDE, --hdr-metadata: the white of its slider",
       {.automatic = true, .option = 203.0, .compositor = 280.0},
       280.0},
      {"KDE, --hdr-metadata=250: the value asked for", {.option = 250.0, .compositor = 280.0}, 250.0},
      {"GNOME, X11: no white known, the option's default", {.automatic = true, .option = 203.0}, 203.0},
      {"nothing known, nothing asked for", {.automatic = true}, 203.0},
      // Windows shows an application's PQ as it is: neither the option nor a white scales it.
      {"Windows", {.windows = true, .automatic = true, .option = 250.0, .compositor = 280.0}, 203.0},
  };
  for (const Case& c : cases) {
    INFO(c.what);
    CHECK(sdr_reference_nits(c.facts) == c.nits);
  }
}

TEST_CASE("HDR10 announcement: the peak and the last pass, output by output", "[app][screen]") {
  struct Case {
    const char* what;
    OutputFacts facts;
    OutputAnnouncement wanted;
  };
  const OutputFacts graded{
      .metadata = true, .hdr10 = true, .graded = true, .graded_nits = 700.0, .screen_nits = 1000.0};
  OutputFacts x11 = graded;
  x11.hdr10 = false;  // no HDR10 among the surface's formats: libplacebo falls back to sRGB
  OutputFacts hdr_source = graded;
  hdr_source.graded = false;
  OutputFacts unknown_screen = hdr_source;
  unknown_screen.screen_nits.reset();
  OutputFacts silent = graded;
  silent.metadata = false;
  OutputFacts silent_source = hdr_source;
  silent_source.metadata = false;
  const Case cases[] = {
      {"Windows or KDE in HDR, graded: the grade's peak", graded, {.compress = true, .max_nits = 700.0}},
      {"X11, or an SDR screen: nothing", x11, {}},
      {"an HDR source, no grade: the screen's peak", hdr_source, {.compress = false, .max_nits = 1000.0}},
      {"an HDR source, the screen unknown: plain HDR10", unknown_screen, {}},
      {"--no-hdr-metadata, graded", silent, {}},
      {"--no-hdr-metadata, an HDR source", silent_source, {}},
  };
  for (const Case& c : cases) {
    INFO(c.what);
    CHECK(output_announcement(c.facts) == c.wanted);
  }
}
