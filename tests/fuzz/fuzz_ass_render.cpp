// ASS scripts coming from outside (an .ass next to the video, an ASS track of an MKV): read by
// SubtitleTrack::from_ass, then rendered by the patched libass (multithreaded rendering,
// ports/libass/rendu-sur-plusieurs-fils.patch) at several instants and at two resolutions. That code had no
// target: neither OSS-Fuzz (the patch comes from a fork), nor TSan (libass is not instrumented, except in
// ci.yml's TSan job). A forged script (\t, \clip of drawings, extreme \blur and \be, thousands of
// simultaneous events) must neither read nor write outside a buffer, nor race.
//
// The renderer is kept from one input to the next (creating it, with the system fonts, is slow); it forgets
// its last content between two inputs, and the track is new for each input.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <variant>
#include <vector>

#include "fuzz_check.h"
#include "fuzz_targets.h"
#include "subs/ass_library.h"
#include "subs/atlas_pool.h"
#include "subs/subtitle_renderer.h"
#include "subs/subtitle_track.h"

namespace {

// Four threads: what the player asks for (src/app/play/player/pipeline.h), hence the patch's multithreaded
// code.
constexpr int kRenderThreads = 4;

struct Engine {
  kirari::subs::AssLibrary library;
  kirari::subs::SubtitleRenderer renderer;
};

Engine& engine() {
  static Engine instance = [] {
    auto library = kirari::subs::AssLibrary::create();
    kirari::fuzz::require(library.has_value(), "la bibliothèque libass se crée");
    auto renderer = kirari::subs::SubtitleRenderer::create(*library, {.render_threads = kRenderThreads});
    kirari::fuzz::require(renderer.has_value(), "le moteur de rendu se crée");
    return Engine{std::move(*library), std::move(*renderer)};
  }();
  return instance;
}

}  // namespace

int kirari::fuzz::ass_render(const std::uint8_t* data, std::size_t size) {
  Engine& e = engine();
  const std::string_view script(reinterpret_cast<const char*>(data), size);
  auto track = kirari::subs::SubtitleTrack::from_ass(e.library, script);
  if (!track) return 0;

  // Released atlases wait here, as in the subs thread's box; declared before the pool that returns them.
  std::vector<std::unique_ptr<kirari::subs::SubtitleAtlas>> returned;
  kirari::subs::AtlasPool pool{[&returned](std::unique_ptr<kirari::subs::SubtitleAtlas> atlas) {
    returned.push_back(std::move(atlas));
  }};
  constexpr std::array<std::int64_t, 5> kInstantsUs{0, 750'000, 2'500'000, 10'000'000, 600'000'000};
  constexpr std::array<std::array<int, 2>, 2> kSizes{{{640, 360}, {1920, 1080}}};
  for (const auto& [width, height] : kSizes) {
    for (const std::int64_t pts : kInstantsUs) {
      for (auto& atlas : returned) pool.give_back(std::move(atlas));
      returned.clear();
      const kirari::subs::RenderRequest request{
          .pts_us = pts, .epoch = 0, .target = {.width = width, .height = height}};
      // A refusal (full atlas, target out of range) is an allowed answer; only a process stop is a defect.
      (void)e.renderer.render(*track, request, pool);
    }
  }
  // The atlas the renderer still holds goes back into returned before the pool and the track disappear.
  e.renderer.forget();
  return 0;
}
