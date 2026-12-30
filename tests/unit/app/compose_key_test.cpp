// The kept composition's key: it changes with what the composed image shows, not with the OSD.
#include "app/play/session/compose_key.h"

#include <memory>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

subs::SubtitleFrame line(std::uint64_t generation, int dst_y) {
  auto atlas = std::make_shared<subs::SubtitleAtlas>();
  atlas->generation = generation;
  subs::SubtitleFrame frame;
  frame.atlas = atlas;
  frame.rects.push_back(subs::SubtitleRect{.src = {.x = 0, .y = 0, .width = 40, .height = 10},
                                           .dst_x = 100,
                                           .dst_y = dst_y,
                                           .color = {255, 255, 255, 255}});
  return frame;
}

TEST_CASE("Composition key: changes with subtitles, size, grade, not with the OSD alone", "[app][compose]") {
  RingFrame frame;
  frame.slot = 2;
  frame.generation = 1;
  frame.ready_value = 10;
  ComposeState state;
  state.grade_serial = 3;
  const ComposeKey base = compose_key(&frame, nullptr, 1920, 1080, 0, state);
  // The OSD is not in the key's request: same image, same subtitles, same key.
  CHECK(reusable(base, compose_key(&frame, nullptr, 1920, 1080, 0, state)));
  // Without subtitles, the playback bar moves nothing.
  CHECK(reusable(base, compose_key(&frame, nullptr, 1920, 1080, 120, state)));
  CHECK_FALSE(reusable(std::nullopt, base));

  // New image: same slot rewritten, another slot, another ring, black image.
  RingFrame next = frame;
  next.ready_value = 12;
  CHECK_FALSE(reusable(base, compose_key(&next, nullptr, 1920, 1080, 0, state)));
  next = frame;
  next.slot = 3;
  CHECK_FALSE(reusable(base, compose_key(&next, nullptr, 1920, 1080, 0, state)));
  next = frame;
  next.generation = 2;
  CHECK_FALSE(reusable(base, compose_key(&next, nullptr, 1920, 1080, 0, state)));
  CHECK_FALSE(reusable(base, compose_key(nullptr, nullptr, 1920, 1080, 0, state)));

  // Subtitles: appearance, new content, move, rise above the bar.
  const subs::SubtitleFrame a = line(5, 900);
  const ComposeKey with_a = compose_key(&frame, &a, 1920, 1080, 0, state);
  CHECK_FALSE(reusable(base, with_a));
  CHECK(reusable(with_a, compose_key(&frame, &a, 1920, 1080, 0, state)));
  const subs::SubtitleFrame b = line(6, 900);
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &b, 1920, 1080, 0, state)));
  const subs::SubtitleFrame moved = line(5, 880);
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &moved, 1920, 1080, 0, state)));
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &a, 1920, 1080, 120, state)));
  // An atlas without a rectangle draws nothing.
  subs::SubtitleFrame empty = a;
  empty.rects.clear();
  CHECK(reusable(base, compose_key(&frame, &empty, 1920, 1080, 0, state)));

  // Target size.
  CHECK_FALSE(reusable(base, compose_key(&frame, nullptr, 2560, 1440, 0, state)));

  // What the screen holds: grade, finish, shape, output.
  const auto changed = [&](auto edit) {
    ComposeState other = state;
    edit(other);
    return !reusable(base, compose_key(&frame, nullptr, 1920, 1080, 0, other));
  };
  CHECK(changed([](ComposeState& s) { ++s.grade_serial; }));
  CHECK(changed([](ComposeState& s) { s.final_scaler = FinalScaler::EwaLanczos; }));
  CHECK(changed([](ComposeState& s) { s.deband = true; }));
  CHECK(changed([](ComposeState& s) { s.area.top = 0.13; }));
  CHECK(changed([](ComposeState& s) { s.sar = 4.0 / 3.0; }));
  CHECK(changed([](ComposeState& s) { s.crop = {0.0F, 60.0F, 1920.0F, 1020.0F}; }));
  CHECK(changed([](ComposeState& s) { s.transfer = 16; }));
  CHECK(changed([](ComposeState& s) { s.primaries = 7; }));
  CHECK(changed([](ComposeState& s) { s.max_luma = 1000.0F; }));
  // While paused, a change of sharpness or Anime4K shows at once.
  CHECK(changed([](ComposeState& s) { s.sharpness = 3; }));
  CHECK(changed([](ComposeState& s) { s.anime4k = 1; }));
  // So do the film grain and the flash limiter, which may also learn its gains while the image is held.
  CHECK(changed([](ComposeState& s) { s.grain = 0.5; }));
  CHECK(changed([](ComposeState& s) { s.flash = media::FlashDim{.gain = 0.2F}; }));

  // A subtitle that only changes colour, or only its place in the atlas, is recomposed.
  subs::SubtitleFrame recolored = a;
  recolored.rects[0].color = {255, 255, 0, 255};
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &recolored, 1920, 1080, 0, state)));
  subs::SubtitleFrame translucent = a;
  translucent.rects[0].color.a = 128;
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &translucent, 1920, 1080, 0, state)));
  subs::SubtitleFrame shifted = a;
  shifted.rects[0].src.y = 10;
  CHECK_FALSE(reusable(with_a, compose_key(&frame, &shifted, 1920, 1080, 0, state)));
}

}  // namespace
}  // namespace kirari::app::play
