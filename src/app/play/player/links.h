// What the playback session (main thread) exchanges with the rest of the player.
//
// The session knows neither SDL, nor libplacebo, nor the threads: it talks to interfaces, which player.cpp
// connects to the real modules and which the tests replace with doubles.
// - MainInbox: what the other threads send to the main thread (ring frames, subtitles, end of stream,
//     refusals). main never waits for it: it empties it between two vsyncs (drain).
//   - Stages: the mailboxes of the source, gpu, audio and subs threads, as seen from main.
//   - Screen: the window, composition and presentation (render and present).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>

#include "app/play/session/osd_line.h"
#include "app/play/session/present_level.h"
#include "chain/plan/chain_shape.h"
#include "chain/run/pair_marks.h"
#include "chain/run/stage_blame.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/ring.h"
#include "core/shown_area.h"
#include "core/types.h"
#include "core/vblank_clock.h"
#include "media/read_extent.h"
#include "subs/subtitle_frame.h"
#include "subs/subtitle_renderer.h"

struct ImDrawData;

namespace kirari::app::play {

// --- Main's mailbox: end of stream and refusals ---

// The source has delivered its last frame and its last packet for this epoch.
struct StreamEnded {
  std::uint32_t epoch = 0;
  media::ReadExtent read;  // unknown by default
};

// A thread has stopped or refused something: displayed as is. fatal stops playback (thread stopped,
// unreadable file).
struct StageRefusal {
  std::string stage;  // "source", "gpu", "audio", "subs"
  Refusal refusal;
  bool fatal = false;
};

// The subtitle answers already received miss a line read since (subs::SubtitleSink::outdated).
struct SubtitlesOutdated {};

using MainInbox = Inbox<RingFrame, subs::SubtitleFrame, StreamEnded, StageRefusal, SubtitlesOutdated>;
inline constexpr MainInbox::Bounds kMainInboxBounds{kMaxRingSlots, subs::kMaxPendingRequests, 4, 64, 1};

// Next message without waiting, or nothing: a single lock.
inline std::optional<MainInbox::Message> try_take(MainInbox& inbox) {
  return inbox.try_pop();
}

// --- Other threads' mailboxes ---

// The other threads' mailboxes. Each send can fail on a full bound: false, the message is not taken, the
// session reports it and goes on.
class Stages {
 public:
  virtual ~Stages() = default;
  // Flush{epoch} to source, gpu, audio and subs, in this order.
  virtual bool flush(std::uint32_t epoch) = 0;
  // cmd::Seek to the source thread, always after flush (protocol of media/source.h).
  virtual bool seek(const cmd::Seek& seek) = 0;
  // Master clock playback: Play from media_us (position of the epoch's first frame), or Pause.
  virtual bool play(std::uint32_t epoch, std::int64_t media_us) = 0;
  virtual bool pause() = 0;
  // A slot goes back to the gpu thread (protocol of core/ring.h).
  virtual bool slot_free(const SlotFree& free) = 0;
  // The gpu thread no longer has a frame in progress: after StreamEnded, the end of playback no longer waits
  // for a slow chain (an engine's first run), only for the one-second grace.
  virtual bool idle() const { return true; }
  // Requests the subtitle image for an output pts; the answer arrives in MainInbox.
  virtual bool request_subtitles(const subs::RenderRequest& request) = 0;
  // No next line is known after pts_us (delay_us: the subtitle delay): the subtitle track is read ahead up to
  // it. It arrives like the other lines, in a later answer or through SubtitlesOutdated.
  virtual void find_next_line(std::int64_t /*pts_us*/, std::int64_t /*delay_us*/) {}
  // Sound setting (cmd::SetVolume, cmd::SetAudioDelay) to the audio thread; true without an audio track.
  virtual bool audio(const Command& command) = 0;
  // Sync to the screen: the playback speed that aligns the output with the vsyncs. Other than 1, the host
  // clock leads at this speed and audio follows it; 1, audio leads again. false: the audio mailbox is full,
  // nothing changed.
  virtual bool set_speed(double /*speed*/) { return true; }
  // The leading audio no longer provides a clock (unreadable track, gap, late start, end before the video):
  // the host clock leads in its place, from media_us, until the next Flush. A host clock that already leads
  // and still waits for the sound to resume starts. false: nothing changed (no audio, or the host leads).
  virtual bool audio_lost(std::uint32_t /*epoch*/, std::int64_t /*media_us*/) { return false; }
  // The next frame is far ahead of the one on screen, which ends at shown_end_us. If the sound jumps there
  // too (core/timestamp_jump.h), a leading host clock goes there at once; a leading audio does it by itself.
  // false: nothing changed.
  virtual bool follow_jump(std::uint32_t /*epoch*/, std::int64_t /*shown_end_us*/, std::int64_t /*next_us*/) {
    return false;
  }
  // No sound can come before a frame leaves: there is no audio output, or the source has been stopped on a
  // frame it cannot deliver, and audio has played every packet read before it.
  virtual bool sound_exhausted() const { return false; }
  // cmd::Quit to all threads.
  virtual void quit() = 0;
};

// --- Screen ---

// Size of the output image, in pixels: the window, or the screen in full screen.
struct OutputSize {
  int width = 0;
  int height = 0;
  friend bool operator==(const OutputSize&, const OutputSize&) = default;
};

// An acquisition longer than this waited for the screen (an image returned by the compositor or the driver at
// a vsync); shorter, it found a free image.
inline constexpr std::int64_t kAcquireBlockedUs = 1'000;
// A longer presentation is reported to the log, with its steps (placebo_screen.cpp): at 60 Hz, six missed
// frames.
inline constexpr std::int64_t kSlowPresentUs = 100'000;
// Is the n-th slow presentation (n ≥ 1) written? The first 10, then one in 100. Pure.
constexpr bool slow_present_logged(int n) {
  return n >= 1 && (n <= 10 || n % 100 == 0);
}

// What a presentation cost, measured by the screen.
struct ScreenTiming {
  std::int64_t acquire_us = 0;  // waiting for a swapchain image (start_frame)
  std::int64_t render_us = 0;   // composition (grade, subtitles, OSD) submitted, acquisition excluded
  // Host instant at which pl_swapchain_swap_buffers returned: the presentation is submitted. This is neither
  // a vsync nor the display time: that one comes from the presentation feedback (visible_us).
  std::int64_t present_us = 0;
  // Time spent in swap_buffers: waiting for the commands of the frames in flight (libplacebo keeps
  // swapchain_depth of them), not for the screen. Waiting for the FIFO queue falls in the acquisition
  // (acquire_us).
  std::int64_t queue_wait_us = 0;
  // Host instant at which the acquisition returned after waiting for an image to be released
  // (kAcquireBlockedUs at least): in FIFO, a vsync has just passed. 0: the acquisition did not wait, this
  // presentation says nothing about the screen's phase.
  std::int64_t vsync_us = 0;
  std::int64_t display_gpu_us = 0;  // GPU time of the display passes (libplacebo, with its delay)
  bool presented = true;            // false: window hidden or minimized, nothing presented
  // Presentation feedback (Timing and Wait levels; all at 0 at the Open level): the identifier of this
  // presentation, and the last feedback read before it (that of an earlier presentation).
  PresentLevel level = PresentLevel::Open;
  std::uint64_t present_id = 0;
  std::uint64_t feedback_id = 0;  // 0: nothing read this round
  std::int64_t target_us = 0;     // target time of the returned presentation (0: none)
  std::int64_t visible_us = 0;    // time at which it appeared, host time
  std::int64_t vsync_k = -1;      // its vblank on the measured grid; −1 without a grid
};

struct ShowRequest {
  const RingFrame* frame = nullptr;                // nullptr: nothing yet, black image
  const subs::SubtitleFrame* subtitles = nullptr;  // nullptr: no subtitle
  std::span<const OsdLine> osd;                    // OSD lines, top left
  const ImDrawData* ui = nullptr;                  // interface (playback bar, menus), on top of everything
  std::uint64_t ui_serial = 0;  // UiFrame::serial: the interface kept as long as it does not change; 0: drawn
  int ui_bottom = 0;           // pixels taken at the bottom by the interface: the bottom subtitles move above
  int ui_top = 0;              // pixels taken at the top by the interface: the OSD moves below
  float ui_scale = 1.0F;       // UiFrame::scale: the OSD follows the interface's size
  double sample_aspect = 1.0;  // the frame's pixel shape (SAR, width / height), stretched by this ratio
  ShownArea area;              // the part of the frame shown, the rest left out (bar_trim.h)
  // Other presentations of the same frame will follow (fixed frame rate, VRR floor, interface or OSD that
  // change between two frames): the screen keeps the composed image and copies it again as long as it has not
  // changed (app/play/session/compose_key.h); false, it composes directly into the target.
  bool redraws_expected = false;
  // The host instant at which the frame must appear (SessionConfig::vsync_index); 0: as soon as possible.
  // Only the TimingAbsolute level in VRR uses it.
  std::int64_t target_us = 0;
  // Pair debugging (pair_marks.h): the shown frame comes from a held or cut pair; drawn on top of the frame
  // like the OSD, outside the kept composition.
  std::optional<PairTint> tint;
};

// The interface image for this round (ui.h): changed requests a presentation even without a new frame. draw
// stays valid until the interface's next recomposition.
struct UiFrame {
  const ImDrawData* draw = nullptr;  // nullptr: nothing to draw
  bool changed = false;
  std::uint64_t serial = 0;      // number of draw's recomposition, which grows with each one
  int bottom = 0;                // pixels taken at the bottom of the screen (visible bar), 0 otherwise
  int top = 0;                   // pixels taken at the top (visible title), 0 otherwise
  float scale = 1.0F;            // the interface's, in this window (ui_scale.h)
  std::int64_t input_at_us = 0;  // the oldest entry this recomposition shows; 0: none
};

class Screen {
 public:
  virtual ~Screen() = default;
  virtual OutputSize size() const = 0;
  // Largest side of a 2D texture of the card that presents, in pixels; 0: unknown.
  virtual int max_texture_side() const { return 0; }
  // Composes then presents; waits at most for the next vsync (FIFO).
  virtual std::expected<ScreenTiming, Refusal> show(const ShowRequest& request) = 0;
  // The frame's slot will no longer be read by main: returns the SlotFree to send to gpu. The value is
  // signalled on the GPU side after the last render that read it, or right after ready_value for a frame
  // never shown.
  virtual SlotFree retire(const RingFrame& frame) = 0;
  // The frame's slot is written (ready_value reached), read without waiting. Shown or rendered before, the
  // frame would make the display queue wait for its write, and behind it every following presentation,
  // interface and OSD included. If it cannot be read: true.
  virtual bool ready(const RingFrame& /*frame*/) const { return true; }
  // The screen's device is lost (TDR, Xid, driver reloaded): the session stops on this refusal, with code
  // DeviceLost, instead of freezing the image. Nothing: it responds.
  virtual std::optional<Refusal> device_lost() const { return std::nullopt; }
  // Write watcher: watch the write of a received frame; the exact time it was seen written, once; and whether
  // a finished write wakes main (otherwise it polls ready).
  virtual void watch(const RingFrame& /*frame*/) {}
  virtual std::optional<std::int64_t> written_at(const RingFrame& /*frame*/) { return std::nullopt; }
  virtual bool wakes_on_write() const { return false; }
  // The vblank grid measured by the presentation feedback, at a fixed refresh rate and with enough
  // observations; nothing at the Open level, in VRR or as long as it is not certain.
  virtual std::optional<core::VblankGrid> vblank_grid() const { return std::nullopt; }
  // A seek or another file: the state held from one frame to the next (peak detection, grade) comes from the
  // previous scene and no longer means anything.
  virtual void new_scene() {}
  virtual void set_fullscreen(bool on) = 0;
  virtual bool fullscreen() const = 0;
};

}  // namespace kirari::app::play
