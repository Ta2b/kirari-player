// State of the playback interface, separate from its drawing (controls_draw.cpp) and tested alone: visibility
// and fade according to mouse activity, dragging on the progress bar, volume and mute, short messages, and
// the choice of recomposing the interface or not.
//
// As in mpv, VLC or YouTube: the bar appears at the slightest mouse movement, stays as long as playback is
// paused, a menu is open or the mouse is over it, and fades out after kHideAfterUs of inactivity. On OLED
// (set_oled_care), a pause without activity also fades out the bar after kPausedHideUs: a still image and a
// motionless bar would mark the panel.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/session/chapters.h"
#include "app/play/session/input.h"
#include "app/play/ui/button_motion.h"
#include "app/play/ui/motion.h"
#include "core/frame.h"
#include "core/messages.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::int64_t kHideAfterUs = 2'000'000;    // inactivity before fading out
inline constexpr std::int64_t kPausedHideUs = 20'000'000;  // OLED: while paused, inactivity before fading out
inline constexpr std::int64_t kFadeUs = 200'000;           // fade duration
inline constexpr std::int64_t kToastUs = 1'600'000;        // duration of a short message, a few words long
inline constexpr std::int64_t kNoticeUs = 4'000'000;       // duration of a notice to read (quality lost,
                                                           // fallback)
inline constexpr std::int64_t kNoticeCharUs = 70'000;      // a long notice lasts longer, 70 ms per character
inline constexpr std::int64_t kNoticeMaxUs = 8'000'000;
inline constexpr std::int64_t kNoticeResumeUs =
    1'500'000;  // a notice cut by a short message resumes this long at least
inline constexpr std::size_t kNoticesKept = 6;
inline constexpr std::int64_t kDragSeekUs = 120'000;        // seeks at most at this pace while dragging
inline constexpr std::int64_t kUiFrameUs = 16'000;          // interface recomposed at most at ~60 Hz
inline constexpr std::int64_t kMorphUs = 160'000;           // play ⇄ pause: the icon's transformation
inline constexpr std::int64_t kPositionStepUs = 1'000'000;  // displayed position: per second, like the clock
inline constexpr float kMaxVolume = 1.5F;                   // 150 %; cmd::SetVolume accepts up to 2
inline constexpr float kVolumeStep = 0.05F;

// The place of short messages when the menu is open: its footer, to the right of Undo and Redo, in window
// pixels. A message placed above the bar fell on the bottom of the menu; it is read where one is looking, and
// the menu's errors are now in a single place.
struct ToastSlot {
  float left = 0.0F;
  float top = 0.0F;
  float right = 0.0F;
  float bottom = 0.0F;
};

// What the session shows, read by the drawing at each interface frame.
struct ControlsView {
  std::int64_t position_us = kNoPts;
  std::int64_t sought_us = kNoPts;  // the last exact seek's target; kNoPts: none
  std::int64_t duration_us = 0;     // 0: unknown, the bar does not allow seeking
  bool paused = false;
  bool fullscreen = false;
  bool stats = false;                     // measurement lines (OSD, Tab) displayed
  std::span<const ChapterMark> chapters;  // in order; empty: chapter buttons absent
  bool on_source = false;                 // the shown frame is a source, not an interpolated instant
  std::optional<ToastSlot> toast_slot;    // the menu is open: short messages go into its footer
  // A step of the chain opened without it (stage_panel_note): an amber dot on the wheel, the reason in a
  // tooltip. The opening's short message passes; this indicator stays as long as the chain has not changed.
  std::string_view chain_note;
  // Where the chapters are read. A seek to a chapter shows the image on screen at its start, whose own pts
  // comes up to one frame before it: read at position_us, a paused player would stay in the previous chapter.
  std::int64_t chapter_us() const { return std::max(position_us, sought_us); }
};

// --pause-at: does the current playback show the first source frame with pts at_us or after? An interpolated
// instant does not count: two playbacks thus stop on the same frame.
inline bool pause_reached(const ControlsView& view, std::int64_t at_us) {
  return !view.paused && view.on_source && view.position_us != kNoPts && view.position_us >= at_us;
}

// Displayed time: "4:05", "12:34", or "1:02:03" when the duration exceeds an hour (same width for the
// position and the duration). "--:--" for an unknown time.
std::string format_clock(std::int64_t us, std::int64_t duration_us);

// Upward shift of the bottom subtitles (bottom of the text at text_bottom) so that they stay above a bar of
// height reserved, on an output of height height; 0 if they already are.
float subtitle_lift(float text_bottom, float height, float reserved);
// Among subtitle rectangles (top, bottom), those of the block stuck to the bottom of the image: starting from
// the lowest, we go up as long as the gap with the next rectangle stays within a line (5 % of the height). A
// typeset sign in the lower half, separate from the dialogue, is not part of it and does not go up with it.
// Returns one flag per rectangle, in the given order; only those of the lower half count.
std::vector<bool> bottom_cluster(std::span<const std::pair<float, float>> spans, float height);
// The lift requested from libass (subs::RenderTarget::line_lift) for a bar of reserved pixels on an output of
// height pixels: the share of the height the bar takes, at most half; 0 without a bar.
float line_lift(int reserved, int height);
// The pixels the bar reserves at an edge of the output (UiFrame::bottom, UiFrame::top), following its fade:
// the subtitles and the messages move with the bar instead of jumping by its whole height as soon as it
// starts to show. Steps of kBarReserveStep pixels bound the libass renders a fade asks for (each new lift is
// a new request).
inline constexpr int kBarReserveStep = 8;
int bar_reserve(float bar_height, float opacity);

// Bar fraction ↔ time, bounded to [0, 1] and [0, duration].
double fraction_of(std::int64_t position_us, std::int64_t duration_us);
std::int64_t time_at(double fraction, std::int64_t duration_us);
// The remaining time, at least 0; kNoPts ("--:--") as long as the position is unknown: before the first
// frame, and when moving to the next episode while the card fades out. duration − kNoPts overflowed (seen
// under UBSan, two chained episodes).
std::int64_t remaining_us(std::int64_t position_us, std::int64_t duration_us);

// The address typed in the subtitles' menu (overlay/track_menu.h).
struct SubtitleLinkField {
  bool open = false;   // the menu shows the field instead of the tracks
  bool focus = false;  // it just opened: the keyboard goes to it
  // Asked for, the keyboard is not there yet: ImGui gives it two frames later, which are to be drawn at once.
  // Until then a letter of the address would be a shortcut of the player ("q" closes it).
  bool waiting = false;
  bool refused = false;  // Enter on something else than an https address: the menu says so
  std::array<char, 2048> text{};
  bool opening() const { return open && (focus || waiting); }
};

class Controls {
 public:
  // Movement, click or wheel: the bar appears (fade) and the fade-out delay starts again.
  void activity(std::int64_t now_us);
  // Playback resumes: a bar shown by the pause stays the usual delay, then fades, instead of vanishing.
  void resumed(std::int64_t now_us);
  // The mouse left the window: the bar fades out without waiting (except while paused or in the menu).
  void pointer_left(std::int64_t now_us);
  // Mouse over the bar, menu open or dragging: the bar stays.
  void set_held(bool held) { held_ = held; }
  // "Watch credits": this next episode's card does not come back (another video clears it).
  void dismiss_next(std::string next) { dismissed_next_ = std::move(next); }
  bool next_dismissed(std::string_view next) const {
    return !dismissed_next_.empty() && dismissed_next_ == next;
  }
  // The appearance of the pieces put above the bar (motion.h): the next episode card and "Skip opening".
  // During their movement, and once at its end, the interface is recomposed (needs_frame).
  Appear& next_card_motion() { return next_card_; }
  Appear& skip_motion() { return skip_pill_; }
  // OLED screen: the pause no longer holds the bar beyond kPausedHideUs without activity.
  void set_oled_care(bool on) { oled_care_ = on; }
  // OLED care, paused for kPausedHideUs without activity: the bar and the cards above it leave the screen.
  bool oled_rest(std::int64_t now_us, bool paused) const {
    return paused && oled_care_ && active_at_ && now_us - *active_at_ >= kPausedHideUs;
  }

  // Bar opacity: 1 visible, 0 faded out, in between during a fade.
  float opacity(std::int64_t now_us, bool paused) const;
  bool shown(std::int64_t now_us, bool paused) const { return opacity(now_us, paused) > 0.0F; }
  // The cursor hides with the bar, except outside the window.
  bool cursor_hidden(std::int64_t now_us, bool paused) const;

  // Volume (gain 0 to kMaxVolume) and mute; each change returns the command for audio.
  float volume() const { return volume_; }
  bool muted() const { return muted_; }
  cmd::SetVolume set_volume(float volume);  // bounds, and leaves mute
  // The saved volume, applied when a video or the home screen opens: no gesture of the user, mute stays.
  void restore_volume(float volume);
  cmd::SetVolume step_volume(float delta);
  cmd::SetVolume toggle_mute();
  cmd::SetVolume volume_command() const { return {.gain = muted_ ? 0.0F : volume_}; }

  // Click on the image, outside the bar: the single click pauses (or resumes), once the interval of a double
  // click has passed (PlayerUi::route_clicks); the second of a double click, counted by SDL, toggles full
  // screen, and the first one then paused nothing. Beyond that, nothing.
  enum class VideoClick : std::uint8_t { TogglePause, Fullscreen };
  static std::optional<VideoClick> click(int clicks);

  // Progress bar. Click: the head follows the mouse (press); dragging: seeks to the keyframe, at most every
  // kDragSeekUs and only if the target changed; on release, an exact seek. A release without a valid pointer
  // (nothing: the window lost the focus, or the mouse left it, before the button came up) seeks where the
  // drag was, not to 0:00.
  void press(double fraction);
  std::optional<cmd::Seek> drag_to(double fraction, std::int64_t duration_us, std::int64_t now_us);
  cmd::Seek release(std::optional<double> fraction, std::int64_t duration_us);
  bool dragging() const { return dragging_; }
  // The mouse stopped, button held, on a target the pace of kDragSeekUs had refused: its seek is now due.
  bool drag_seek_due(std::int64_t now_us, std::int64_t duration_us) const;
  void cancel_drag() { dragging_ = false; }  // its release fell outside the bar's frames
  // Fraction displayed while dragging (the head follows the mouse, not the frame).
  std::optional<double> drag_fraction() const {
    return dragging_ ? std::optional(drag_fraction_) : std::nullopt;
  }

  // Short message (volume, track, setting), at the top of the screen; a long one stays longer, to be read.
  void notify(const i18n::Translated& text, std::int64_t now_us);
  // Notice to read (quality lost, engine fallback): shown longer than a short message, and after those that
  // are waiting instead of replacing them. A short message goes first for the time it is displayed, then the
  // notice resumes.
  void warn(const i18n::Translated& text, std::int64_t now_us);
  // Message from before playback (installation, fallback): set aside, shown at the first frame, like notices.
  // until_seen: the end of a work left alone for hours. It then stays, after the other messages, until the
  // user's next gesture (seen), and for its reading time from there.
  void defer(const i18n::Translated& text, bool until_seen = false);
  void show_deferred(std::int64_t now_us);
  // What the playback waits for: shown under the other messages for as long as it is waited for. Nothing: no
  // longer.
  void wait_for(const std::optional<i18n::Translated>& what);
  // The user made a gesture (mouse, key): what waited for it is being read.
  void seen(std::int64_t now_us);
  // Forgets the message on screen and the waiting notices, not the deferred ones nor those not seen yet: they
  // spoke of a video that has ended.
  void clear_messages();
  std::optional<std::string_view> toast(std::int64_t now_us) const;
  float toast_opacity(std::int64_t now_us) const;
  // The height the message took from the bottom of the last frame (0: none there): the subtitles stay above.
  void set_toast_reserve(float height) { toast_reserve_ = height; }
  float toast_reserve() const { return toast_reserve_; }

  // Should the interface be recomposed at this round? Yes after an input (input_pending), during a fade or a
  // message, when the displayed position changes by a step, and once after the bar has faded out (to take it
  // off the screen). Never more often than kUiFrameUs.
  bool needs_frame(std::int64_t now_us, const ControlsView& view, bool input_pending) const;
  // The interface has just been recomposed with view; drawn: something was visible.
  void framed(std::int64_t now_us, const ControlsView& view, bool drawn);
  bool drawn() const { return drawn_; }
  // The play icon that becomes pause, and the reverse, over kMorphUs after the change: 0 play, 1 pause.
  float play_pause_shape(std::int64_t now_us, bool paused) const;

  // A fade, a message about to pass, a card or the play icon in motion: the loop does not sleep more than one
  // interface frame (kUiFrameUs), otherwise the animation follows the video's pace, or 30 Hz while paused.
  bool animating(std::int64_t now_us, bool paused) const;

  // The springs of the bar's buttons, from one frame to the next (button_motion.h).
  ButtonMotions& buttons() { return buttons_; }
  SubtitleLinkField& subtitle_link() { return subtitle_link_; }

 private:
  bool fading_in(std::int64_t now_us) const;
  // Something changes at each frame: a fade, the play icon or a card in motion; not a still message.
  bool fading(std::int64_t now_us, bool paused) const;

  ButtonMotions buttons_;
  SubtitleLinkField subtitle_link_;

  std::optional<std::int64_t> active_at_;  // last activity; nothing: never shown
  std::int64_t shown_since_ = 0;           // start of the fade-in
  bool left_ = false;                      // mouse outside the window
  std::int64_t left_at_ = 0;
  bool held_ = false;
  std::string dismissed_next_;
  Appear next_card_;
  Appear skip_pill_;
  bool oled_care_ = false;
  float volume_ = 1.0F;
  bool muted_ = false;
  bool dragging_ = false;
  double drag_fraction_ = 0.0;
  std::optional<std::int64_t> drag_seek_at_;
  std::int64_t drag_target_us_ = -1;
  struct Notice {
    std::string text;
    std::int64_t at_us = 0;
    std::int64_t duration_us = kNoticeUs;
  };
  struct Deferred {
    std::string text;
    bool until_seen = false;
  };
  bool brief_shown(std::int64_t now_us) const;
  const Notice* notice_at(std::int64_t now_us) const;
  // The message that waits for the user, once the others have passed. On OLED it leaves the screen after
  // kPausedHideUs, and comes back with the gesture.
  const std::string* standing_at(std::int64_t now_us) const;
  // The message that neither fades nor ends by itself: what the playback waits for, or the one above.
  const std::string* still_at(std::int64_t now_us) const;

  std::string toast_;
  std::vector<Deferred> deferred_;
  std::vector<std::string> standing_;  // until seen, the first one shown
  std::int64_t standing_since_us_ = 0;
  std::string waited_for_;
  std::vector<Notice> notices_;  // in order: each one starts when the previous one ends
  std::int64_t toast_at_us_ = 0;
  std::int64_t toast_us_ = kToastUs;  // how long toast_ stays, after its length
  std::optional<std::int64_t> framed_at_;
  std::int64_t framed_position_step_ = -1;
  bool framed_paused_ = false;
  bool framed_visible_ = false;  // the bar or a message, not only a card
  std::string framed_toast_;
  float toast_reserve_ = 0.0F;
  bool framed_rest_ = false;
  bool framed_fading_ = false;
  std::uint64_t framed_chapters_ = 0;   // fingerprint of the last frame's chapters
  std::int64_t paused_changed_us_ = 0;  // the last pause change seen by framed, for the transformation
  bool drawn_ = false;
};

// A volume step or the mute, during playback as on the home screen: the volume changes and a short message
// says it. Returns the command for audio; nothing, and no message, for another input.
std::optional<cmd::SetVolume> change_volume(Controls& controls, const Input& input, std::int64_t now_us);

}  // namespace kirari::app::play
