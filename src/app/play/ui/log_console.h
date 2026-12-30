// The console, over the video, the home screen and a preparation: the log's last lines as they come, for a
// user who looks for what went wrong or is asked for it. It reads and copies; it takes no command. mpv's
// console, without its prompt.
#pragma once

#include <cstdint>
#include <deque>
#include <string>

#include <imgui.h>

#include "core/log_history.h"

namespace kirari::app::play {

class LogConsole {
 public:
  explicit LogConsole(const LogHistory& source = log_history()) : source_(source) {}

  void toggle();
  void close();
  bool is_open() const { return open_; }
  // It has something to show that its last frame did not have.
  bool due() const { return open_ && (!drawn_ || grown_ || copied_s_ > 0.0F || source_.received() != read_); }
  // Its window, at the top of the screen, in an ImGui frame. bar: the pixels the playback bar takes on
  // the right and at the bottom, which it leaves in view while it keeps a few lines.
  void draw(float scale, ImVec2 bar = {});

  // Warnings and errors alone, or every line.
  void show_problems_only(bool only);
  // The lines the console shows, as "Copy" gives them.
  std::string text() const;

 private:
  struct Row {
    LogLine line;
    std::string shown;    // "module: text"
    float height = 0.0F;  // wrapped at wrap_
  };
  bool shows(const Row& row) const;
  void read();  // the new lines, the oldest ones dropped past LogHistory::kKept
  void measure(Row& row) const;
  void draw_buttons();
  void draw_rows();

  const LogHistory& source_;
  bool open_ = false;
  bool drawn_ = false;     // since it opened
  bool grown_ = false;     // ImGui scrolls to the lines just added one frame later
  float copied_s_ = 0.0F;  // the time left to "Copied" on its button
  bool problems_only_ = false;
  std::uint64_t read_ = 0;
  std::deque<Row> rows_;
  std::size_t problems_ = 0;  // among rows_
  float wrap_ = 0.0F;         // the width and the font size the heights were measured at
  float font_size_ = 0.0F;
  float view_ = 0.0F;     // the height the lines are seen through
  bool follows_ = true;   // the last frame ended on the last line
  float dropped_ = 0.0F;  // the height of the lines dropped since the last frame
  bool scrolls_ = false;  // the lines go past the window
  bool to_end_ = true;    // the next frame shows the last line
};

}  // namespace kirari::app::play
