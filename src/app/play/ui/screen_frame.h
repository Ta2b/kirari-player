// The frame of a screen that has the window to itself: the first-launch assistant, the calibration, an
// update. One column in the middle on the theme's own ground, a large title, the choices in cards, and the
// buttons at its foot: what goes back at the left, what goes on at the right.
#pragma once

#include <cstddef>
#include <span>
#include <string>

#include <imgui.h>

struct ImTextureData;

namespace kirari::app::play {

// In points. height 0: that of the content.
struct ScreenColumn {
  float width = 620.0F;
  float height = 0.0F;
};
// Paints the ground and opens the column, id being its window's name; end_screen() in any case.
bool begin_screen(const char* id, ScreenColumn column, float scale);
void end_screen();

// The title, a small line over it ("Step 2 of 6") and the logo above both; empty and null: without.
void screen_title(const std::string& title, const std::string& above = {}, ImTextureData* logo = nullptr);
// The assistant's progress: a mark per step, those seen in the accent colour.
void screen_steps(std::size_t seen, std::size_t count);
void screen_bar(float fraction);  // of a work in progress; negative: moving, without an end known

// A group of choices or of facts, under its heading if it has one, as long as it lives.
class GroupCard {
 public:
  explicit GroupCard(const char* id, const char* heading = nullptr);
  ~GroupCard();
  GroupCard(const GroupCard&) = delete;
  GroupCard& operator=(const GroupCard&) = delete;
  GroupCard(GroupCard&&) = delete;
  GroupCard& operator=(GroupCard&&) = delete;
};

struct ScreenButton {
  std::string label;
  bool primary = false;  // in the accent colour
  bool enabled = true;
  bool focus = false;  // takes the keyboard's focus in this frame
  std::string tip = {};
};
// The buttons of the foot, the first `back` of them at the left, the others against the right edge, on more
// lines where they do not fit. The index of the one pressed, or -1.
int screen_buttons(std::span<const ScreenButton> buttons, std::size_t back = 0);
// Their height, for a button in the content that is as large.
float screen_button_height();
float screen_foot_height();  // with the gap above them, on one line

// A button in the accent colour; its hover stays light, the common dark hover dimmed its dark text.
bool accent_button(const char* label, ImVec2 size);

}  // namespace kirari::app::play
