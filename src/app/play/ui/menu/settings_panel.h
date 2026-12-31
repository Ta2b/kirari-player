// The settings menu, in the manner of Dolphin: a panel on the right of the screen, resizable by its edges, a
// column of six categories (General, Video, Audio, Subtitles, Languages, Export) and, in each one, tabs
// (settings_pages). Each tab arranges its settings in titled boxes, the rare settings under "Advanced", at
// the bottom, always visible. Live settings apply while they are being changed (the panel fades out while a
// slider is held); those that require reloading the video or restarting the player wait for "Apply", under a
// box that says what will be done (settings.h: change_between).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/player/disk_question.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/system/default_player.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/menu/panel_size.h"
#include "app/play/ui/menu/settings_history.h"
#include "app/play/ui/menu/settings_system.h"
#include "app/play/ui/theme.h"
#include "chain/plan/calibrated_chain.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/precision.h"
#include "core/clock.h"
#include "core/engines.h"
#include "export/container.h"
#include "media/track.h"

struct ImGuiWindow;

namespace kirari::app::play {

struct ExportDraft;       // settings_export.h
struct FontPicker;        // font_field.h
struct CalibrationNote;   // settings_calibration.h
struct SubtitleSyncNote;  // settings_subtitles.h
struct ListsNote;         // settings_online.h
class ListTracker;        // list_tracker.h

// What the panel offers, set by the player.
struct SettingsChoices {
  std::vector<std::string> models;        // SPAN files of the models folder
  std::string default_model;              // the one an empty name designates
  int source_width = 0;                   // the video being played (Export tab)
  int source_height = 0;                  // reduction only makes sense under this height
  double source_fps = 0.0;                // frames per second of the source; 0: unknown
  bool source_hdr = false;                // the video is PQ or HLG: no anime grade (Colours greyed)
  media::Rational source_rate;            // the same, exact (export name and frame rate)
  double display_hz = 0.0;                // screen refresh rate; 0: unknown
  bool display_vrr = false;               // the screen supports VRR (vrr_capable)
  std::optional<bool> display_vrr_armed;  // the system has armed it right now; nothing: it does not say
  bool display_oled = false;              // the EDID says OLED (true black, bar care)
  bool window_fullscreen = false;         // KDE only arms VRR in full screen
  bool rife_available = false;            // an interpolation is possible: RIFE, DistilDRBA
  // The precision notches (precision.h) the machine provides: Balanced always; Quality depending on the
  // engine.
  TierSupport span_tiers;                    // for the current SPAN model (span_variants.h)
  bool distil_drba_available = false;        // DistilDRBA's graph
  std::vector<GmfssVersion> gmfss_versions;  // the GMFSS installed, on an engine that runs it; empty: none
  bool gmfss_loaded = false;  // the engine loaded on the active chain, independently of the files
  bool rife_loaded = false;   // RIFE engine loaded: ×N live
  // The open chain (chain_shape.h): a factor, Auto or Fast that require another ring or another warp order
  // wait for "Apply". Nothing: on the home screen, no chain.
  std::optional<OpenedChain> opened;
  bool no_video = false;  // the home screen: no video, nothing to reload, a setting goes through at once
  // An engine is being prepared: a retry or an export asked now would be dropped (player_engines). A
  // calibration is not: the preparation stops for it (loading_settings.h).
  bool preparing = false;
  const OpenedChain* chain() const { return opened ? &*opened : nullptr; }
  // One of the interpolation engines can run.
  bool interpolates() const { return rife_available || rife_loaded || !gmfss_versions.empty(); }
  std::vector<std::string> rife_models;  // RIFE files of the default model's folder
  std::string default_rife_model;        // the one an empty name designates
  std::string rife_folder;               // the folder of the RIFE (and DistilDRBA) models
  std::function<void(SettingsChoices&, const PlaySettings&)> refresh_motion_models;
  // Without matrix units (gpu_facts.h: matrix_units), SPAN and GMFSS do not keep up with playback: the Auto
  // takes ArtCNN C4F16 (auto_config.h: Machine::matrices) and the menu flags them. False at export, outside
  // real time.
  bool slow_networks = false;
  bool card_clock_offered = false;  // this card can be asked for its steady clock (player/card_clock.h)
  bool hdr_output = true;           // the screen receives PQ (otherwise neither native HDR nor
                                    // grade)
  int auto_peak = 0;                // the screen's automatic peak, in nits
  bool kde_session = false;         // KDE brightens a PQ picture (system_peak.h)
  bool hdr_switch = false;          // "System HDR during playback" works here (playback_hdr.h)
  std::vector<core::EngineId> switchable;       // installed SPAN and RIFE engines (engine_switch.h)
  std::optional<core::EngineId> engine_in_use;  // the loaded library's; without a video, the next one's
  std::string engine_note;                      // the preferred engine does not run on this GPU: why
  std::string display_text;                     // the screen according to its EDID (display_edid.h: describe)
  std::filesystem::path source_file;            // the file being played: the export is offered next to it
  // By exporter::Container, the tracks of this file an export leaves out (export_left_out).
  std::array<std::string, exporter::kContainerCount> export_left_out;
  std::filesystem::path subtitle_file;  // the chosen external subtitles: "Sync to the audio"
  bool subtitle_styled = false;         // the chosen subtitles carry their own look (ASS)
  bool subtitle_in_video = false;  // the chosen subtitles are a track of the video, which an export copies
  std::shared_ptr<ListTracker> lists;  // anime list tracking; null: never turned on
  std::string black_status;            // current true black thresholds
  // Video > General (auto_config.h): the machine as the Auto preset sees it.
  int machine_tier =
      2;  // the tier (gpu_tier.h: Tier, 0 to 4), estimated or measured by "Calibrate this machine"
  // The tier estimated from the card's name (estimate_tier), without bench.toml: the one a calibration takes
  // its models from, whatever the button that starts it (assistant, playback, panel).
  int estimated_tier = 2;
  bool vulkan_lowered = false;  // Machine::vulkan_lowered
  int display_height = 0;       // screen height in pixels; 0: unknown
  int display_width = 0;        // its width; 0: unknown (16:9 assumed)
  // What the machine measured, as the player passes it to apply_preset when a video opens: choosing "Auto" in
  // the panel must give the same chain. profile: this display's calibration, read with the choices
  // (read_calibration), nothing if it was never measured; Auto follows it when auto_follows says so.
  // explored_*: what the benchmark's exploration found (bench.toml), for this card and this driver.
  std::optional<MachineCalibration> profile;
  // The machine the profile is compared with, without the settings it is compared with too (auto_follows).
  CalibrationHost calibration_host;
  bool kernel_check_allowed = true;  // --no-kernel-check: false, whatever the "Check the kernels" box says
  int explored_work_height = 0;
  std::string explored_rife_model;
  std::string gpu_name;           // the card
  std::vector<std::string> gpus;  // all the system's cards: the choice is only shown from two
  struct AudioOut {
    std::string name;
    int channels = 0;
    bool is_default = false;
  };
  std::vector<AudioOut> audio_outputs;    // the system's output devices (audio/devices.h)
  bool default_player_is_kirari = false;  // Kirari is already the video player (xdg-mime, Linux)
  PlayerPlace place;                      // the executable and the user's folder (General > Application)
  // The stages the chain plays without, or at another notch, and why (stage_fallback.h): the Video > General
  // page shows it with "Retry". Empty: the requested chain is running.
  std::string stage_note;
  // Interpolation cut for lack of card power for this video (motion_cut.h), with the same "Retry". Empty: it
  // is not cut.
  std::string motion_note;
  // The opening and the ending of the current video, for General > Application ("This video: opening
  // 1:32–3:02, ending 21:02–22:32"); empty: none known.
  std::string themes_note;
  std::filesystem::path settings_dir;  // the folder of play.toml, bench.toml, settings.toml
  std::filesystem::path bench_clip;    // the bench sequence (paths::bench_clip)
};

// A settings tab (settings_panel.cpp): what it draws, its category (the left column) and its name. A category
// with a single tab has no row of tabs.
enum class Page : std::uint8_t {
  Application,
  Statistics,
  Online,
  VideoGeneral,
  Upscaling,
  Interpolation,
  Image,
  Audio,
  Subtitles,
  Languages,
  Export
};
struct SettingsPage {
  Page id;
  const char* category;
  const char* name;
};
// All the tabs, in screen order (the categories follow from the change of `category`).
std::span<const SettingsPage> settings_pages();

// What the disk says of a folder typed in the menu.
enum class FolderState : std::uint8_t { Usable, File, Missing, ReadOnly };
// It exists, or its parent does (where creation will put it), and accepts writing, otherwise the write would
// fail later. folder: a full path.
FolderState folder_state(const std::string& folder);

// A folder field of the menu (folder_field: the engines folder, the screenshots folder): the text being
// entered, taken from the setting at each opening of the menu (carried by SettingsPanel, not by a static
// buffer).
struct FolderField {
  std::array<char, 4096> text{};  // a path's length (kMaxFolderBytes): nothing is cut silently
  std::string committed;          // the value of the setting the field last took or validated
  std::string problem;            // why the input was not taken; empty: nothing to say
  bool read = false;
  std::string asked;        // the input waiting for the disk's answer; empty: none
  bool drawn_only = false;  // a menu that fades out: the panel takes the answer (folder_answer)
  DiskQuestion<std::string, FolderState> disk{&folder_state};
};

// What is behind the menu. A video: it moves, resizes and fades out while a live setting is held, to let it
// be seen. A player screen (the home screen without a video, an engine build): nothing to see behind, it
// keeps a fixed place on the right, which leaves the screen's card visible, and stays opaque.
enum class PanelBackdrop : std::uint8_t { Video, Screen };

class SettingsPanel {
 public:
  SettingsPanel();
  ~SettingsPanel();
  SettingsPanel(const SettingsPanel&) = delete;
  SettingsPanel& operator=(const SettingsPanel&) = delete;

  void open(const PlaySettings& running);
  // Goes to a page, the menu open.
  void show(Page page);
  // Closes, and stops a subtitle alignment in progress (settings_subtitles.h).
  void close();
  bool is_open() const { return open_; }
  // A video is playing, panel open or not: an update download started earlier goes slowly while it does.
  void set_playing(bool playing) { updates_.playing->store(playing); }
  // Open: its left and right edges in the previous frame (the home screen sits next to it).
  std::optional<PanelSpan> span() const {
    return open_ && span_.right > 0.0F ? std::optional(span_) : std::nullopt;
  }
  // Open over the whole height: where the bar ends beside it, in the previous frame.
  std::optional<float> beside_sheet(float scale) const;
  // Open: the place of short messages in its footer, in the previous frame.
  std::optional<ToastSlot> toast_slot() const {
    return open_ && toast_slot_.right > toast_slot_.left ? std::optional(toast_slot_) : std::nullopt;
  }
  // A task is running in the panel, or its answer is not shown yet: regular frames, even while paused.
  bool busy() const;
  // There is something to draw: the panel open, or fading out after closing.
  bool wants_draw() const { return open_ || appear_.moving(host_now_us()); }
  // An appearance, a disappearance or a page change in progress (motion.h): one frame per round.
  bool animating() const {
    const std::int64_t now = host_now_us();
    return appear_.moving(now) || page_motion_.moving(now);
  }

  struct Result {
    std::optional<PlaySettings> live;     // to apply at once
    std::optional<PlaySettings> reopen;   // confirmed: reopen the chain with these settings
    std::optional<PlaySettings> restart;  // confirmed: write these settings and restart the player
  };
  // A choice confirmed in the page (Reset all, the calibrated profile, a trial row): reopened, or restarted
  // when it carries what only a launch takes (the graphics card, restart_reasons). A reload never changes the
  // card: written with it, the card would only change at the next launch.
  static void confirm(const PlaySettings& running, const PlaySettings& draft, const SettingsChoices& choices,
                      Result& result);
  // The settings with the folder typed before the menu closed, once its disk has answered: a sleeping share
  // takes longer than the menu's fade. Nothing while the menu is open: draw takes the answer. Called at each
  // round, before draw.
  std::optional<PlaySettings> folder_answer(const PlaySettings& running);
  // Draws the panel in the current ImGui frame (if it is open).
  Result draw(const PlaySettings& running, const SettingsChoices& choices, float scale,
              std::vector<Input>& actions, PanelBackdrop backdrop);

 private:
  // The category column, the category's tabs, the chosen tab's body, then the panel's footer (undo, apply):
  // draw puts them together.
  void draw_categories(float scale);
  void scroll_categories();  // the wheel on the column: one category per gesture
  // Sets the place of the panel's window for the frame (fixed or chosen, depending on what is behind it);
  // returns its ImGui flags.
  int place(float scale, PanelBackdrop backdrop);
  void draw_tabs();
  void draw_page(const PlaySettings& running, const SettingsChoices& choices, std::vector<Input>& actions,
                 Result& result, bool& delay_held, bool& sub_delay_held);
  void draw_sliding_page(const PlaySettings& running, const SettingsChoices& shown,
                         std::vector<Input>& actions, Result& result, bool& delay_held, bool& sub_delay_held,
                         float footer, float scale, std::int64_t now);
  void grow(bool fixed, float appeared) const;
  PanelSize& size_here() { return backdrop_ == PanelBackdrop::Screen ? home_size_ : size_; }
  void draw_scrim(float shown, PanelBackdrop backdrop) const;
  float banner_height(float width, float scale) const;
  void draw_window_title() const;
  bool draw_columns(const PlaySettings& running, const SettingsChoices& choices, std::vector<Input>& actions,
                    Result& result, float scale, std::int64_t now);

  // The menu of the other themes (settings_layout.cpp), in pixels on screen.
  struct Layout {
    float left = 0.0F;
    float top = 0.0F;
    float right = 0.0F;
    float bottom = 0.0F;
    float bar = 0.0F;     // the height of the window's title bar; 0: none
    float header = 0.0F;  // the height of the strip that holds the title
    float edge = 0.0F;    // kept free at the edges of the screen
    float side_right = 0.0F;
    float page_left = 0.0F;
    float page_right = 0.0F;
    float page_top = 0.0F;   // under the strip of its title
    float foot = 0.0F;       // the height of the row of buttons under the page; 0: none
    float side_foot = 0.0F;  // the same under the column
    float pane = 0.0F;       // the width of what explains a setting, at the right; 0: none
    bool compact = false;    // the column without its names
    bool titled = true;      // the page's name over it
    theme::UndoAt undo{};    // where there is room for undo and redo
  };
  Layout lay_out(float scale) const;
  bool draw_layout(const PlaySettings& running, const SettingsChoices& choices, std::vector<Input>& actions,
                   Result& result, float scale, std::int64_t now);
  void draw_backdrop(const Layout& at, float scale) const;
  const char* page_title() const;
  void draw_side_title(const Layout& at, float scale) const;
  bool draw_list_nav(const Layout& at, float scale);  // true when what closes there was clicked
  void draw_list_item(int index, float width, float scale, bool compact);
  void draw_rail_nav(const Layout& at, float scale);
  // The strips (settings_strips.cpp); true when what closes there was clicked.
  bool draw_title_bar(const Layout& at, float scale) const;
  bool draw_side_close(const Layout& at, float scale) const;
  bool draw_header(const Layout& at, float scale);
  void draw_undo_pair(ImVec2 undo_at, ImVec2 redo_at, float side, ImU32 rest = 0);
  float draw_trail(float left, float middle, float scale);
  void draw_side_undo(const Layout& at, float scale);
  void draw_foot(const Layout& at, float scale);
  float draw_page_parts(const Layout& at, float scale);
  void draw_explained(const Layout& at, float scale);
  void go_to(int page);
  // "Undo: Model" and "Redo", which state the setting they take back (settings_history.h), within width.
  void draw_undo_redo(float width);
  void take_undo_keys();
  bool exports_from(int page) const;  // the page is Export, and it has something to export
  void draw_footer(const PlaySettings& running, const SettingsChoices& choices, const PlaySettings& before,
                   bool delay_held, bool sub_delay_held, std::vector<Input>& actions, Result& result);
  // What goes through without "Apply" (without a video: almost everything).
  PlaySettings applied_now(const PlaySettings& running, const SettingsChoices& choices) const;
  // The text of the "Apply" banner and what the button will do; empty when nothing is waiting.
  void measure_pending(const PlaySettings& running, const SettingsChoices& choices);

  // A task of one of the pages has not answered yet.
  bool task_running() const;
  // One ran when the last frame was drawn: its answer, if it has come since, is not on screen.
  bool task_drawn_ = false;

  bool open_ = false;
  Appear appear_{380'000, 200'000};      // opening (it grows) and closing (it goes back in)
  const ImGuiWindow* window_ = nullptr;  // its ImGui window, to enlarge it (window_motion.h)
  Appear page_motion_{320'000};          // the page that appears when it changes, sliding
  std::array<float, 2> page_from_{};     // where it comes from: (0, ±1) another category, (±1, 0) another tab
  Spring highlight_;  // the column's accent background, in rows: it slides, a touch elastic
  bool highlight_set_ = false;
  int listed_page_ = -1;  // the page the column last brought into view
  Spring tab_left_;       // the line under the chosen tab, its two ends: it slides from one tab to
  Spring tab_right_;      // the other, stretching (the leading end leaves before the trailing one)
  int tab_category_ = -1;
  std::vector<float> hover_;  // the hover of each category, 0 to 1 (fade)
  int shown_page_ = -1;
  PlaySettings draft_;       // what the panel shows; differs from running for what waits for "Apply"
  PlaySettings seen_;        // running at the previous round
  SettingsHistory history_;  // undo / redo, without what the player changes on its own (settings_history.h)
  PlaySettings before_;      // the draft at the start of the frame
  float wheel_ = 0.0F;       // the wheel accumulated on the tree (one page per gesture)
  float wheel_idle_s_ = 0.0F;
  bool wheel_locked_ = false;
  int page_ = 3;  // the displayed tab (settings_panel.cpp: kPages); Video > General at opening
  int select_tab_ =
      3;  // the tab the row must select at the next frame (page_ at opening); -1: the clicked one
  std::vector<int> trail_;    // the pages seen since the menu opened (theme::Look::page_trail)
  std::size_t trail_at_ = 0;  // the current one, after going back
  float alpha_ = 1.0F;        // the panel's opacity: it fades out while a live slider is held
  PanelSize size_;            // the place chosen during a video
  PanelSize home_size_;       // and that chosen without one, where neither title nor bar takes any room
  PanelBackdrop backdrop_ = PanelBackdrop::Video;  // that of the previous frame
  UiTheme placed_ = UiTheme::Classic;              // the theme both places are for
  std::array<float, 2> page_margins_{};            // of the page of the themes that have their own layout
  float page_width_ = 0.0F;                        // 0: what is left in the window (Classic)
  int explained_page_ = -1;                        // the page of what is explained beside the settings
  ToastSlot toast_slot_;                           // the footer to the right of Undo and Redo
  PanelSpan span_;                                 // the panel's edges in the previous frame
  std::array<int, 8> category_page_{-1, -1, -1, -1, -1, -1, -1, -1};  // the last tab of each category
  std::string pending_text_;  // the text of the frame's "Apply" banner, empty if there is none
  ChangeCost pending_cost_ = ChangeCost::None;  // Reopen or Restart: what "Apply" will do
  FolderField screenshots_folder_;              // General > Application > Advanced: the screenshot folder
  std::optional<core::EngineId> engine_draft_;  // engine chosen in Video > General, not applied
  std::unique_ptr<ExportDraft> export_;         // the Export tab, kept from one opening to the next
  SystemNote system_;                           // the default player: its last action
  UpdateNote updates_;                          // General > Application: the check in progress or its result
  std::unique_ptr<CalibrationNote> calibration_;  // Video > General: the battery, the results copied
  std::unique_ptr<SubtitleSyncNote> sync_;        // Subtitles: "Sync to the audio"
  std::unique_ptr<FontPicker> fonts_;             // the installed fonts: Subtitles, General > Application
  bool lists_busy() const;
  std::unique_ptr<ListsNote> lists_;  // General > Application > Advanced: the connections to the lists
};

}  // namespace kirari::app::play
