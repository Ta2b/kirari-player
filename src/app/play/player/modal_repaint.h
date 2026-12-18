// The video that goes on while the window is dragged or resized under Windows. Windows makes the window's
// thread enter its modal loop there: SDL_PollEvent does not return before the release, and the player's loop
// stops (frozen image, then catching up or realigning by a seek beyond 5 s, after_gap.h). SDL3 sends into
// this loop, every 10 ms, an SDL_EVENT_WINDOW_EXPOSED whose data1 is 1 (SDL_OnWindowLiveResizeUpdate); an
// event watch draws there (SDL3 wiki "AppFreezeDuringDrag"). Elsewhere (Wayland, X11), this event does not
// come and nothing changes.
#pragma once

#include <functional>
#include <thread>
#include <utility>

namespace kirari::app::play {

class ModalRepaint {
 public:
  // paint: a reduced round of the loop (frames received, presentation without interface); false: no more
  // repainting until destruction.
  explicit ModalRepaint(std::function<bool()> paint);
  ~ModalRepaint();
  ModalRepaint(const ModalRepaint&) = delete;
  ModalRepaint& operator=(const ModalRepaint&) = delete;

  // Repainting is only allowed during this guard, set around the calls that read events at the start and end
  // of a loop round, where the session's state is whole.
  class Armed {
   public:
    explicit Armed(ModalRepaint& repaint) : repaint_(repaint) { repaint_.armed_ = true; }
    ~Armed() { repaint_.armed_ = false; }
    Armed(const Armed&) = delete;
    Armed& operator=(const Armed&) = delete;

   private:
    ModalRepaint& repaint_;
  };

  // f, under the guard: a wait for events at the end of a round.
  template <class F>
  void during(F&& f) {
    const Armed armed(*this);
    std::forward<F>(f)();
  }

  // An SDL_EVENT_WINDOW_EXPOSED from the modal loop: a reduced round, if the guard is set, on the thread that
  // built the object, and never inside another one.
  void exposed(bool live_resize);
  int painted() const { return painted_; }

 private:
  std::function<bool()> paint_;
  std::thread::id owner_;
  bool armed_ = false;
  bool inside_ = false;
  bool stopped_ = false;
  int painted_ = 0;
};

}  // namespace kirari::app::play
