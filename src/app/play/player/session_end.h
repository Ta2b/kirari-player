// The system ends the player on its own: the session closes (shut down, restart, sign out), or the terminal
// it was launched from does. Everything a closing does would be lost: the position, the last settings, the
// system's HDR turned on for playback, and the mark that tells a crash from an exit (end_session). The player
// is asked to quit like a closed window instead.
//
// Windows ends the session: it kills the process as soon as its windows have answered, and SDL does not say
// it. WM_QUERYENDSESSION and WM_ENDSESSION are sent to the window's procedure, which leaves
// them to Windows, and SDL_SetWindowsMessageHook only sees the messages of the queue. A hidden window on a
// thread of its own receives them: it never objects to the shutdown, asks the player to quit, and answers
// once the player is gone or after kEndLimit. The answer cannot wait on the window's thread, which is the one
// that closes. The terminal (console.h) says it to a console handler, on a thread of the system's, and the
// process ends when the handler returns.
//
// Elsewhere, the session ends by SIGTERM, which SDL turns into SDL_EVENT_QUIT, and the terminal by SIGHUP,
// which SDL leaves to the system: it is given to SDL as a SIGTERM.
#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace kirari::app::play {

// The system's thread waits here for the player to be gone.
class EndGate {
 public:
  explicit EndGate(void (*quit)()) : quit_(quit) {}

  // System's thread: asks the player to quit and waits for finished(), at most limit. True if it came.
  bool ask(std::chrono::milliseconds limit);
  // Main thread: the player is already leaving and its event queue goes away, ask no longer calls quit.
  void leave_queue();
  // Main thread: everything a closing saves is saved.
  void finished();

 private:
  void (*quit_)();
  std::mutex mutex_;
  std::condition_variable changed_;
  bool leaving_ = false;
  bool finished_ = false;
};

class SessionEnd {
 public:
  SessionEnd();
  ~SessionEnd();
  SessionEnd(const SessionEnd&) = delete;
  SessionEnd& operator=(const SessionEnd&) = delete;

  // Once SDL takes events. Without a thread or a window, the end of the session kills the player as before.
  void listen();
  // Before SDL_Quit.
  void leave_queue() { gate_.leave_queue(); }
  // Everything a closing saves is saved: a session's end that waits goes on.
  void finish();

 private:
  EndGate gate_;
  struct Listener;
  std::unique_ptr<Listener> listener_;  // last: stopped before the gate
};

}  // namespace kirari::app::play
