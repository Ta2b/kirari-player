// The end of the Windows session: the contract is in session_end.h.
#include "app/play/player/session_end.h"

#include <SDL3/SDL_events.h>

#if defined(_WIN32)
#include <atomic>
#include <stop_token>
#include <thread>
#include <utility>
#include <windows.h>

#include "core/log.h"
#include "core/thread.h"
#endif

namespace kirari::app::play {

// --- Gate between the system and the player ---

bool EndGate::ask(std::chrono::milliseconds limit) {
  std::unique_lock lock(mutex_);
  // Under the lock: leave_queue returns once the event is in the queue, never while it goes in.
  if (!leaving_ && !finished_) quit_();
  return changed_.wait_for(lock, limit, [&] { return finished_; });
}

void EndGate::leave_queue() {
  const std::scoped_lock lock(mutex_);
  leaving_ = true;
}

void EndGate::finished() {
  {
    const std::scoped_lock lock(mutex_);
    finished_ = true;
  }
  changed_.notify_all();
}

namespace {

void push_quit() {
  SDL_Event quit{};
  quit.type = SDL_EVENT_QUIT;
  SDL_PushEvent(&quit);
}

}  // namespace

// --- Windows: a hidden window ---

#if defined(_WIN32)

struct SessionEnd::Listener {
  // Windows takes an application that has not answered within 5 s for frozen and kills it.
  static constexpr std::chrono::milliseconds kEndLimit{4000};
  static constexpr const wchar_t* kClass = L"KirariSessionEnd";

  EndGate& gate;
  std::atomic<bool> leaving{false};
  std::atomic<HWND> window{nullptr};
  std::jthread thread;  // last

  explicit Listener(EndGate& g) : gate(g) {
    auto started = start_thread("session-end", ThreadReport([](const Refusal&) {}),
                                [this](const std::stop_token&, const ThreadReport&) { run(); });
    if (started)
      thread = std::move(*started);
    else
      log_channel("app")->info("session end: not watched ({})", started.error().detail);
  }

  ~Listener() {
    // Either the window is known here and the message wakes the loop, or the thread reads leaving before it.
    leaving.store(true);
    if (const HWND listening = window.load(); listening != nullptr) PostMessageW(listening, WM_CLOSE, 0, 0);
    if (thread.joinable()) thread.join();
  }

  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;

  void run() {
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW description{};
    description.cbSize = sizeof(description);
    description.lpfnWndProc = &Listener::on_message;
    description.hInstance = instance;
    description.lpszClassName = kClass;
    RegisterClassExW(&description);
    // A top-level window, never shown: message-only windows do not receive the end of the session.
    const HWND created = CreateWindowExW(WS_EX_TOOLWINDOW, kClass, L"Kirari Player", WS_POPUP, 0, 0, 0, 0,
                                         nullptr, nullptr, instance, nullptr);
    if (created == nullptr) {
      log_channel("app")->info("session end: not watched (error {})", GetLastError());
      return;
    }
    SetWindowLongPtrW(created, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    window.store(created);
    MSG message{};
    while (!leaving.load() && GetMessageW(&message, nullptr, 0, 0) > 0) DispatchMessageW(&message);
    DestroyWindow(created);
    UnregisterClassW(kClass, instance);
  }

  static LRESULT CALLBACK on_message(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    if (message == WM_CLOSE) return 0;  // the loop decides, whoever sends it (taskkill closes every window)
    auto* self = reinterpret_cast<Listener*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    // WM_QUERYENDSESSION goes to Windows, which answers yes. wparam: false when another application objected.
    if (message != WM_ENDSESSION || wparam == FALSE || self == nullptr)
      return DefWindowProcW(window, message, wparam, lparam);
    log_channel("app")->info("Windows ends the session: closing");
    if (!self->gate.ask(kEndLimit)) log_channel("app")->warn("session end: the player did not close in time");
    return 0;
  }
};

#else

struct SessionEnd::Listener {
  explicit Listener(EndGate&) {}
};

#endif

// --- SessionEnd ---

SessionEnd::SessionEnd() : gate_(&push_quit) {}

SessionEnd::~SessionEnd() {
  finish();
}

void SessionEnd::listen() {
  listener_ = std::make_unique<Listener>(gate_);
}

void SessionEnd::finish() {
  gate_.finished();
  listener_.reset();
}

}  // namespace kirari::app::play
