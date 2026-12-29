// The sleep announcement: the contract and the sources per system are in sleep_notice.h; here, the SleepGate
// gate, then listening to logind (Linux), powrprof (Windows) or IOKit (macOS).
#include "app/play/player/sleep_notice.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stop_token>
#include <thread>
#include <utility>

#include "app/play/player/pumped_task.h"
#include "app/play/system/sd_bus.h"
#include "core/log.h"
#include "core/thread.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <IOKit/IOMessage.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#elif defined(__linux__)
#include <array>
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#endif

namespace kirari::app::play {

// --- Gate between the system and the loop ---

bool SleepGate::announce(std::chrono::milliseconds limit) {
  std::unique_lock lock(mutex_);
  announced_ = true;
  ready_ = false;
  if (wake_ != nullptr && !closed_) wake_(context_);
  const bool done = changed_.wait_for(lock, limit, [&] { return ready_ || closed_; });
  announced_ = false;  // taken or not, the announcement no longer holds after the sleep
  return done;
}

bool SleepGate::take() {
  const std::scoped_lock lock(mutex_);
  if (!announced_) return false;
  announced_ = false;
  return true;
}

void SleepGate::resumed() {
  const std::scoped_lock lock(mutex_);
  resumed_ = true;
  if (wake_ != nullptr && !closed_) wake_(context_);
}

bool SleepGate::take_resumed() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(resumed_, false);
}

void SleepGate::ready() {
  {
    const std::scoped_lock lock(mutex_);
    ready_ = true;
  }
  changed_.notify_all();
}

void SleepGate::close() {
  {
    const std::scoped_lock lock(mutex_);
    closed_ = true;
  }
  changed_.notify_all();
}

namespace {

// The time left to the loop to pause: logind holds the sleep until InhibitDelayMaxSec (5 s by default),
// Windows waits for the callback about 2 s, macOS up to 30 s.
constexpr std::chrono::milliseconds kPauseLimit{1500};

}  // namespace

// --- Linux: logind ---

#if defined(__linux__)

namespace {

constexpr const char* kLogin = "org.freedesktop.login1";
constexpr const char* kLoginPath = "/org/freedesktop/login1";
constexpr const char* kManager = "org.freedesktop.login1.Manager";

// The conversation with logind. The listening thread makes every call; the state is shared with it, and lives
// as long as it does.
struct Logind {
  std::shared_ptr<SleepGate> gate;
  SdBus sd;
  SdBus::Bus* bus = nullptr;
  int lock_fd = -1;  // logind's "delay" lock; -1: none
  int stop_fd = -1;  // eventfd: a stop request wakes the thread's waits

  explicit Logind(std::shared_ptr<SleepGate> g) : gate(std::move(g)) {}

  // The system bus, the PrepareForSleep signal and the "delay" lock. False (and nothing open) at the first
  // refusal.
  bool connect() {
    if (sd.open_system(&bus) < 0) {
      bus = nullptr;
      log_channel("app")->info("sleep: system bus unreachable, the pause will happen on wake-up");
      return false;
    }
    if (sd.match_signal(bus, nullptr, kLogin, kLoginPath, kManager, "PrepareForSleep", &Logind::on_signal,
                        this) < 0) {
      log_channel("app")->info("sleep: PrepareForSleep signal refused, the pause will happen on wake-up");
      disconnect();
      return false;
    }
    take_lock();
    return true;
  }

  void disconnect() {
    release_lock();
    if (bus != nullptr) sd.flush_close_unref(bus);
    bus = nullptr;
  }

  // Until the descriptor is ready (-1: none), the time has passed, or a stop is requested: the player waits
  // for this thread at the end of every chain, on the window's thread.
  void wait(int fd, int events, std::chrono::milliseconds limit) const {
    std::array<pollfd, 2> watched{{{.fd = stop_fd, .events = POLLIN, .revents = 0},
                                   {.fd = fd, .events = static_cast<short>(events), .revents = 0}}};
    poll(watched.data(), watched.size(), static_cast<int>(limit.count()));
  }

  // The listening thread. Refused by its first connection, it ends: the sleep is seen on waking.
  void run(const std::stop_token& stop) {
    if (!connect()) return;
    listen(stop);
    disconnect();
  }

  // A bus error (logind or D-Bus restarted, systemd update on a rolling-release
  // distribution) does not kill it: it reconnects, with a delay that doubles up to half a minute, and says so
  // in the log. Without this, no sleep would be announced any more, without a word.
  void listen(const std::stop_token& stop) {
    constexpr std::chrono::seconds kBusWait{1};  // no sd-bus deadline of its own to follow: no call in flight
    constexpr std::chrono::seconds kFirstRetry{1};
    constexpr std::chrono::seconds kLastRetry{30};
    while (!stop.stop_requested()) {
      int r = 0;
      do {
        r = sd.process(bus, nullptr);
      } while (r > 0 && !stop.stop_requested());
      if (r >= 0) {
        wait(sd.get_fd(bus), sd.get_events(bus), kBusWait);
        continue;
      }
      log_channel("app")->warn("sleep: the logind bus answered {}; new connection", r);
      disconnect();
      std::chrono::seconds delay = kFirstRetry;
      while (!stop.stop_requested()) {
        wait(-1, 0, delay);
        if (stop.stop_requested()) return;
        if (connect()) {
          log_channel("app")->info("sleep: reconnected to logind");
          break;
        }
        delay = std::min(delay * 2, kLastRetry);
      }
    }
  }

  ~Logind() {
    disconnect();
    if (stop_fd >= 0) close(stop_fd);
  }

  Logind(const Logind&) = delete;
  Logind& operator=(const Logind&) = delete;

  void take_lock() {
    release_lock();  // a single lock: a "wake" signal without a "sleep" before must not lose one
    SdBus::Error error;
    SdBus::Message* reply = nullptr;
    const int r = sd.call_method(bus, kLogin, kLoginPath, kManager, "Inhibit", &error, &reply, "ssss",
                                 "sleep", "Kirari Player", "Pause the video before sleep", "delay");
    if (r < 0) {
      log_channel("app")->info("sleep: logind inhibitor refused ({}), the pause will happen on wake-up",
                               error.message != nullptr ? error.message : "?");
      sd.error_free(&error);
      return;
    }
    int fd = -1;
    if (sd.message_read(reply, "h", &fd) >= 0 && fd >= 0) lock_fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    sd.message_unref(reply);
    sd.error_free(&error);
  }

  void release_lock() {
    if (lock_fd < 0) return;
    close(lock_fd);
    lock_fd = -1;
  }

  static int on_signal(SdBus::Message* message, void* self, SdBus::Error*) {
    auto& logind = *static_cast<Logind*>(self);
    int going = 0;
    if (logind.sd.message_read(message, "b", &going) < 0) return 0;
    if (going != 0) {
      log_channel("app")->info("sleep announced by logind: pausing playback");
      if (!logind.gate->announce(kPauseLimit))
        log_channel("app")->warn("sleep: playback did not pause in time");
      logind.release_lock();  // the sleep can follow
    } else {
      logind.take_lock();      // wake: the lock for the next sleep
      logind.gate->resumed();  // the sleep is over, or cancelled: the announcement no longer holds
    }
    return 0;
  }
};

}  // namespace

struct SleepNotice::Listener {
  std::shared_ptr<Logind> logind;
  ExitFlag exited;
  std::jthread thread;

  explicit Listener(const std::shared_ptr<SleepGate>& gate) : logind(std::make_shared<Logind>(gate)) {
    if (!logind->sd.load()) {
      log_channel("app")->info("sleep: libsystemd missing, the pause will happen on wake-up");
      return;
    }
    logind->stop_fd = eventfd(0, EFD_CLOEXEC);
    if (logind->stop_fd < 0) return;
    // Through start_thread: without a thread, the sleep is seen on waking, as without a bus.
    auto started =
        start_thread("sleep", ThreadReport([](const Refusal&) {}),
                     [shared = logind, flag = exited](const std::stop_token& stop, const ThreadReport&) {
                       const ExitFlag::Mark mark = flag.mark();
                       shared->run(stop);
                     });
    if (!started) {
      log_channel("app")->info("sleep: thread refused ({}), the pause will happen on wake-up",
                               started.error().detail);
      return;
    }
    thread = std::move(*started);
  }

  // A thread held by a bus that does not answer is left behind: a synchronous call hears no stop request.
  ~Listener() {
    thread.request_stop();
    if (logind->stop_fd >= 0) eventfd_write(logind->stop_fd, 1);
    stop_or_abandon("sleep announcement", std::move(thread), exited.finished(), logind);
  }

  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;
};

#elif defined(_WIN32)

// --- Windows: powrprof ---

namespace {

// powrprof.h, copied so as to depend neither on the SDK version nor on powrprof.lib.
struct NotifyParameters {
  ULONG(CALLBACK* callback)(PVOID context, ULONG type, PVOID setting);
  PVOID context;
};
constexpr DWORD kNotifyCallback = 2;           // DEVICE_NOTIFY_CALLBACK
constexpr ULONG kSuspend = 4;                  // PBT_APMSUSPEND
constexpr ULONG kResumeSuspend = 7;            // PBT_APMRESUMESUSPEND
constexpr ULONG kResumeAutomatic = 18;         // PBT_APMRESUMEAUTOMATIC
constexpr ULONG kPowerSettingChange = 0x8013;  // PBT_POWERSETTINGCHANGE
using Register = DWORD(WINAPI*)(DWORD, HANDLE, PVOID*);
using Unregister = DWORD(WINAPI*)(PVOID);
// PowerSettingRegisterNotification (powrprof.dll, Windows 8): a power setting, here the display state. Same
// callback as above; `setting` points there to a POWERBROADCAST_SETTING.
using SettingRegister = DWORD(WINAPI*)(const GUID*, DWORD, HANDLE, PVOID*);
using SettingUnregister = DWORD(WINAPI*)(PVOID);
struct BroadcastSetting {  // POWERBROADCAST_SETTING
  GUID guid;
  DWORD length;
  UCHAR data[1];
};
// GUID_CONSOLE_DISPLAY_STATE: 0 off, 1 on, 2 dimmed.
constexpr GUID kConsoleDisplayState{
    0x6fe69556, 0x704a, 0x47a0, {0x8f, 0x24, 0xc2, 0x8d, 0x93, 0x6f, 0xda, 0x47}};

}  // namespace

struct SleepNotice::Listener {
  SleepGate& gate;
  HMODULE library = nullptr;
  Unregister unregister = nullptr;
  PVOID handle = nullptr;
  NotifyParameters parameters{};
  SettingUnregister unregister_setting = nullptr;
  PVOID display_handle = nullptr;
  NotifyParameters display_parameters{};

  explicit Listener(const std::shared_ptr<SleepGate>& shared) : gate(*shared) {
    library = LoadLibraryExW(L"powrprof.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (library == nullptr) return;
    const auto reg = reinterpret_cast<Register>(
        reinterpret_cast<void*>(GetProcAddress(library, "PowerRegisterSuspendResumeNotification")));
    unregister = reinterpret_cast<Unregister>(
        reinterpret_cast<void*>(GetProcAddress(library, "PowerUnregisterSuspendResumeNotification")));
    if (reg == nullptr || unregister == nullptr) return;
    parameters = {.callback = &Listener::on_power, .context = this};
    if (reg(kNotifyCallback, reinterpret_cast<HANDLE>(&parameters), &handle) != ERROR_SUCCESS) {
      handle = nullptr;
      log_channel("app")->info("sleep: Windows announcement refused, the pause will happen on wake-up");
    }
    // Modern standby (S0) does not say PBT_APMSUSPEND: the display turning off (lid closed, button) announces
    // it instead.
    const auto setting = reinterpret_cast<SettingRegister>(
        reinterpret_cast<void*>(GetProcAddress(library, "PowerSettingRegisterNotification")));
    unregister_setting = reinterpret_cast<SettingUnregister>(
        reinterpret_cast<void*>(GetProcAddress(library, "PowerSettingUnregisterNotification")));
    if (setting == nullptr || unregister_setting == nullptr) return;
    display_parameters = {.callback = &Listener::on_setting, .context = this};
    if (setting(&kConsoleDisplayState, kNotifyCallback, reinterpret_cast<HANDLE>(&display_parameters),
                &display_handle) != ERROR_SUCCESS) {
      display_handle = nullptr;
      log_channel("app")->info("sleep: screen state refused by Windows, the pause will happen on wake-up");
    }
  }

  ~Listener() {
    if (display_handle != nullptr) unregister_setting(display_handle);
    if (handle != nullptr) unregister(handle);
    if (library != nullptr) FreeLibrary(library);
  }

  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;

  // The display state: off, modern standby may follow without another announcement; back on, it is over.
  static ULONG CALLBACK on_setting(PVOID context, ULONG type, PVOID setting) {
    if (type != kPowerSettingChange || setting == nullptr) return ERROR_SUCCESS;
    const auto* change = static_cast<const BroadcastSetting*>(setting);
    if (std::memcmp(&change->guid, &kConsoleDisplayState, sizeof(GUID)) != 0 ||
        change->length < sizeof(DWORD))
      return ERROR_SUCCESS;
    DWORD state = 0;
    std::memcpy(&state, change->data, sizeof(state));
    auto& gate = static_cast<Listener*>(context)->gate;
    if (state == 0) {
      log_channel("app")->info("screen turned off by Windows: pausing playback (sleep possible)");
      if (!gate.announce(kPauseLimit)) log_channel("app")->warn("sleep: playback did not pause in time");
    } else if (state == 1) {
      gate.resumed();
    }
    return ERROR_SUCCESS;
  }

  static ULONG CALLBACK on_power(PVOID context, ULONG type, PVOID) {
    if (type == kResumeSuspend || type == kResumeAutomatic) {
      static_cast<Listener*>(context)->gate.resumed();
      return ERROR_SUCCESS;
    }
    if (type != kSuspend) return ERROR_SUCCESS;
    log_channel("app")->info("sleep announced by Windows: pausing playback");
    if (!static_cast<Listener*>(context)->gate.announce(kPauseLimit))
      log_channel("app")->warn("sleep: playback did not pause in time");
    return ERROR_SUCCESS;
  }
};

#elif defined(__APPLE__)

// --- macOS: IOKit ---

struct SleepNotice::Listener {
  SleepGate& gate;
  // The announcements come one after the other on this queue, not on the main thread, which must pause
  // meanwhile.
  dispatch_queue_t queue = dispatch_queue_create("kirari.sleep", DISPATCH_QUEUE_SERIAL);
  IONotificationPortRef port = nullptr;
  io_object_t notifier = IO_OBJECT_NULL;
  io_connect_t root = IO_OBJECT_NULL;

  explicit Listener(const std::shared_ptr<SleepGate>& shared) : gate(*shared) {
    root = IORegisterForSystemPower(this, &port, &Listener::on_power, &notifier);
    if (root == IO_OBJECT_NULL) {
      log_channel("app")->info("sleep: macOS announcement refused, the pause will happen on wake-up");
      return;
    }
    IONotificationPortSetDispatchQueue(port, queue);
  }

  // The gate is closed by now: a callback in progress returns at once, and is waited for before the port
  // goes.
  ~Listener() {
    if (root != IO_OBJECT_NULL) {
      IODeregisterForSystemPower(&notifier);
      dispatch_sync_f(queue, nullptr, [](void*) {});
      IONotificationPortDestroy(port);
      IOServiceClose(root);
    }
    dispatch_release(queue);
  }

  Listener(const Listener&) = delete;
  Listener& operator=(const Listener&) = delete;

  static void on_power(void* context, io_service_t, natural_t message, void* argument) {
    auto& self = *static_cast<Listener*>(context);
    switch (message) {
      case kIOMessageSystemWillSleep:
        log_channel("app")->info("sleep announced by macOS: pausing playback");
        if (!self.gate.announce(kPauseLimit))
          log_channel("app")->warn("sleep: playback did not pause in time");
        IOAllowPowerChange(self.root, reinterpret_cast<intptr_t>(argument));
        break;
      // Idle sleep asks first: unanswered, it waits 30 s. A video that advances already holds it off
      // (ScreenSaverHold).
      case kIOMessageCanSystemSleep:
        IOAllowPowerChange(self.root, reinterpret_cast<intptr_t>(argument));
        break;
      case kIOMessageSystemWillNotSleep:
      case kIOMessageSystemHasPoweredOn:
        self.gate.resumed();
        break;
      default:
        break;
    }
  }
};

#endif

// --- SleepNotice ---

SleepNotice::SleepNotice(void (*wake)(void*), void* context)
    : gate_(std::make_shared<SleepGate>(wake, context)), listener_(std::make_unique<Listener>(gate_)) {}

SleepNotice::~SleepNotice() {
  gate_->close();
}

}  // namespace kirari::app::play
