// A thread's place relative to playback: who goes first when the processor is full.
//
// The playback threads (render, GPU compute, audio) must hold their rate even when background work (the shot
// pre-analysis, which decodes the whole file) occupies all cores. Each thread declares its role at the start
// of its body; the system does what it can with it:
// - Windows: MMCSS ("Playback", "Audio") for playback, background mode (processor, I/O and memory) for the
//     background, below-normal priority alone for awaited work; neither passes to threads created afterwards:
//     the pre-analysis's FFmpeg decoding threads (2 to 4, media::background_decoder_threads) run at normal
//     priority;
// - Linux: nice 10 for the background and awaited work (inherited by the threads it creates afterwards,
// FFmpeg's included);
//     playback is raised by a hook that the application installs (SDL_SetCurrentThreadPriority, which goes
//     through rtkit when the system has it). That raise does not pass to module threads created afterwards
//     (return_to_base_priority) nor to the processes they launch;
//   - macOS: quality of service classes (interactive, utility).
// Never a failure: a system that refuses leaves the thread as it is, and says so once per role to the hook
// that the application installs (set_role_refusal_reporter), which logs it.
#pragma once

namespace kirari {

enum class ThreadRole {
  Playback,    // render, GPU compute of playback
  Audio,       // audio output
  Background,  // analysis, download: must never delay playback
  // Work the user waits for (look files, engine build, seek bar thumbnails, screenshots): below playback
  // like the background, but its disk reads are not throttled (Windows: no background mode, whose very low
  // I/O priority would hold it behind playback's reads).
  Awaited,
};

// Raises the calling thread's priority; returns true if the system granted it. The core does not depend on
// SDL: the application installs this hook after SDL_Init. Without a hook, playback keeps normal priority.
using PriorityRaiser = bool (*)() noexcept;
// Installs the hook and raises the calling thread at once (the main thread, whose role was set earlier).
// Returns true if the system granted it.
bool set_thread_priority_raiser(PriorityRaiser raiser) noexcept;

// The system's first refusal for each role (MMCSS refused, rtkit missing, nice refused): what says which.
// core_os has no log: the application installs this hook, which writes there.
using RoleRefusalReporter = void (*)(ThreadRole role, const char* what) noexcept;
void set_role_refusal_reporter(RoleRefusalReporter reporter) noexcept;

// Applies the role to the calling thread, for its whole life; returns false if the system refused it.
bool set_thread_role(ThreadRole role) noexcept;

// Sets thread_start (core/thread.h): each start_thread and start_task then goes through
// return_to_base_priority and reserve_crash_stack, and gives its name to the system (pthread_setname_np, 15
// bytes on Linux; SetThreadDescription on Windows), for Nsight, gdb and crash dumps. To call once at startup,
// before the first thread.
void install_system_thread_names() noexcept;

// Linux: gives the calling thread back the nice value the main thread had before its raise
// (set_thread_priority_raiser), if it ranks higher than it: the raise inherited from its creator does not
// pass on to it. A background thread (nice 10) stays where it is. Elsewhere, nothing: MMCSS (Windows) and
// quality of service classes (macOS) do not pass to created threads.
void return_to_base_priority() noexcept;

// Linux: puts the calling thread at that base nice, higher or lower, before an execve or a posix_spawn of the
// player itself: the new process inherits the caller's nice and would read a raised one (-10) as its base,
// leaving every module thread and child at the playback rank. Lowering a background nice back may be refused
// without privileges: nothing is said. Elsewhere, nothing: MMCSS does not pass to a new process.
void base_priority_for_exec() noexcept;

// The stack a thread keeps for its handler when its own overflows, without which the crash dump runs on an
// exhausted stack and leaves nothing. Windows: SetThreadStackGuarantee; elsewhere, an alternate stack
// (sigaltstack) per thread.
inline constexpr unsigned long kCrashStackReserve = 64UL * 1024UL;
void reserve_crash_stack() noexcept;

}  // namespace kirari
