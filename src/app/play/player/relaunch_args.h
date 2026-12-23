// What the player's relaunch needs to start the next process (main.cpp): the replayed arguments, their
// quoting for _spawnv under Windows, and the descriptors closed on the way under POSIX. Outside main.cpp so
// they can be tested.
#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/player/options.h"

namespace kirari::app::play {

// The launch's arguments, without a --relaunched= from an earlier relaunch nor --first-run, then this
// relaunch's: the relaunched player knows it is one and why (options.h). None: the user's launch starts over
// (its files replaced before it opened anything), and stays the user's.
std::vector<std::string> relaunch_arguments(std::span<const std::string_view> launched, RelaunchedFor reason);

// An argument quoted the way CommandLineToArgvW expects: _spawnv puts no argument in quotes, and a path with
// spaces ("C:\My videos\a.mkv") would arrive cut in two. Backslashes doubled only before a quote, quoted or
// closing.
std::string windows_quoted(const std::string& argument);

// The program the relaunch starts: in an AppImage (appimage: the APPIMAGE variable of its launcher, empty
// elsewhere), the .AppImage file itself, not the mounted executable. close_on_exec_all also closes the
// descriptor through which the launcher keeps the image mounted: at execv, the mount disappears, and a
// relaunched mounted executable would no longer find its libraries there; it would close without reopening.
std::filesystem::path relaunch_program(const std::filesystem::path& executable, std::string_view appimage);

// Linux: the APPIMAGE variable, set by an AppImage's launcher, when this executable really runs from a
// mounted image; empty elsewhere, and for a variable inherited from another AppImage.
std::string appimage_launcher();
// The rule, apart from the environment: variable, if executable is under an AppImage's mount point.
std::string appimage_of(std::string_view variable, const std::filesystem::path& executable);

// POSIX: all descriptors beyond 2 marked FD_CLOEXEC; nothing open passes to the relaunched player (NVIDIA
// driver, socket, files): a CUDA context kept by an inherited descriptor would hold on to its video memory.
// close_range when the kernel has it, otherwise a bounded sweep. Nothing under Windows.
void close_on_exec_all();

}  // namespace kirari::app::play
