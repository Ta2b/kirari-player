// The player's console and output streams at launch: under Windows, the console of the terminal it was
// launched from (kirari.exe has none of its own); everywhere, whether its output goes to a script.
#pragma once

namespace kirari::app::play {

// Windows: kirari.exe has no console of its own (windowed subsystem); launched from a terminal, it writes
// into that terminal's console, in UTF-8. Nothing elsewhere.
void leave_lone_console();
// The output or the errors go into a pipe or a file: a script reads the player ("kirari --version 2>&1 |
// head"), and an options error must not wait for the click of a dialog box. Not the log of a desktop session:
// a launch from a menu ends there, and nobody would see the error.
bool output_captured();

}  // namespace kirari::app::play
