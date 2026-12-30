# Support: where the log and crash dumps are

The console (the key under Escape, or "Open the console" beside "Report a problem") shows the last 2,000 lines of the
log as they come, over the video, the home screen or a preparation: everything, or the warnings and errors alone, and
"Copy" puts the lines shown on the clipboard. They are cleaned up like the file. It takes no command.

The "Report a problem" button (General > Application) copies a cleaned-up report (paths reduced to the file name,
home folder replaced): version, system, card, driver, engine, **settings changed** from the default, then the log's
opening and its end (the middle is left out past about 50 KB), and those of the previous session when it crashed,
stopped on an error or restarted by itself, otherwise those of the last crash while its log is kept. The card, its
driver and the settings are known from the home screen on, before any video. When the player no longer opens, the files
can be taken by hand; while it opens, "Open the log folder" beside the button leads there.

| System | Data folder (`kirari.log`, `kirari.log.1`, `crashes/`) | Settings (`play.toml`, `user.toml`, `settings.toml`, `calibration*.toml`) |
|---|---|---|
| Windows | `%LOCALAPPDATA%\kirari\` | `%APPDATA%\kirari\` |
| Linux | `~/.local/share/kirari/` | the same folder |

- `kirari.log`: the current session; `kirari.log.1` to `kirari.log.3`: the three previous ones (rotated at every
  launch). Past 32 MB in one session, the log moves to `kirari.1.log` (then `kirari.2.log`); the report reads
  all the parts as one log.
- `kirari-scripted.log`: a launch with a test option (`--seconds`, `--bench-out`, `--rife`…), which is not the user's
  player: no crash mark, and the report button of a later launch does not read it. The options support asks for
  (`--log-debug`, `--vk-autotune`, `--stats`…) write to `kirari.log`. Two players open at once: the second one wrote
  there too, and the line `instance: …` says why it started alone.
- After a session that stopped abruptly, the report and the log give its last step (opening a file, building an
  engine, playing, exporting, the home screen), kept in `session.step` next to the session mark.
- A window that has not answered for 8 s writes a line with its step to `kirari.log` (`the window has not answered…`)
  and, under Windows, a minidump `kirari-frozen-*.dmp`, one per session.
- `crashes/`: the last five minidumps (Windows). When one could not be written, `kirari.log` still has the code of the
  crash and its step. A minidump may contain process memory: do not attach it to a public issue; the maintainer will ask
  for it privately.
- Linux: a stack (module + offset) is written to `kirari.log`; it can be resolved with the build-id given at the top
  of the report. The symbols of a release, like the PDBs of Windows, are an artifact of its workflow run, kept 90
  days.
- More detail in the log: `kirari --log-debug` keeps the debug lines too (the level is `info` otherwise). Among them,
  the reading of Fast interpolation every 5 s; without it, that line is written in the first 8 s, then only when the
  service gap or the lost frames change clearly.
