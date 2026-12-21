# Support: where the log and crash dumps are

The "Report a problem" button (General > Application) copies a cleaned-up report (paths reduced to the file name,
home folder replaced): version, system, card, driver, engine, **settings changed** from the default, the last session
and the end of the log. When the player no longer opens, the files can be taken by hand.

| System | Data folder (`kirari.log`, `kirari.log.1`, `crashes/`) | Settings (`play.toml`, `user.toml`) |
|---|---|---|
| Windows | `%LOCALAPPDATA%\kirari\` | `%APPDATA%\kirari\` |
| Linux | `~/.local/share/kirari/` | the same folder |

- `kirari.log`: the current session; `kirari.log.1` to `kirari.log.3`: the three previous ones (rotated at every
  launch). Past 32 MB in one session, the log moves to `kirari.1.log` (then `kirari.2.log`); the report takes the end
  of `kirari.1.log` when the current part is short.
- After a session that stopped abruptly, the report and the log give its last step (opening a file, building an
  engine, playing, exporting), kept in `session.step` next to the session mark.
- `crashes/`: the last five minidumps (Windows). A minidump may contain process memory: do not attach it to a public
  issue; the maintainer will ask for it privately.
- Linux: a stack (module + offset) is written to `kirari.log`; it can be resolved with the build-id given at the top
  of the report.
- More detail in the log: `kirari --log-debug` keeps the debug lines too (the level is `info` otherwise).
