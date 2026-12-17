# Support: where the log and crash dumps are

The "Report a problem" button (General > Application) copies a cleaned-up report (paths reduced to the file name,
home folder replaced): version, system, card, driver, engine, **settings changed** from the default, the last session
and the end of the log. When the player no longer opens, the files can be taken by hand.

| System | Data folder (`kirari.log`, `kirari.log.1`, `crashes/`) |
|---|---|
| Windows | `%LOCALAPPDATA%\kirari\` |
| Linux | `~/.local/share/kirari/` |

- `kirari.log`: the current session; `kirari.log.1`: the previous one (rotated at every launch).
- `crashes/`: the last five minidumps (Windows). A minidump may contain process memory: do not attach it to a public
  issue; the maintainer will ask for it privately.
- Linux: a stack (module + offset) is written to `kirari.log`; it can be resolved with the build-id given at the top
  of the report.
- More detail in the log: not available for now (the level is `info`).
