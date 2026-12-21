// The cleaned log: kirari.log is attached to a public report, it must tell neither the user name nor where
// their videos are. The home directory becomes "~" in each line, at the sink input, then every absolute path
// is reduced to its file name.
#pragma once

#include <string>
#include <string_view>

#include <spdlog/common.h>

namespace kirari {

// The home directory, in UTF-8, as the system gives it. Empty: nothing is replaced.
void set_log_home(std::string_view home);

// text, with the home directory replaced by "~", under both its separators ("\" and "/"), at a component
// boundary only ("/home/al" does not touch "/home/alice"), case-insensitively on Windows and also in its 8.3
// short form; the user name under /run/media/ and /media/ becomes "<user>"; the value of a secret
// (access_token=, refresh_token=, client_secret=, "Bearer ", an OAuth "?code=" or "&code=") becomes
// "<hidden>".
std::string redact_log_text(std::string_view text);

// text without directories: every absolute path (Windows "D:\…", UNC, POSIX "/…", "~/…") is reduced to
// "…/<file name>". The rest of the line after the name is kept. The "Report a problem" report and the
// kirari.log file go through it.
std::string reduce_log_paths(std::string_view text);

// A sink that writes to inner each line passed through redact_log_text then reduce_log_paths: kirari.log is
// as clean as the report.
spdlog::sink_ptr redacting_sink(spdlog::sink_ptr inner);

}  // namespace kirari
