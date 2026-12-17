// The log file (kirari.log): opened by its path, hence in UTF-16 on Windows. spdlog, built without wchar_t,
// only opens a name in the ANSI code page: a data directory with a Japanese or Russian name on a French
// Windows did not open, and the log went silently.
#pragma once

#include <cstddef>
#include <filesystem>

#include <spdlog/common.h>

namespace kirari {

// A sink that writes to file, opened for appending. Past max_bytes, file becomes <name>.1<ext>, the old
// <name>.1<ext> becomes <name>.2<ext>, and so on up to parts (beyond: deleted), like spdlog's
// rotating_file_sink. nullptr if the file does not open.
spdlog::sink_ptr log_file_sink(const std::filesystem::path& file, std::size_t max_bytes, std::size_t parts);

// The name of part index of file: "kirari.log", "kirari.1.log", "kirari.2.log".
std::filesystem::path log_part(const std::filesystem::path& file, std::size_t index);

// At launch: the logs of the kept previous sessions remain (kirari.log.1 the most recent); after a freeze or
// a hard stop, the relaunch keeps the one that bears its trace. The parts of a session that ran too long
// (kirari.1.log, kirari.2.log, up to parts) rotate with their log: kirari.1.log.1 is from the same session as
// kirari.log.1.
void rotate_session_logs(const std::filesystem::path& file, int kept, std::size_t parts);

}  // namespace kirari
