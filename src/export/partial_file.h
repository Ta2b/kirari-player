// An export's temporary file and the cleanup of interrupted exports. The export writes into a dot file next
// to its destination (hidden on Linux, visible in the Windows Explorer), renamed at the end; a crash or a
// power cut leaves it behind, and the next export in that folder removes it. The given name and the
// recognized name live here together: they had drifted apart, and no temporary was removed anymore.
#pragma once

#include <chrono>
#include <filesystem>

namespace kirari::exporter {

// A new name in `output`'s folder (".kirari-export-<clock>-<rank>.partial"): a dot file, unique within the
// process, and recognized by is_partial_file. It is not given the Windows hidden attribute: a rename keeps
// it, and the finished export would come out hidden.
std::filesystem::path partial_path_for(const std::filesystem::path& output);

// True for an export temporary: a name from partial_path_for, or the one of the versions that wrote
// "<destination>.partial" next to a name proposed by the player ("[kirari …").
bool is_partial_file(const std::filesystem::path& path);

// Removes from the folder the export temporaries written more than `age` ago; returns their count. A file
// that is not an export temporary is never touched.
int purge_stale_partials(const std::filesystem::path& dir, std::chrono::hours age = std::chrono::hours(24));

}  // namespace kirari::exporter
