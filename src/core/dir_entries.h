// The entries of a directory, read without exceptions. A loop "for (… : directory_iterator(dir, error))"
// throws when the increment fails (directory removed during the walk, permissions): the error_code only
// covers construction. Here the increment takes the error_code, and an error stops the list and keeps it in
// error.
#pragma once

#include <filesystem>
#include <system_error>
#include <vector>

namespace kirari::core {

template <class Iterator>
std::vector<std::filesystem::directory_entry> entries_of(Iterator it, std::error_code& error) {
  std::vector<std::filesystem::directory_entry> entries;
  for (; !error && it != Iterator(); it.increment(error)) entries.push_back(*it);
  return entries;
}

inline std::vector<std::filesystem::directory_entry> dir_entries(const std::filesystem::path& dir,
                                                                 std::error_code& error) {
  return entries_of(std::filesystem::directory_iterator(dir, error), error);
}

inline std::vector<std::filesystem::directory_entry> tree_entries(
    const std::filesystem::path& dir, std::error_code& error,
    std::filesystem::directory_options options = std::filesystem::directory_options::skip_permission_denied) {
  return entries_of(std::filesystem::recursive_directory_iterator(dir, options, error), error);
}

}  // namespace kirari::core
