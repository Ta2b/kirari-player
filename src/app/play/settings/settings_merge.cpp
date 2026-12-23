// Merging play.toml at rewrite: the values the lenient reading set aside and this process's changes; the
// contract is in settings_toml_lenient.h.
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "app/play/settings/settings_schema.h"
#include "app/play/settings/settings_toml_lenient.h"

namespace kirari::app::play {
namespace {

std::string text_of(const toml::node& node) {
  std::ostringstream out;
  node.visit([&out](const auto& value) { out << value; });
  return out.str();
}

// The node at path (sections then key), or null.
const toml::node* node_at(const toml::table& root, const std::vector<std::string>& path) {
  const toml::table* table = &root;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    const toml::node* next = table->get(path[i]);
    table = next != nullptr ? next->as_table() : nullptr;
    if (table == nullptr) return nullptr;
  }
  return table->get(path.back());
}

// A choice of a list (a preset, an engine, an output mode): a later player adds names to it without a new
// file version. A refused folder, language or card name is a mistake of this version.
bool choice_name(const std::vector<std::string>& path, const toml::node& value) {
  return value.is_string() && path.size() == 2 &&
         !setting_names(SettingKey{.section = path[0], .name = path[1]}).empty();
}

bool same_value(const toml::node& a, const toml::node& b) {
  return a.type() == b.type() && text_of(a) == text_of(b);
}

// The values of existing missing from pruned: path and value. A whole section set aside gives each of its
// values.
void rejected_leaves(const toml::table& existing, const toml::table* pruned, std::vector<std::string>& at,
                     std::vector<std::pair<std::vector<std::string>, const toml::node*>>& out) {
  for (const auto& [key, node] : existing) {
    at.emplace_back(key.str());
    const toml::node* kept = pruned != nullptr ? pruned->get(key.str()) : nullptr;
    if (const toml::table* child = node.as_table()) {
      rejected_leaves(*child, kept != nullptr ? kept->as_table() : nullptr, at, out);
    } else if (kept == nullptr) {
      out.emplace_back(at, &node);
    }
    at.pop_back();
  }
}

}  // namespace

int keep_rejected_values(toml::table& fresh, const toml::table& existing, const toml::table& pruned,
                         const toml::table& read_back, bool newer_file) {
  std::vector<std::pair<std::vector<std::string>, const toml::node*>> rejected;
  std::vector<std::string> at;
  rejected_leaves(existing, &pruned, at, rejected);
  int dropped = 0;
  for (const auto& [path, value] : rejected) {
    const toml::node* now = node_at(fresh, path);
    const toml::node* lenient = node_at(read_back, path);
    // Changed by this process since the reading: its own wins.
    if (now != nullptr && (lenient == nullptr || !same_value(*now, *lenient))) continue;
    // A number out of range or a wrong type in a file of this version is a mistake, not a newer player's
    // value: kept, it would come back at every launch with its note, and nothing in the menu could clear it.
    // A choice name stays: a later player adds engines and presets without a new file version.
    if (!newer_file && !choice_name(path, *value)) {
      ++dropped;
      continue;
    }
    toml::table* table = &fresh;
    for (std::size_t i = 0; i + 1 < path.size() && table != nullptr; ++i) {
      toml::node* next = table->get(path[i]);
      if (next == nullptr) next = &table->insert(path[i], toml::table{}).first->second;
      table = next->as_table();
    }
    if (table != nullptr)
      value->visit([table, &key = path.back()](const auto& copy) { table->insert_or_assign(key, copy); });
  }
  return dropped;
}

void apply_own_changes(toml::table& disk, const toml::table& before, const toml::table& now) {
  for (const auto& [key, value] : now) {
    const toml::node* was = before.get(key.str());
    const toml::table* now_table = value.as_table();
    // A table (audio.device_delays, "{}" as long as no device has a delay) is merged key by key, one missing
    // from before as if it were empty: another launch's devices on disk stay.
    if (now_table != nullptr && (was == nullptr || was->is_table())) {
      toml::table* on_disk = disk.get_as<toml::table>(key.str());
      if (on_disk == nullptr) {
        disk.insert_or_assign(key.str(), *now_table);
        continue;
      }
      static const toml::table kEmpty;
      apply_own_changes(*on_disk, was != nullptr ? *was->as_table() : kEmpty, *now_table);
      continue;
    }
    if (was == nullptr || was->type() != value.type() || text_of(*was) != text_of(value))
      value.visit([&disk, &key](const auto& copy) { disk.insert_or_assign(key.str(), copy); });
  }
  for (const auto& [key, value] : before)
    if (!now.contains(key.str())) disk.erase(key.str());
}

}  // namespace kirari::app::play
