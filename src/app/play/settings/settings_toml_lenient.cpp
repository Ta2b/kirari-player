// The lenient reading of play.toml: the faulty key set aside, the keys of a more recent version kept; the
// contract is in settings_toml_lenient.h.
#include "app/play/settings/settings_toml_lenient.h"

#include <format>
#include <string>

namespace kirari::app::play {

// Removes from root the key (otherwise the section) whose removal makes the file accepted; false if none.
bool drop_offending(toml::table& root, const Refusal& refusal, std::vector<std::string>* dropped,
                    const TableReader& read) {
  // The same refusal: same code and same key; without a key (a rule between two values), same detail.
  const auto same = [&](const Refusal& other) {
    return other.code == refusal.code && other.key == refusal.key &&
           (!refusal.key.empty() || other.detail == refusal.detail);
  };
  const std::string& detail = refusal.detail;
  for (auto& [section_key, section_node] : root) {
    toml::table* table = section_node.as_table();
    if (table == nullptr) continue;
    for (auto& [key, value] : *table) {
      const std::string where(section_key.str());
      const std::string name(key.str());
      toml::table trial = root;
      if (toml::table* in_trial = trial.get_as<toml::table>(where)) in_trial->erase(name);
      if (auto tried = read(trial); !tried && same(tried.error())) continue;
      if (dropped != nullptr) dropped->push_back(std::format("{}.{} ({})", where, name, detail));
      table->erase(name);
      return true;
    }
  }
  for (auto& [section_key, section_node] : root) {
    if (section_node.as_table() == nullptr) continue;
    const std::string where(section_key.str());
    toml::table trial = root;
    trial.erase(where);
    if (auto tried = read(trial); !tried && same(tried.error())) continue;
    if (dropped != nullptr) dropped->push_back(std::format("[{}] ({})", where, detail));
    root.erase(where);
    return true;
  }
  return false;
}

namespace {

// The paths of the table's values (outside sub-tables), "a", "b.c"…
void leaves(const toml::table& table, std::vector<std::vector<std::string>>& out,
            std::vector<std::string>& at) {
  for (const auto& [key, node] : table) {
    at.emplace_back(key.str());
    if (const toml::table* child = node.as_table())
      leaves(*child, out, at);
    else
      out.push_back(at);
    at.pop_back();
  }
}

toml::table* table_at(toml::table& root, const std::vector<std::string>& path, bool create) {
  toml::table* table = &root;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    toml::node* next = table->get(path[i]);
    if (next == nullptr && create) next = &table->insert(path[i], toml::table{}).first->second;
    table = next != nullptr ? next->as_table() : nullptr;
    if (table == nullptr) return nullptr;
  }
  return table;
}

}  // namespace

void keep_unknown_keys(toml::table& fresh, const toml::table& existing, const TableReader& read) {
  const auto baseline = read(existing);
  if (!baseline) return;
  std::vector<std::vector<std::string>> paths;
  std::vector<std::string> at;
  leaves(existing, paths, at);
  // Each leaf costs two copies of the table: beyond this, it is not a settings file, its unknown keys are not
  // kept.
  constexpr std::size_t kMaxLeaves = 2000;
  if (paths.size() > kMaxLeaves) return;
  for (const std::vector<std::string>& path : paths) {
    const toml::table* fresh_parent = table_at(fresh, path, false);
    if (fresh_parent != nullptr && fresh_parent->contains(path.back())) continue;
    toml::table without = existing;
    toml::table* parent = table_at(without, path, false);
    if (parent == nullptr) continue;
    const toml::node* value = parent->get(path.back());
    if (value == nullptr) continue;
    toml::table holder;  // the kept value, copied before the removal
    holder.insert("v", *value);
    parent->erase(path.back());
    const auto changed = read(without);
    if (!changed || !(*changed == *baseline))
      continue;  // a key that was read: the write redoes it, or
                 // removes it
    if (toml::table* target = table_at(fresh, path, true)) target->insert(path.back(), *holder.get("v"));
  }
}

}  // namespace kirari::app::play
