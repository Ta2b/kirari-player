// Sonde jetable RC11 : auditorat CPU, puis recherche GPU full uniquement sur les replis constatés.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_autotune.h"
#include "gpu/vulkan/backend/net_build.h"
#include "gpu/vulkan/backend/net_gate.h"
#include "gpu/vulkan/backend/net_lower.h"
#include "gpu/vulkan/backend/vulkan_backend.h"

namespace fs = std::filesystem;
namespace net = kirari::gpu::vk::net;
namespace ir = kirari::gpu::ir;
using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk;

void need(bool x, std::string_view why) { if (!x) throw std::runtime_error(std::string(why)); }
template <class T> T take(std::expected<T, Refusal> value) {
  if (!value) throw std::runtime_error(value.error().detail);
  return std::move(*value);
}
void ok(std::expected<void, Refusal> value) { if (!value) throw std::runtime_error(value.error().detail); }

std::vector<std::string> split(std::string_view value, char sep) {
  std::vector<std::string> fields;
  for (;;) {
    auto pos = value.find(sep);
    fields.emplace_back(value.substr(0, pos));
    if (pos == std::string_view::npos) return fields;
    value.remove_prefix(pos + 1);
  }
}

std::string code(const net::KernelChoice& choice) {
  std::string result = choice.variant + ":";
  for (auto v : choice.tuning) result += std::to_string(v) + ",";
  return result;
}

struct Audit {
  std::string scope;
  std::string device;
  std::string driver;
  std::string candidates;
  std::vector<std::size_t> affected;
  std::map<std::uint64_t, net::KernelChoice> cached_low;
};

Audit audit(const net::ArtifactData& a, const fs::path& file) {
  need(a.fp16 && a.graph.inputs.size() == 1 && a.choices.size() == a.graph.nodes.size(), "artifact identity/graph");
  need(a.graph.tensors.at(a.graph.inputs.front()).dims == ir::Dims{1, 3, 1080, 1920}, "input dimensions");
  need(std::ranges::none_of(a.choices, net::low_precision) && a.notice == PrecisionNotice{}, "expected full artifact");
  need(a.shaders == net::shader_hashes(a.dispatches), "linked SPAN SPIR-V catalog differs from local plan");
  Audit out;
  out.scope = std::format("{}:{}:{}:fp16", a.model_id, a.model_sha256,
                          ir::format_dims(a.graph.tensors.at(a.graph.inputs.front()).dims));
  std::ifstream in(file);
  need(bool(in), "read original tuning cache");
  std::map<std::uint64_t, net::KernelChoice> records;
  for (std::string line; std::getline(in, line);) {
    const auto row = split(line, '\t');
    if (row.size() != 4) continue;
    const auto key = split(row[0], '|');
    if (key.size() != 4 || key[1] != out.scope) continue;
    need(a.device_key == key[0] + ":" + row[3], "tuning cache device/driver mismatch");
    if (out.device.empty()) { out.device = key[0]; out.driver = row[3]; out.candidates = key[3]; }
    need(out.device == key[0] && out.driver == row[3] && out.candidates == key[3], "ambiguous tuner identity");
    std::uint64_t sign = 0;
    const auto signature = std::from_chars(key[2].data(), key[2].data() + key[2].size(), sign, 16);
    need(signature.ec == std::errc{} && signature.ptr == key[2].data() + key[2].size(), "signature parse");
    net::KernelChoice choice{.variant = row[1]};
    if (!row[2].empty()) for (const auto& value : split(row[2], ',')) {
      std::uint32_t v = 0;
      const auto n = std::from_chars(value.data(), value.data() + value.size(), v);
      need(n.ec == std::errc{} && n.ptr == value.data() + value.size(), "tuning parse");
      choice.tuning.push_back(v);
    }
    need(records.emplace(sign, std::move(choice)).second, "duplicate tuning signature");
  }
  need(in.eof() && !records.empty(), "tuning cache incomplete");
  std::set<std::uint64_t> consumed;
  for (std::size_t i = 0; i < a.choices.size(); ++i) {
    const auto sign = net::layer_signature(a.graph, i);
    const auto found = records.find(sign);
    if (found == records.end()) continue;
    consumed.insert(sign);
    const auto& choice = found->second;
    // Le seul repli observé pour ce cas est coopmat_acc16. Ne jamais retuner une couche dont
    // la provenance ou le repli exact est inconnu, ni appliquer de heuristique par nom de nœud.
    if (!net::low_precision(choice)) {
      need(choice == a.choices[i], "full cached choice differs from strict plan");
      continue;
    }
    need(choice.variant == "coopmat_acc16", "unexpected low cache variant");
    const std::array chosen{choice};
    const std::array ref{a.choices[i]};
    need(net::full_precision(chosen, ref).front() == a.choices[i], "actual full plan does not match fallback");
    out.affected.push_back(i);
    out.cached_low.insert_or_assign(sign, choice);
    std::cout << "affected\t" << i << '\t' << a.graph.nodes[i].name << '\t' << std::format("{:016x}", sign)
              << '\t' << code(choice) << '\t' << code(a.choices[i]) << '\n';
  }
  need(consumed.size() == records.size(), "unused records for exact scope");
  // Le témoin fixe 4×8 n'avait modifié que les 24 nœuds du corps. Le cache réel en révèle
  // un autre : /to_pixel/eval_conv/Conv, même repli mais troisième signature distincte.
  need(out.affected.size() == 25 && out.cached_low.size() == 3, "expected 25 nodes / 3 low signatures");
  std::cout << "AUDIT\t" << out.affected.size() << '\t' << out.cached_low.size() << '\t' << records.size()
            << '\t' << a.choices.size() << '\t' << a.dispatches.size() << '\t' << out.device << '\t'
            << out.driver << '\t' << out.candidates << '\n';
  return out;
}

int tune(net::ArtifactData a, const Audit& source, const fs::path& scratch) {
  need(fs::is_directory(scratch), "private GPU scratch absent");
  const fs::path cache = scratch / "backend", tuner_file = scratch / "full-only.tsv", plan = scratch / "candidate.ajpvk";
  need(!fs::exists(cache) && !fs::exists(tuner_file) && !fs::exists(plan), "GPU scratch not fresh");
  fs::create_directory(cache);
  BackendInit init{.cache_dir = cache, .log = [](BackendLogLevel, std::string_view msg) {
    std::cout << "backend\t" << msg << std::endl;
  }};
  auto b = take(VulkanBackend::create(init, BackendOptions{.autotune = false, .strict_precision = true}));
  const auto& p = b->profile();
  constexpr std::array<uint8_t, 16> uuid{0x73, 0x4b, 0x8f, 0x77, 0x02, 0x47, 0xbd, 0x1e,
                                         0x82, 0xeb, 0x5a, 0x94, 0xbb, 0x03, 0x1e, 0x31};
  need(b->capabilities().device_name == "NVIDIA GeForce RTX 4070 Ti" && b->context().uuid() == uuid &&
       p.key == a.device_key && p.stable_key == source.device && p.driver_build == source.driver &&
       net::candidate_set(p.target) == source.candidates && p.target.matrix_units && p.target.matrix_f16_acc,
       "RTX/profile/driver/target mismatch");
  take(net::verify_artifact(a, p));
  auto pipelines = take(PipelineCache::create(b->context()));
  net::Autotuner tuner(b->context(), b->memory(), *pipelines, p, tuner_file, {}, std::span<const net::PresetTable>{});
  const auto new_scope = source.scope + ":precision-full-v1";
  auto choices = a.choices;
  std::size_t changed = 0;
  auto reference = take(net::reference_choices(a.graph, p.target));
  for (const auto i : source.affected) {
    auto candidates = take(net::candidates(a.graph, i, p.target));
    const auto sign = net::layer_signature(a.graph, i);
    need(std::ranges::find(candidates, source.cached_low.at(sign)) != candidates.end(), "cached low choice not enumerated");
    std::erase_if(candidates, net::low_precision);
    need(candidates.size() > 1 && std::ranges::find(candidates, a.choices[i]) != candidates.end() &&
         std::ranges::find(candidates, reference[i]) != candidates.end(), "full candidates incomplete");
    choices[i] = take(tuner.choose(a.graph, i, candidates, new_scope));
    need(!net::low_precision(choices[i]) && std::ranges::find(candidates, choices[i]) != candidates.end(), "inadmissible winner");
    if (choices[i] != a.choices[i]) ++changed;
    std::cout << "retuned\t" << i << '\t' << std::format("{:016x}", sign) << '\t' << candidates.size()
              << '\t' << code(a.choices[i]) << '\t' << code(choices[i]) << std::endl;
  }
  for (const auto& decision : tuner.decisions()) std::cout << "decision\t" << decision << '\n';
  std::cout << "TUNING\t" << changed << '\t' << tuner.measured() << '\t' << tuner.cached() << '\t'
            << tuner.rejected() << '\t' << tuner.pruned() << '\t' << tuner.reverified() << std::endl;
  need(tuner.measured() == source.cached_low.size() && tuner.cached() == source.affected.size() - source.cached_low.size()
       && tuner.reverified() == 0 && tuner.reduced().empty(), "retune did not measure exactly the fresh full signatures");
  ok(tuner.save());
  if (changed == 0) { std::cout << "UNCHANGED\n"; return 0; }
  std::vector<std::vector<net::KernelChoice>> sets{reference, a.choices, choices};
  const auto fidelity = take(net::network_fidelity(b->context(), b->memory(), *pipelines, a.graph, sets, p.target,
      {.report = [](float frac, const std::string& stage) { std::cout << "gate\t" << frac << '\t' << stage << std::endl; }}));
  need(fidelity.db.size() == sets.size(), "unexpected fidelity result");
  const auto& db = fidelity.db;
  std::cout << std::format("FIDELITY\t{:.9f}\t{:.9f}\t{:.9f}\n", db[0], db[1], db[2]) << std::flush;
  need(std::ranges::all_of(db, [](double v) { return std::isfinite(v); }) &&
       net::gate_verdict(db[0], db[1], std::nullopt, true) == net::GateVerdict::Keep &&
       net::gate_verdict(db[0], db[2], std::nullopt, true) == net::GateVerdict::Keep, "strict graph quality red");
  auto program = take(net::lower(a.graph, choices, p.target));
  a.choices = std::move(choices);
  a.dispatches = std::move(program.dispatches);
  a.shaders = net::shader_hashes(a.dispatches);
  take(net::verify_artifact(a, p));
  ok(net::write_file(plan, net::serialize(a)));
  std::cout << "CANDIDATE_STRICT\t" << changed << '\t' << a.dispatches.size() << '\t' << plan << '\n';
  return 0;
}

int main(int argc, char** argv) try {
  need(argc == 5 || argc == 6, "usage: MODE ARTIFACT MODEL_SHA ORIGINAL_TSV [NEW_GPU_SCRATCH]");
  const std::string_view mode = argv[1];
  need((mode == "inspect" && argc == 5) || (mode == "tune" && argc == 6), "mode");
  auto a = take(net::deserialize(take(net::read_file(argv[2]))));
  need(a.model_sha256 == argv[3], "model SHA mismatch");
  const auto matched = audit(a, argv[4]);
  if (mode == "inspect") return 0;
  return tune(std::move(a), matched, argv[5]);
} catch (const std::exception& e) { std::cerr << "REFUS\t" << e.what() << '\n'; return 1; }
