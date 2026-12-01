"""Surcouche hôte privée du réglage RIFE 4.25 ; la trace témoin reste le contrat."""

from make_patch import HEADER, replace

DATA = 'rife_tile_shortlist_data.h'
HELPER = 'rife_tile_shortlist.h'
NET = 'rife_native_net.cu'
FUSED = 'tensorrt_rife_fused.cpp'

HELPER_TEXT = r'''#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>

#include "gpu/cuda/backend/rife_tile_shortlist_data.h"
#include "gpu/cuda/backend/rife_tile_trace.h"

namespace kirari::gpu::cuda::rife_tile_shortlist {

// Le champ avant le seuil est l'empreinte propre au binaire privé. Comparer les autres champs
// de l'identité intégralement, puis vérifier les poids dérivés dans leur ordre d'origine.
inline bool matches(std::string_view identity, std::span<const std::string> digests) noexcept {
  const std::string_view observed = kIdentity;
  const auto last = identity.rfind('|');
  const auto old_last = observed.rfind('|');
  if (last == std::string_view::npos || old_last == std::string_view::npos || last == 0 || old_last == 0)
    return false;
  const auto previous = identity.rfind('|', last - 1);
  const auto old_previous = observed.rfind('|', old_last - 1);
  if (previous == std::string_view::npos || old_previous == std::string_view::npos ||
      last - previous != 17 || old_last - old_previous != 17)
    return false;
  return identity.substr(0, previous) == observed.substr(0, old_previous) &&
         identity.substr(last) == observed.substr(old_last) && std::ranges::equal(digests, kPieceSha256);
}

struct Counts {
  std::size_t wanted = 0;
  std::size_t found = 0;
  std::size_t accepted = 0;
  std::size_t full = 0;
  std::size_t timings = 0;
};

inline thread_local Counts counts;
inline thread_local bool active = false;

class Session {
 public:
  explicit Session(bool wanted) noexcept : owns_(wanted && rife_tile_trace::active && !active) {
    if (owns_) {
      counts = {};
      active = true;
    }
  }
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  ~Session() {
    if (owns_) active = false;
  }
  Counts result() const noexcept { return owns_ ? counts : Counts{}; }

 private:
  bool owns_;
};

inline const Entry* find(const rife_tile_trace::Shape& shape) noexcept {
  if (!active) return nullptr;
  ++counts.wanted;
  const auto found = std::ranges::find(kRows, shape, &Entry::shape);
  if (found == kRows.end() || found->count < 1 || found->count > static_cast<int>(found->configs.size()))
    return nullptr;
  ++counts.found;
  return &*found;
}

inline bool includes(const Entry& row, const rife_tile_trace::Config& cfg) noexcept {
  const auto end = row.configs.begin() + row.count;
  return std::find(row.configs.begin(), end, cfg) != end;
}

}  // namespace kirari::gpu::cuda::rife_tile_shortlist
'''


def tune(text):
    text = replace(text, '#include "gpu/cuda/backend/rife_tile_trace.h"',
                   '#include "gpu/cuda/backend/rife_tile_shortlist.h"\n'
                   '#include "gpu/cuda/backend/rife_tile_trace.h"')
    text = replace(text, 'namespace trace = rife_tile_trace;',
                   'namespace trace = rife_tile_trace;\nnamespace shortlist = rife_tile_shortlist;')
    text = replace(text, '    trace::Layer measured({at.piece,', '    const trace::Shape traced_shape{at.piece,')
    text = replace(text, '                           layer.phases, layer.residual, layer.activation});',
                   '                           layer.phases, layer.residual, layer.activation};\n'
                   '    trace::Layer measured(traced_shape);')
    start = '    layer.rejected = 0;\n    for (const Config& cfg : configs) {'
    end = '    if (fastest == std::numeric_limits<float>::infinity() || !shape(layer, best)) {'
    body = text.split(start, 1)[1].split(end, 1)[0]
    text = replace(text, start + body + end, '''    bool suggestion_eligible = false;
    const auto scan = [&](const shortlist::Entry* row) {
      best = reference;
      fastest = std::numeric_limits<float>::infinity();
      layer.rejected = 0;
      for (const Config& cfg : configs) {
        const bool simplest = same_shape(cfg, reference);
        const trace::Config key = trace::config(cfg);
        const bool suggested = row != nullptr && shortlist::includes(*row, key);
        if (row != nullptr && !simplest && !suggested) continue;
        if (!shape(layer, cfg)) continue;
        w = packed(cfg.ct);
        if (w == nullptr) return false;
        const std::optional<rn::Bench::Timing> timed = at.bench->time(layer, w, error);
        if (row != nullptr) ++shortlist::counts.timings;
        if (!timed) {
          measured.timing_error(key);
          return false;
        }
        measured.scored(key, timed->ms, timed->differs, !timed->differs || simplest);
        if (timed->differs && !simplest) {
          ++layer.rejected;
          continue;
        }
        suggestion_eligible |= suggested && std::isfinite(timed->ms);
        if (timed->ms < fastest) {
          fastest = timed->ms;
          best = cfg;
        }
      }
      return true;
    };
    const auto* row = shortlist::find(traced_shape);
    if (row != nullptr && !scan(row)) return false;
    if (suggestion_eligible) {
      ++shortlist::counts.accepted;
    } else {
      if (row != nullptr) {
        ++shortlist::counts.full;
        measured.reset_candidates();
      }
      if (!scan(nullptr)) return false;
    }
''' + end)
    return text


def load(text):
    text = replace(text, '#include <array>\n', '#include <array>\n#include <chrono>\n')
    text = replace(text, '#include "gpu/cuda/backend/rife_tile_trace.h"',
                   '#include "gpu/cuda/backend/rife_tile_shortlist.h"\n'
                   '#include "gpu/cuda/backend/rife_tile_trace.h"')
    first = '  const std::string identity = verdict_identity(properties_, driver_version_, artifact.cache_key);\n'
    trace_start = '  const char* const flag = std::getenv("KIRARI_AB_RIFE425_TRACE_TILES");'
    trace_end = '  rife_tile_trace::Trial tile_trace(trace, identity, properties_.multiProcessorCount, runtime_version_,'
    trace_predicate = trace_start + text.split(trace_start, 1)[1].split(trace_end, 1)[0]
    text = replace(text, trace_predicate, '')
    text = replace(text, first, trace_predicate + '''  const std::string base_identity = verdict_identity(properties_, driver_version_, artifact.cache_key);
  const char* const shortlist_flag = std::getenv("KIRARI_AB_RIFE425_SHORTLIST");  // env: banc
  const bool requested = trace && shortlist_flag != nullptr && std::string_view(shortlist_flag) == "1";
  const bool shortlist = requested && rife_tile_shortlist::matches(base_identity, manifest->digests);
  const std::string identity = shortlist ? base_identity + "|shortlist-v1" : base_identity;
''')
    return replace(text, '''  rife_tile_trace::Trial tile_trace(trace, identity, properties_.multiProcessorCount, runtime_version_,
                                   trace ? getInferLibVersion() : 0, NV_TENSORRT_BUILD, manifest->width,
                                   manifest->height, manifest->digests);
  auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);
  tile_trace.finish(trial.has_value());''', '''  if (requested && !shortlist) std::fprintf(stderr, "KR425S\\tfallback\\tidentity\\n");
  const auto run_trial = [&](bool use_shortlist) {
    rife_tile_trace::Trial tile_trace(trace, identity, properties_.multiProcessorCount, runtime_version_,
                                     trace ? getInferLibVersion() : 0, NV_TENSORRT_BUILD, manifest->width,
                                     manifest->height, manifest->digests);
    rife_tile_shortlist::Session selection(use_shortlist);
    const auto started = std::chrono::steady_clock::now();
    auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto counts = selection.result();
    tile_trace.finish(trial.has_value());
    if (trace) std::fprintf(stderr, "KR425TIME\\t%s\\t%.9f\\n", use_shortlist ? "short" : "full", seconds);
    if (use_shortlist)
      std::fprintf(stderr, "KR425S\\tlayers\\t%zu\\t%zu\\t%zu\\t%zu\\t%zu\\n", counts.wanted, counts.found,
                   counts.accepted, counts.full, counts.timings);
    const bool tried_shortlist = counts.accepted > 0 || (!trial && counts.found > 0);
    return std::pair{std::move(trial), tried_shortlist};
  };
  auto [trial, tried_shortlist] = run_trial(shortlist);
  if (tried_shortlist && (trial ? !engine.native() : !fused_trial::fatal(trial.error().code))) {
    std::fprintf(stderr, "KR425S\\tfallback\\tchain\\n");
    trial = run_trial(false).first;
  }''')


def apply(updates: dict[str, str], data_header: str) -> dict[str, str]:
    """Ajoute les sources de présélection à la sortie du générateur de trace épinglé."""
    if any(name in updates for name in (DATA, HELPER)):
        raise ValueError('surcouche présélection déjà appliquée')
    output = dict(updates)
    output[NET] = tune(output[NET])
    output[FUSED] = load(output[FUSED])
    output[HEADER] = replace(output[HEADER], '  void scored(Config cfg,',
                             '  void reset_candidates() noexcept {\n'
                             '    size_ = 0;\n'
                             '    overflow_ = false;\n'
                             '  }\n\n'
                             '  void scored(Config cfg,')
    output[DATA] = data_header
    output[HELPER] = HELPER_TEXT
    return output
