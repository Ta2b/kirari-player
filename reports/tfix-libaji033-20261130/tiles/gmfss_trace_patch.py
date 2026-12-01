#!/usr/bin/env python3
"""Produit un patch privé sur stdout, sans jamais écrire dans la copie source."""

import argparse
import difflib
import hashlib
import sys
from pathlib import Path

BACKEND = Path("src/gpu/cuda/backend")
SOURCES = {
    "gmfss_conv_tune.cu": "867319de40463121dc2efc8f92846290264c93f2bb2e78bf954a8667c2f22bf0",
    "gmfss_trial.cpp": "4b9318fec1d442c3077acbafbc14c76155ea9b4bfd75d4657469406069fe16f2",
    "rife_native_bench.cu": "af32ad2e2871b6d985cb8ef535a01487b3b6e2751ae32d8ae79c19ed7fccc0cf",
    "gmfss_conv_plan.cu": "b336dc3f977f879f861a40a4be74eae3a5d39a87b1428c9c0e12555ae00cbec3",
}
HEADER = "gmfss_tiles_trace.h"
INCLUDE = f'#include "gpu/cuda/backend/{HEADER}"\n'


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"ancre absente ou ambiguë : {old!r}")
    return text.replace(old, new)


def changed(name, text):
    if name == "rife_native_bench.cu":
        anchor = '#include "gpu/cuda/backend/rife_native_layer.h"\n'
        text = replace(text, anchor, INCLUDE + anchor)
        return replace(
            text, "    if (batch > 0) timing.ms = std::min(timing.ms, ms / kBatch);  // le lot 0 chauffe",
            "    if (batch > 0) {  // le lot 0 chauffe\n"
            "      timing.ms = std::min(timing.ms, ms / kBatch);\n"
            "      if (auto* samples = gmfss_tiles_trace::destination; samples != nullptr)\n"
            "        (*samples)[static_cast<std::size_t>(batch - 1)] = ms / kBatch;\n"
            "    }",
        )
    text = replace(text, '#include "gpu/cuda/backend/gmfss_' + (
        'mix.h"\n' if name == "gmfss_trial.cpp" else 'conv_plan.cuh"\n'),
        '#include "gpu/cuda/backend/gmfss_' + (
            'mix.h"\n' if name == "gmfss_trial.cpp" else 'conv_plan.cuh"\n') + INCLUDE)
    if name == "gmfss_trial.cpp":
        text = replace(text, "  // Un banc à réglage forcé", "  namespace trace = gmfss_tiles_trace;\n"
                       "  trace::run = 0;\n  // Un banc à réglage forcé")
        return replace(text, '  return cache / ("gmfss-mix-" + prepare::sha256_hex(identity) + ".verdict");',
                       '  const auto digest = prepare::sha256_hex(identity);\n'
                       '  if (trace::enabled()) {\n'
                       '    trace::run = ++trace::sequence;\n'
                       '    trace::line("KT1\\tidentity\\t%u\\t%s\\t%d\\t%s\\n", trace::run, digest.c_str(),\n'
                       '                device.multiProcessorCount, identity.c_str());\n'
                       '  }\n'
                       '  return cache / ("gmfss-mix-" + digest + ".verdict");')
    text = replace(text, "using rn::Kind;", "using rn::Kind;\nnamespace trace = gmfss_tiles_trace;")
    if name == "gmfss_conv_plan.cu":
        text = replace(text, "  const Tuner plan = select_plan(grid, io, tuner);",
                       '  trace::network = io.rgb >= 0 ? "GridNet" : (io.image >= 0 ? "FeatureNet" : "MetricNet");\n'
                       "  const Tuner plan = select_plan(grid, io, tuner);")
        return replace(text, "    ++tuner.tuning.reused;", '''    if (trace::run != 0 && width_ == 960 && height_ == 576) {
      const int local = static_cast<int>(&layer - layers_.data());
      const int origin = tuner.tuning.layers + static_cast<int>(same - layers_.data());
      for (std::size_t s = 0; s < kSums.size(); ++s)
        trace::shape({tuner.tuning.layers + local, local, static_cast<int>(s)}, layer, Rows{},
                     "twin_unmeasured", 0, origin);
    }
    ++tuner.tuning.reused;''')
    return tune_changes(text)


def tune_changes(text):
    text = replace(text, "                                  std::string& error) {\n  const auto known =",
                   "                                  std::string& error, const trace::Key* key,\n"
                   "                                  const rn::Config* reference) {\n  const auto known =")
    text = replace(text, "  const auto timed = tuner.bench->time(\n      shot_of", "  trace::Capture capture(key != nullptr);\n"
                   "  const auto timed = tuner.bench->time(\n      shot_of")
    text = replace(text, "  if (!timed) return false;\n  ++tuner.tuning.measured;\n  if (timed->differs || !std::isfinite(timed->ms)) return std::nullopt;",
                   '''  if (key != nullptr) {
    auto sample = trace::sample("cache", &*cfg == reference, timed ? &*timed : nullptr, capture.batches);
    sample.selected = timed && !timed->differs && std::isfinite(timed->ms);
    trace::candidate(*key, *cfg, sample);
  }
  if (!timed) return false;
  ++tuner.tuning.measured;
  if (timed->differs || !std::isfinite(timed->ms)) return std::nullopt;''')
    text = replace(text, "                    Shape& best, std::string& error) {\n  const auto weights =",
                   '''                    Shape& best, std::string& error, const trace::Key* key) {
  std::vector<trace::Sample> samples;
  if (key != nullptr) samples.reserve(configs.size());
  const rn::Config* winner = nullptr;
  const auto emit = [&] {
    if (key == nullptr) return;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      samples[i].selected = &configs[i] == winner;
      trace::candidate(*key, configs[i], samples[i]);
    }
  };
  const auto weights =''')
    text = replace(text, "    const std::optional<rn::Bench::Timing> timed =\n", "    trace::Capture capture(key != nullptr);\n"
                   "    const std::optional<rn::Bench::Timing> timed =\n")
    text = replace(text, "    if (!timed) return false;\n    ++tuner.tuning.measured;\n    if (timed->differs && &cfg != reference)",
                   '''    if (key != nullptr)
      samples.push_back(trace::sample("search", &cfg == reference, timed ? &*timed : nullptr, capture.batches));
    if (!timed) {
      winner = nullptr;
      emit();
      return false;
    }
    ++tuner.tuning.measured;
    if (timed->differs && &cfg != reference)''')
    text = replace(text, "      best = shape_for(layer, sums, cfg, layer.oh);\n      best.ms = timed->ms;",
                   "      best = shape_for(layer, sums, cfg, layer.oh);\n      best.ms = timed->ms;\n      winner = &cfg;")
    text = replace(text, "  best.rejected = rejected;\n  if (flow", "  emit();\n  best.rejected = rejected;\n  if (flow")
    text = replace(text, "  if (tuner.bench == nullptr) return tune_fixed(tuner.fixed_large_mask, s, layer, error);",
                   '''  const int local = static_cast<int>(&layer - layers_.data());
  const int index = tuner.tuning.layers + local;
  const trace::Key key{index, local, static_cast<int>(s)};
  const bool traced = trace::run != 0 && width_ == 960 && height_ == 576;
  if (tuner.bench == nullptr) {
    const bool ok = tune_fixed(tuner.fixed_large_mask, s, layer, error);
    if (traced) trace::shape(key, layer, Rows{}, ok ? "fixed_unmeasured" : "fixed_error", 0);
    return ok;
  }''')
    text = replace(text, '    error = std::string("aucune forme en sommes ")',
                   '    if (traced) trace::shape(key, layer, Rows{}, "no_reference", configs.size());\n'
                   '    error = std::string("aucune forme en sommes ")')
    text = replace(text, "    ++tuner.tuning.single;", '''    if (traced) {
      trace::shape(key, layer, Rows{}, "single_unmeasured", 1);
      trace::candidate(key, *reference, trace::Sample{"single", "unmeasured", true, true, false, false});
    }
    ++tuner.tuning.single;''')
    return replace(text, '''          shot_of(layer, band, first, sums, layer.packs[pack_index(reference->ct)].as<const void>()), error))
    return false;
  const int index = tuner.tuning.layers + static_cast<int>(&layer - layers_.data());
  const auto restored = restore_shape(tuner, layer, index, s, configs, band, best, error);
  if (restored ? !*restored : !measure_shapes(tuner, layer, sums, configs, reference, band, best, error))
    return false;''', '''          shot_of(layer, band, first, sums, layer.packs[pack_index(reference->ct)].as<const void>()), error)) {
    if (traced) trace::shape(key, layer, band, "reference_error", configs.size());
    return false;
  }
  const auto* trace_key = traced ? &key : nullptr;
  const auto restored = restore_shape(tuner, layer, index, s, configs, band, best, error, trace_key, reference);
  const bool ok = restored ? *restored
                           : measure_shapes(tuner, layer, sums, configs, reference, band, best, error, trace_key);
  if (traced) trace::shape(key, layer, band, !ok ? "error" : restored ? "cache" : "search", configs.size());
  if (!ok) return false;''')


def make_patch(source):
    header = (Path(__file__).parent / HEADER).read_text()
    fragments = []
    if (source / BACKEND / HEADER).exists():
        raise ValueError(f"en-tête privé déjà présent : {HEADER}")
    for name, digest in list(SOURCES.items()) + [(HEADER, None)]:
        loc = BACKEND / name
        before = (source / loc).read_bytes() if digest else b""
        if digest and hashlib.sha256(before).hexdigest() != digest:
            raise ValueError(f"octets source inattendus : {loc}")
        old = before.decode()
        new = changed(name, old) if digest else header
        fragments.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                              f"a/{loc}" if digest else "/dev/null", f"b/{loc}"))
    return "".join(fragments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        sys.stdout.write(make_patch(args.source))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
