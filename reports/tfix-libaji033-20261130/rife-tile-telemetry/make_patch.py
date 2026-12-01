"""Produit sur stdout le patch de sonde privé, sans écrire dans les sources."""

import argparse
import difflib
import hashlib
from pathlib import Path
import sys


BACKEND = Path("src/gpu/cuda/backend")
HEADER = "rife_tile_trace.h"
PINS = {
    "rife_native_net.cu": "419b65a34d26597d3249dc81998ac52cbc8e71438ef8172a48e22337b8b3c06d",
    "tensorrt_rife_fused.cpp": "ddb2e6adc6a6a7439b78bfe0498530b15598dd1026752650975693b01664eace",
    # Contrats des mesures, des champs et de la borne de collecte ; ne sont pas modifiés.
    "rife_native_bench.cu": "af32ad2e2871b6d985cb8ef535a01487b3b6e2751ae32d8ae79c19ed7fccc0cf",
    "rife_native_layer.h": "9b75d29ca2a265133c22847a5dfd2853f9e4a6db062af2d4fb4396ef417b8570",
    "rife_native_plan.h": "7bc15608f7eba0ef723b97f717c2cfce18879efebf26ceccad7d16786f5ba107",
    "rife_native_pick.cu": "9c8e805b04e09a26447a3bde347d80c7850515cc0e5b4309894a56935f32f91c",
    "rife_native_mix.cpp": "2aef40fe091694f08cbaea72f2bc1eddac07bfaeecf0dc5f662671e39863fec3",
    "conv_stream.h": "793156c9ceb9267e92669d94e3c9dee3b00c351357929233d7d4d4352427a565",
    "CMakeLists.txt": "646bdad75cd1b26156baa0ac990c04c24482bc55b9bd1d809afe82a51955e32a",
}


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"ancre absente ou ambiguë : {before.splitlines()[0]}")
    return text.replace(before, after, 1)


def tune(text):
    text = replace(text, '#include "gpu/cuda/backend/rife_native_layer.h"',
                   '#include "gpu/cuda/backend/rife_native_layer.h"\n'
                   '#include "gpu/cuda/backend/rife_tile_trace.h"')
    text = replace(text, "namespace rn = rife_native;", "namespace rn = rife_native;\nnamespace trace = rife_tile_trace;")
    text = replace(text,
                   "  void try_resident(rn::Bench& bench, Layer& layer, const void* weights, float fastest, Config& best) const {",
                   "  void try_resident(rn::Bench& bench, Layer& layer, const void* weights, float fastest,\n"
                   "                    Config& best, trace::Layer& measured) const {")
    text = replace(text, "    const auto timed = bench.time(layer, weights, ignored);\n",
                   "    const auto timed = bench.time(layer, weights, ignored);\n"
                   "    if (timed)\n"
                   "      measured.scored(trace::config(resident), timed->ms, timed->differs, !timed->differs);\n"
                   "    else\n"
                   "      measured.timing_error(trace::config(resident));\n")
    text = replace(text, "    std::array<rn::Buffer, 3> packs;  // tuiles de 16, 32 et 64",
                   """    trace::Layer measured({at.piece, at.layer, static_cast<int>(layer.kind),
                           static_cast<int>(layer.sums), conv.cin, conv.cout, layer.cin, layer.cout,
                           layer.ih, layer.iw, layer.oh, layer.ow, layer.in_ld, layer.out_ld,
                           layer.phases, layer.residual, layer.activation});
    std::array<rn::Buffer, 3> packs;  // tuiles de 16, 32 et 64""")
    text = replace(text,
                   "      if (!timed) return false;\n      if (timed->differs && !simplest) {",
                   """      if (!timed) {
        measured.timing_error(trace::config(cfg));
        return false;
      }
      measured.scored(trace::config(cfg), timed->ms, timed->differs, !timed->differs || simplest);
      if (timed->differs && !simplest) {""")
    text = replace(text, "    try_resident(*at.bench, layer, packed(best.ct), fastest, best);",
                   "    try_resident(*at.bench, layer, packed(best.ct), fastest, best, measured);")
    return replace(text, "    return upload_weights(layer.w, dense, best.ct, error);",
                   "    const bool uploaded = upload_weights(layer.w, dense, best.ct, error);\n"
                   "    measured.picked(trace::config(best), uploaded);\n"
                   "    return uploaded;")


def load(text):
    text = replace(text, "#include <algorithm>\n#include <cstdint>",
                   "#include <NvInferRuntime.h>\n#include <NvInferVersion.h>\n#include <algorithm>\n"
                   "#include <array>\n#include <cstdint>\n#include <cstdlib>")
    text = replace(text, "#include <iterator>\n#include <system_error>",
                   "#include <iterator>\n#include <string_view>\n#include <system_error>")
    text = replace(text, '#include "gpu/cuda/backend/rife_fused_engine.h"',
                   '#include "gpu/cuda/backend/rife_fused_engine.h"\n'
                   '#include "gpu/cuda/backend/rife_tile_trace.h"')
    text = replace(text, """  const std::filesystem::path file = cache_dir_ / rife_verdict::file_name(verdict_identity(
                                                      properties_, driver_version_, artifact.cache_key));""",
                   """  const std::string identity = verdict_identity(properties_, driver_version_, artifact.cache_key);
  const std::filesystem::path file = cache_dir_ / rife_verdict::file_name(identity);""")
    return replace(text, "  auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);",
                   """  const char* const flag = std::getenv("KIRARI_AB_RIFE425_TRACE_TILES");  // env: banc
  constexpr std::array<int, kernels::kFusedMaxBlocks> scale425{8, 8, 4, 2, 1};
  const bool trace = flag != nullptr && std::string_view(flag) == "1" && manifest->height == 1088 &&
                     manifest->width == 1920 && manifest->plan.blocks == 5 &&
                     manifest->plan.reduce == scale425 && manifest->digests.size() == 6 &&
                     core::to_utf8(artifact.path.filename()).starts_with(
                         "rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-");
  rife_tile_trace::Trial tile_trace(trace, identity, properties_.multiProcessorCount, runtime_version_,
                                   trace ? getInferLibVersion() : 0, NV_TENSORRT_BUILD, manifest->width,
                                   manifest->height, manifest->digests);
  auto trial = engine.try_native(*pieces, arena(), kNativeMinDb);
  tile_trace.finish(trial.has_value());""")


def make_patch(source, data_header=None):
    directory = source / BACKEND
    if (directory / HEADER).exists():
        raise ValueError("le témoin contient déjà l'en-tête de la sonde")
    originals = {}
    for name, digest in PINS.items():
        content = (directory / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"octets source inattendus : {BACKEND / name}")
        originals[name] = content.decode("utf-8")
    updates = {name: edit(originals[name]) for name, edit in
               (("rife_native_net.cu", tune), ("tensorrt_rife_fused.cpp", load))}
    updates[HEADER] = Path(__file__).with_name("trace.h").read_text()
    if data_header is not None:
        from shortlist_overlay import apply

        updates = apply(updates, data_header)
    return "".join(
        "".join(difflib.unified_diff(
            originals.get(name, "").splitlines(keepends=True), after.splitlines(keepends=True),
            fromfile=f"a/{BACKEND / name}" if name in originals else "/dev/null",
            tofile=f"b/{BACKEND / name}",
        ))
        for name, after in updates.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        sys.stdout.write(make_patch(args.source))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
