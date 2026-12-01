"""Prépare le rejeu C1/C2 A partagé à partir de la sonde N16 témoin."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

old = Path(__file__).parent.parent / "span-native-coop"
sys.path.insert(0, str(old))
from prepare_replay import generate_header, sha, verify


def change(text, pairs):
    for before, after in pairs:
        if text.count(before) != 1:
            raise ValueError(f"Ancre du rejeu différente : {before}")
        text = text.replace(before, after)
    return text


def make_package(source, out, subgroups):
    manifest = verify(source)
    if "relu_selection" in manifest:
        raise ValueError("Le paquet source doit être le scalaire v2")
    variant = out / f"sg{subgroups}"
    shader = variant / "vertical-relu.spv"
    receipt = json.loads((variant / "static-ir.json").read_text())
    assert [receipt[key] for key in ("M", "N", "K", "subgroups_per_group")] == [16, 16, 16, subgroups]
    assert receipt["components"] == "f16/f16/f16/f16" and receipt["subgroup_must_be"] == 32
    manifest["relu_selection"] = {
        "backend": "VK_KHR_cooperative_matrix",
        "m_n_k": [16, 16, 16],
        "scope": "Subgroup",
        "subgroup_size": 32,
        "subgroups_per_group": subgroups,
        "local_size_xyz": [32 * subgroups, 1, 1],
        "a_b_c_result": ["FP16"] * 4,
        "saturating_accumulation": False,
        "shared_bytes": receipt["shared_bytes"],
        "scalar_manifest_sha256": sha(source / "manifest.json"),
        "scalar_relu_sha256": manifest["shaders"]["relu"],
    }
    manifest["shaders"]["relu"] = sha(shader)
    target = out / f"package-sg{subgroups}"
    if target.exists():
        assert verify(target) == manifest, target
        assert (target / "relu-tile.txt").read_text() == "16\n"
        assert (target / "relu-subgroups.txt").read_text() == f"{subgroups}\n"
        return
    with tempfile.TemporaryDirectory(dir=out) as directory:
        package = Path(directory) / "package"
        shutil.copytree(source, package)
        shutil.copyfile(shader, package / "shaders/relu.spv")
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (package / "relu-tile.txt").write_text("16\n")
        (package / "relu-subgroups.txt").write_text(f"{subgroups}\n")
        verify(package)
        package.rename(target)


def generate_replay(out):
    generate_header(old.parent / "span-native-graph" / "graph_recording.h", out)
    header = out / "graph_experimental.h"
    header.write_text(change(header.read_text(), [
        ("unsigned relu_n)", "unsigned relu_n, unsigned relu_subgroups)"),
        ("relu_n_(relu_n)", "relu_n_(relu_n * relu_subgroups)"),
    ]))
    source = change((old / "replay_vulkan.cpp").read_text(), [
        ("unsigned module_tile(const fs::path& package) {",
         "unsigned module_tile(const fs::path& package, unsigned& subgroups) {"),
        ("  const auto words = load<std::uint32_t>",
         """  const auto group_tag = package / "relu-subgroups.txt";
  if (fs::exists(group_tag)) {
    std::ifstream file(group_tag);
    require(static_cast<bool>(file >> subgroups) && tile == 16 && (subgroups == 2 || subgroups == 4),
            "nombre de sous-groupes incompatible avec la tuile");
    file >> std::ws;
    require(file.eof(), "données inattendues après le nombre de sous-groupes");
  }
  std::array<std::uint32_t, 3> local_size{};
  const auto words = load<std::uint32_t>"""),
        ("    if (op == op_capability", """    if (op == 16 && count == 6 && words[i + 2] == 17)
      local_size = {words[i + 3], words[i + 4], words[i + 5]};
    if (op == op_capability"""),
        ("  if (coop) {\n    for (auto& matrix", """  if (coop) {
    require(local_size == std::array<std::uint32_t, 3>{32u * subgroups, 1, 1},
            "taille locale SPIR-V différente de celle du paquet");
    for (auto& matrix"""),
        ("      if (option.NSize == 16 && caps.max_shared_memory >= 28672) n16 = true;",
         """      if (option.NSize == 16) {
        const auto limit = std::min(caps.max_workgroup_invocations,
                                    properties.properties.limits.maxComputeWorkGroupSize[0]);
        n16 = caps.max_shared_memory >= 28672;
        n16_sg2 = limit >= 64 && subgroup.maxComputeWorkgroupSubgroups >= 2 && caps.max_shared_memory >= 17408;
        n16_sg4 = limit >= 128 && subgroup.maxComputeWorkgroupSubgroups >= 4 && caps.max_shared_memory >= 25600;
      }"""),
        ("  bool n16 = false;", "  bool n16 = false;\n  bool n16_sg2 = false;\n  bool n16_sg4 = false;"),
        ("  unsigned samples = 0;", "  unsigned samples = 0;\n  unsigned subgroups = 1;"),
        ("tile = module_tile(package);", "tile = module_tile(package, subgroups);"),
        ('<< "relu_tile=" << tile <<', '<< "relu_tile=" << tile << " subgroups=" << subgroups <<'),
        ('<< " KHR_M16N16K16_FP16=" << shapes.n16 <<', '''<< " KHR_M16N16K16_FP16=" << shapes.n16
            << " N16_SG2=" << shapes.n16_sg2 << " N16_SG4=" << shapes.n16_sg4 <<'''),
        ("  require(tile == 0 || (tile == 8 ? shapes.n8 : shapes.n16),", """  const bool supported_n16 = subgroups == 4 ? shapes.n16_sg4 : subgroups == 2 ? shapes.n16_sg2 : shapes.n16;
  require(tile == 0 || (tile == 8 ? shapes.n8 : supported_n16),"""),
        ("*context, tile);", "*context, tile, subgroups);"),
    ])
    (out / "replay_experimental.cpp").write_text(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scalar_package", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate_replay(args.out)
    for subgroups in (2, 4):
        make_package(args.scalar_package, args.out, subgroups)


if __name__ == "__main__":
    main()
