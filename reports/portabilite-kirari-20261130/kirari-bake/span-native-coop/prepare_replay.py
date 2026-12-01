#!/usr/bin/env python3
"""Crée des copies vérifiées du paquet scalaire et adapte le rejeu privé."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def verify(package):
    manifest = json.loads((package / "manifest.json").read_text())
    assert manifest["input_capture_layout"] == "NCHW FP32 [1,3,1080,1920]"
    for name, digest in manifest["shaders"].items():
        assert sha(package / "shaders" / f"{name}.spv") == digest, name
    assert {path.name for path in (package / "weights").iterdir()} == set(manifest["weights"])
    for name, digest in manifest["weights"].items():
        assert sha(package / "weights" / name) == digest, name
    for name, profile in manifest["profiles"].items():
        assert sha(package / name / "graph.txt") == profile["plan_sha256"], name
        assert sha(package / name / "input.f16") == profile["input_sha256"], name
    return manifest


def make_package(source, out, n):
    manifest = verify(source)
    assert "relu_selection" not in manifest
    module = out / f"n{n}" / "vertical-relu.spv"
    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", module], check=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        assembly = Path(temp) / "relu.spvasm"
        subprocess.run(["spirv-dis", "--raw-id", module, "-o", assembly], check=True)
        receipt = json.loads(subprocess.check_output(
            ["python3", Path(__file__).with_name("check_asm.py"), assembly, str(n)]))
        assert [receipt[key] for key in ("M", "N", "K")] == [16, n, 16]
        assert receipt["components"] == "f16/f16/f16/f16"
        assert receipt["subgroup_must_be"] == 32
        package = Path(temp) / "package"
        shutil.copytree(source, package)
        shutil.copyfile(module, package / "shaders" / "relu.spv")
        manifest["relu_selection"] = {
            "backend": "VK_KHR_cooperative_matrix",
            "m_n_k": [16, n, 16],
            "scope": "Subgroup",
            "subgroup_size": 32,
            "a_b_c_result": ["FP16"] * 4,
            "saturating_accumulation": False,
            "shared_bytes": receipt["shared_bytes"],
            "scalar_manifest_sha256": sha(source / "manifest.json"),
            "scalar_relu_sha256": manifest["shaders"]["relu"],
        }
        manifest["shaders"]["relu"] = sha(module)
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (package / "relu-tile.txt").write_text(f"{n}\n")
        verify(package)
        target = out / f"package-n{n}"
        if target.exists():
            assert verify(target) == manifest, target
            assert (target / "relu-tile.txt").read_text() == f"{n}\n", target
        else:
            package.rename(target)
    print(f"{target} relu_sha256={manifest['shaders']['relu']}")


def generate_header(source, out):
    original = source.read_text()
    replacements = (
        ("const Plan& plan, vk::VkContext& context)\n", "const Plan& plan, vk::VkContext& context, unsigned relu_n)\n"),
        ("context_(context),\n", "context_(context),\n        relu_n_(relu_n),\n"),
        (".push_bytes = bytes, .spirv = code_[i]", ".push_bytes = bytes, .spirv = code_[i],\n           .subgroup_size = i == 1 && relu_n_ ? 32u : 0u"),
        ("vk::BufferView input, vk::BufferView output) {\n    auto recorder",
         "vk::BufferView input, vk::BufferView output, const auto& timestamp) {\n    auto recorder"),
        ("    for (const auto& call : plan_.calls) record_call", "    checked(recorder.commands([&](VkCommandBuffer cmd) { timestamp.begin(cmd); }));\n    for (const auto& call : plan_.calls) record_call"),
        ("    auto commands = checked(recorder.finish());", "    checked(recorder.commands([&](VkCommandBuffer cmd) { timestamp.end(cmd); }));\n    auto commands = checked(recorder.finish());"),
        ("commands->barriers() + 1 == commands->dispatches()", "commands->barriers() == commands->dispatches() + 1"),
        ("const fs::path& output) {\n    const auto pixels", "const fs::path& output, const auto& timestamp, unsigned warmup, unsigned samples) {\n    const auto pixels"),
        ("auto commands = record(in.view(), out.view());\n    checked(context_.submit(*commands, {}, {}));\n    checked(context_.wait_on_host(commands->last_run(), std::chrono::seconds(25)));",
         "auto commands = record(in.view(), out.view(), timestamp);\n    for (unsigned i = 0; i < warmup + samples; ++i) {\n"
         "      checked(context_.submit(*commands, {}, {}));\n"
         "      checked(context_.wait_on_host(commands->last_run(), std::chrono::seconds(25)));\n"
         "      if (i >= warmup) std::cout << \"gpu_ms[\" << i - warmup << \"]=\" << timestamp.milliseconds() << '\\n';\n"
         "    }"),
        ("{plan_.width, pair_y, 1}));\n        break;\n      }\n      case Op::Gate:",
         "{relu_n_ ? (plan_.width + 15) / 16 : plan_.width, pair_y, relu_n_ ? 64 / relu_n_ : 1}));\n        break;\n      }\n      case Op::Gate:"),
        ("vk::VkContext& context_;", "vk::VkContext& context_;\n  unsigned relu_n_;"),
    )
    header = original
    for before, after in replacements:
        assert header.count(before) == 1, before
        header = header.replace(before, after)
    (out / "graph_experimental.h").write_text(f"// Dérivé de graph_recording.h SHA256 {sha(source)}\n" + header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scalar_package", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    generate_header(Path(__file__).parent.parent / "span-native-graph" / "graph_recording.h", args.out)
    for tile in (8, 16):
        make_package(args.scalar_package, args.out, tile)
