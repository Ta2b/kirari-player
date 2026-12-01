#!/usr/bin/env python3
"""Relie une variante RIFE B2 Vulkan avec les 13 shaders SYCL, sans accès GPU."""
import argparse
import ctypes
import json
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace

from generate import generate, read, require, sha


HERE = Path(__file__).resolve().parent
REPLAY = HERE.parents[4] / "graph-recipe-probe/rife-replay"
ROOT = Path(subprocess.check_output(
    ["git", "-C", HERE, "rev-parse", "--show-toplevel"], text=True).strip())
BUILDS = ROOT / "build/chantier-nvidia"
EVIDENCE = BUILDS / "graph-recipe-probe"
UP = BUILDS / "upgrade-11.5-20261130"
BUILD = UP / "build"
RC_SOURCE = UP / "rc115-stack-only-candidate/src"
ORIGINAL = UP / "src/src"
B2_SHA = "9732b98f1683a7567e776cd4284ca663c0819850c1f0c5489c07537de2f71e1c"
B2_MIXED = REPLAY.parents[1] / "rife-fused-diagnostic/wide-private/motion-b2-private/engine-private"
ARTIFACTS = UP / "rife-motion-b2-reader-v1/profile/profil/.cache/kirari/engines/vulkan"


def replace(text, old, new):
    require(text.count(old) == 1, f"ancre incompatible : {old[:100]!r}")
    return text.replace(old, new)


def transform(source, name):
    if name == "net_engine.cpp":
        source = '#include "net_spirv.generated.h"\n' + source
        pivot = "    const std::span<const std::uint32_t> words = spirv::words(d.shader);"
        return replace(source, pivot, """    auto words = private_sycl::words(d.shader);
    if (words.empty()) words = spirv::words(d.shader);""")
    if name == "vulkan_backend.cpp":
        source = '#include "inject.h"\n' + source
        pivot = "  auto engine = net::NetEngine::create(*context_, *memory_, *pipelines_, std::move(data->graph),"
        return replace(source, pivot, """  const auto sycl = net::private_sycl::inject(data->model_id, data->model_sha256,
                                                artifact.path, *program);
  if (!sycl) return std::unexpected(sycl.error());
  if (*sycl) log(BackendLogLevel::Info, "RIFE SYCL privé : programme remplacé");
""" + pivot)
    if name == "rife_fused_engine.cpp":
        a, b = source.index("  const std::array buffers{input, x_last"), source.index("Done RifeFusedEngine::append_shift")
        original = source[a:b]
        revised = """  if (!motion || warp != kernels::RifeWarp::Bilinear)
    return refuse(RefusalCode::FeatureUnavailable, "RIFE SYCL privé : sortie mouvement bilinéaire requise");
  (void)input;
  const std::array buffers{x_last, y_last, first, mask};
  return grid_private_run(pipelines, recorder, "rife_motion_b2_finish", mixed_spirv::finish, {}, buffers,
                          detail::bytes_of(push),
                          {detail::groups_for(u32(width)), detail::groups_for(u32(height)), 1});
}

"""
        return replace(source, original, revised)
    pivot = "  features.features.shaderInt16 = flag(available.shader_int16);"
    return replace(source, pivot, pivot + """
  VkPhysicalDeviceVulkan11Features sycl11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  VkPhysicalDeviceFeatures2 sycl{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &sycl11};
  instance_fn_.vkGetPhysicalDeviceFeatures2(physical_device_, &sycl);
  if (!sycl.features.shaderInt64 || !sycl.features.shaderInt16 || !sycl11.variablePointersStorageBuffer ||
      !sycl11.variablePointers)
    return refuse(RefusalCode::FeatureUnavailable, "RIFE SYCL privé : capacités Vulkan absentes");
  features.features.shaderInt64 = VK_TRUE;
  v11.variablePointersStorageBuffer = VK_TRUE;
  v11.variablePointers = VK_TRUE;
""")


def execute(cmd, dest, timeout=100):
    cmd = list(map(str, cmd))
    with dest.open("w") as log:
        log.write(shlex.join(cmd) + "\n")
        log.flush()
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=BUILD, check=True, timeout=timeout)
    return cmd


def compile(original, source, obj, out, overlay):
    command = [word.replace(str(ORIGINAL), str(RC_SOURCE)) for word in original]
    index, = [i for i, word in enumerate(command) if word.endswith(".cpp") and i > 0 and command[i-1] == "-c"]
    command[index] = str(source)
    command[command.index("-o") + 1] = str(obj)
    command[1:1] = [f"-I{out}", f"-I{HERE}", f"-I{overlay}", "-Werror"]
    return execute(command, out / f"{obj.stem}.compile.log")


def abi(module):
    library = ctypes.CDLL(str(module))
    library.kirari_backend_abi.restype = ctypes.c_uint32
    library.kirari_backend_layout.restype = ctypes.c_uint64
    return [library.kirari_backend_abi(), f"{library.kirari_backend_layout():016x}"]


def preflight(args, out, database, overlay):
    path = HERE / "preflight.cpp"
    binary = out / "preflight"
    obj = out / "preflight.o"
    command, = [shlex.split(row["command"]) for row in database if row["file"].endswith("/onnx_info_main.cpp")]
    cxx = compile(command, path, obj, out, overlay)
    lines = subprocess.check_output(["ninja", "-C", BUILD, "-t", "commands", "kirari_onnx_info"],
                                    text=True).splitlines()
    link = shlex.split(lines[-1])
    require(link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"], "commande de lien non reconnue")
    link = [str(obj) if a.endswith("/onnx_info_main.cpp.o") else a for a in link[2:-2]]
    link[link.index("-o") + 1] = str(binary)
    link = execute(link, out / "preflight.link.log")
    inventory = read(REPLAY / "rife-425-replay-v1.json")
    artifacts = [ARTIFACTS / piece["artifact"] for piece in inventory["onnx_and_vulkan"].values()]
    run = execute([binary, *artifacts], out / "preflight.run.log")
    return {"compile": cxx, "link": link, "run": run, "receipt": (out / "preflight.run.log").read_text().splitlines()[-1]}


def build(args):
    out = args.out.resolve()
    out.mkdir()
    baseline_stamp = REPLAY / "private-build-v1.json"
    require(sha(baseline_stamp) == B2_SHA, "reçu du module B2 différent")
    receipt = read(baseline_stamp)
    control = REPLAY / "build-private/kirari_backend_vulkan.so"
    require(sha(control) == receipt["module_sha256"], "module B2 différent")
    shaders = generate(SimpleNamespace(out=out, contract=args.contract, convolution=args.convolution,
                                      reorder=args.reorder, glue=args.glue))
    database = read(BUILD / "compile_commands.json")
    b2_overlay = REPLAY / "build-private/overlay/src"
    controls = {
        "net_engine.cpp": b2_overlay / "gpu/vulkan/backend/net_engine.cpp",
        "rife_fused_engine.cpp": b2_overlay / "gpu/vulkan/backend/rife_fused_engine.cpp",
        "vulkan_backend.cpp": B2_MIXED / "overlay/src/gpu/vulkan/backend/vulkan_backend.cpp",
        "context_create.cpp": RC_SOURCE / "gpu/vulkan/compute/context_create.cpp",
    }
    commands = {}
    objects = {}
    for name, path in controls.items():
        command = receipt["commands"].get(name)
        if command is None:
            command, = [shlex.split(row["command"]) for row in database if Path(row["file"]).name == name]
        text = transform(path.read_text(), name)
        dest = out / name
        dest.write_text(text)
        obj = out / f"{name}.o"
        commands[name] = compile(command, dest, obj, out, b2_overlay)
        objects[name] = obj
    pre = preflight(args, out, database, b2_overlay)
    print(pre["receipt"], flush=True)
    link = receipt["commands"]["link"].copy()
    baseline_archive, = [Path(p) for p in link if p.endswith("libkirari_vk_backend.a")]
    require(sha(baseline_archive) == receipt["archive_sha256"], "archive B2 différente")
    entry, = [Path(p) for p in link if p.endswith("entry.cpp.o")]
    require(sha(entry) == receipt["objects"]["entry.cpp.o"], "entrée B2 différente")
    module = out / "kirari_backend_vulkan.so"
    link[link.index("-o") + 1] = str(module)
    position = link.index(str(baseline_archive))
    link_map = out / "module.map"
    link[position:position] = [*(str(obj) for obj in objects.values()), f"-Wl,-Map,{link_map}"]
    commands["link"] = execute(link, out / "module.link.log")
    map_digest = sha(link_map)
    mapping = link_map.read_text()
    require(all(f".a({name}.o)" not in mapping for name in objects),
            "un objet B2 remplacé a été extrait pendant le lien")
    link_map.unlink()
    require(abi(module) == abi(control), "interface du module modifiée")
    linked = module.read_bytes()
    require(all(Path(proof["path"]).read_bytes() in linked for proof in shaders.values()),
            "code shader incomplet dans le module")
    result = {"scope": "RIFE 4.25 B2 mouvement interne, 115 dispatchs, cinq liaisons, sans warp aval",
              "module": str(module), "module_sha256": sha(module), "control": str(control),
              "control_sha256": sha(control), "abi": abi(module), "commands": commands,
              "shaders": shaders, "preflight": pre, "link_map_sha256": map_digest,
              "gpu_executed": False, "limitations": "convolutions scalaires de référence"}
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Module privé : {module}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=EVIDENCE / "rife-syclomatic-module-v4")
    cli.add_argument("--contract", type=Path, default=EVIDENCE / "span-syclomatic-replay-v3/rife-contract-v2.json")
    cli.add_argument("--convolution", type=Path, default=EVIDENCE / "rife-syclomatic-convolution-v3")
    cli.add_argument("--reorder", type=Path, default=EVIDENCE / "rife-syclomatic-reorder-v1")
    cli.add_argument("--glue", type=Path, default=EVIDENCE / "rife-syclomatic-glue-v2")
    build(cli.parse_args())
