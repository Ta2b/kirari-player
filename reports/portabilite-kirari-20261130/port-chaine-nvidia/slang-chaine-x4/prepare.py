#!/usr/bin/env python3
"""Construit hors GPU le module Slang pour les sept artefacts du lecteur ×4."""

import argparse
import hashlib
import json
import re
import shlex
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "span/mlir-parity/player"))
import prepare_injection as player  # noqa: E402

ROOT = HERE.parents[3]
SRC = player.RC11
BUILD = player.BUILD
MOTION = json.loads(player.MOTION_RECEIPT.read_text())
CONTROL = Path(MOTION["module"]["file"])
MOTION_GPU = CONTROL.parent / "compile"
SLANGC = ROOT / "build/rd-slang/usr/bin/slangc"
REFERENCE = player.UP / "mlir-parity/player/reader-fixed-x4-pair-v2/prepared.json"
MATRIX = "net_conv_coopmat_f16"
NAME = "diag_slang_x4_"
MARKER = "SPAN et RIFE Slang ×4 : programme intégral actif"
REFUSAL = "SPAN et RIFE Slang ×4 : refus"
MATRIX_KEYS = ("TX TY TR LX LY LR CXP CYP CRP N CIN HIN WIN COUT HOUT WOUT KH KW SH SW DH DW "
               "PT PL GROUPS ACT ALPHA_BITS LO HI RESIDUAL TM WG SGS KC SPACE SPACE_CRD SHARED_B DIRECT HALO NTG").split()


def sha(path):
    return player.sha(path)


def fnv(blob):
    h = 0xCBF29CE484222325
    for byte in blob:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def collect(out):
    database = json.loads((BUILD / "compile_commands.json").read_text())
    obj = out / "dispatches.o"
    player.compile_obj(database, "onnx_info_main.cpp", HERE / "dispatches.cpp", obj, out / "inspect.compile.log")
    audit = out / "dispatches"
    args = [str(obj) if command.endswith("onnx_info_main.cpp.o") else command
            for command in player.definitions(player.ninja_link("kirari_onnx_info"))]
    player.call([*args, "-o", audit], out / "inspect.link.log")
    stage = json.loads(REFERENCE.read_text())
    control = stage["arms"]["control"]
    player.need(sha(CONTROL) == MOTION["module"]["sha256"] == control["module_sha256"], "témoin B2 différent")
    catalog, stock_hashes = {}, {}
    for key, info in control["cache_initial"].items():
        if not key.endswith(".ajpvk"):
            continue
        artifact = Path(control["cache"]) / key
        player.need(sha(artifact) == info["sha256"], f"cache modifié : {key}")
        rows = subprocess.check_output([audit, artifact], text=True, timeout=30).splitlines()
        model, model_sha = rows[0].split("\t")
        counters = Counter()
        dispatches = []
        for line in rows[1:]:
            tag, shader, *fields = line.split("\t")
            if tag == "hash":
                digest, = fields
                player.need(stock_hashes.setdefault(shader, digest) == digest, f"shader stock conflictuel : {shader}")
            else:
                player.need(tag == "dispatch", "sortie d'audit inconnue")
                node, bindings, push, subgroup, gx, gy, gz = map(int, fields[:-1])
                spec = tuple(map(int, filter(None, fields[-1].split(","))))
                dispatches.append(dict(shader=shader, node=node, bindings=bindings, push=push,
                                       subgroup=subgroup, grid=[gx, gy, gz], spec=spec))
                counters[shader] += 1
        catalog[key] = dict(path=str(artifact), sha256=info["sha256"], model=model, model_sha256=model_sha,
                            families=dict(counters), dispatches=dispatches)
    player.need(sorted(len(row["dispatches"]) for row in catalog.values()) == [4, 19, 19, 19, 23, 31, 36],
                "la fermeture des sept artefacts est différente")
    return catalog, stock_hashes


def assembly(path):
    return subprocess.check_output(["spirv-dis", path], text=True, timeout=15)


def reflect(asm):
    definitions = {ident: (op, args.split()) for ident, op, args in
                   re.findall(r"^\s*(%\S+) = Op(\w+) (.+)$", asm, flags=re.MULTILINE)}
    strides = dict(re.findall(r"OpDecorate (%\S+) ArrayStride (\d+)", asm))
    sets = dict(re.findall(r"OpDecorate (%\S+) DescriptorSet (\d+)", asm))
    offsets = {(ident, int(member)): int(offset) for ident, member, offset in
               re.findall(r"OpMemberDecorate (%\S+) (\d+) Offset (\d+)", asm)}

    def layout(ident):
        op, args = definitions[ident]
        if op == "TypePointer":
            return (args[0], layout(args[1]))
        if op == "TypeStruct":
            return (op, tuple((offsets[(ident, i)], layout(typ)) for i, typ in enumerate(args)))
        if op == "TypeRuntimeArray":
            return (op, int(strides[ident]), layout(args[0]))
        if op == "TypeArray":
            return (op, int(strides[ident]), layout(args[0]), int(definitions[args[1]][1][-1]))
        if op == "TypeVector":
            return (op, layout(args[0]), int(args[1]))
        if op == "TypeImage":
            return (op, layout(args[0]), tuple(args[1:]))
        return (op, tuple(args))

    storage = sorted((int(sets[ident]), int(slot), layout(definitions[ident][1][0])) for ident, slot in
                     re.findall(r"OpDecorate (%\S+) Binding (\d+)", asm))
    def fields(layout, base=0):
        op, *details = layout
        if op == "TypeStruct":
            return [field for offset, typ in details[0] for field in fields(typ, base + offset)]
        if op == "TypeArray":
            stride, typ, length = details
            return [field for i in range(length) for field in fields(typ, base + i * stride)]
        return [(base, layout)]

    push = [fields(layout(args[0])[1]) for op, args in definitions.values()
            if op == "Variable" and args[-1] == "PushConstant"]
    spec = sorted((int(slot), layout(definitions[ident][1][0]), definitions[ident][1][-1]) for ident, slot in
                  re.findall(r"OpDecorate (%\S+) SpecId (\d+)", asm))
    local = re.search(r"OpExecutionMode %\S+ LocalSize (\d+) (\d+) (\d+)", asm)
    workgroup = re.search(r"OpDecorate (%\S+) BuiltIn WorkgroupSize", asm)
    return dict(storage=storage, push=push, spec=spec, local=list(map(int, local.groups())) if local else None,
                workgroup_spec=bool(workgroup and definitions[workgroup[1]][0] == "SpecConstantComposite"))


def normalize_workgroup(raw, out):
    # Slang émet LocalSizeId. Le lecteur Vulkan 1.2 utilise la forme WorkgroupSize de GLSLang.
    text = assembly(raw)
    match = re.search(r"OpExecutionModeId (%\S+) LocalSizeId (%\S+) %int_1 %int_1", text)
    # La vue RGBA16 du ring est une image de couleur, comme dans le module de référence.
    image = "OpTypeImage %float 2D 2 0 0 2 Rgba16"
    normalize_image = image in text
    if normalize_image:
        text = player.substitute(text, image, "OpTypeImage %float 2D 0 0 0 2 Rgba16")
    if not match and not normalize_image:
        out.write_bytes(raw.read_bytes())
        return []
    if match:
        entry, spec = match.groups()
        player.need(len(re.findall(rf"{re.escape(spec)}(?=[\s=])", text)) == 3 and
                    f"OpDecorate {spec} SpecId 31" in text and "%v3uint = OpTypeVector %uint 3" in text and
                    "%uint_1 = OpConstant %uint 1" in text, "LocalSizeId Slang hors contrat")
        text = player.substitute(text, match.group(), f"OpExecutionMode {entry} LocalSize 1 1 1")
        text = player.substitute(text, f"OpDecorate {spec} SpecId 31", f"OpDecorate {spec} SpecId 31\n"
                                 "               OpDecorate %kirari_workgroup BuiltIn WorkgroupSize")
        text = player.substitute(text, f"{spec} = OpSpecConstant %int 0", f"{spec} = OpSpecConstant %uint 1\n"
                                 f"%kirari_workgroup = OpSpecConstantComposite %v3uint {spec} %uint_1 %uint_1")
    source = out.with_suffix(".spvasm")
    source.write_text(text)
    player.call(["spirv-as", "--target-env", "vulkan1.2", source, "-o", out], out.with_suffix(".assemble.log"))
    return ["WorkgroupSize"] if match else ["Rgba16 color depth"]


def compile_glsl(out, name, source, stock, defines=(), includes=()):
    raw = out / (name + ".raw.spv")
    candidate = out / (name + ".spv")
    program = source
    code = source.read_text()
    if "layout(push_constant)" in code:
        program = out / (name + ".std430.comp")
        program.write_text(code.replace("layout(push_constant)", "layout(push_constant, std430)"))
    cmd = [SLANGC, "-lang", "glsl", program, "-entry", "main", "-stage", "compute", "-target", "spirv", "-O3",
           *(("-D" + d) for d in defines)]
    for directory in (source.parent, *includes, BUILD / "src/kernels/glsl"):
        cmd += ["-I", directory]
    player.call([*cmd, "-o", raw], out / (name + ".compile.log"))
    player.need("Generator: Khronos Slang Compiler" in assembly(raw), f"code généré hors du frontend Slang : {name}")
    patched = normalize_workgroup(raw, candidate)
    player.call(["spirv-val", "--target-env", "vulkan1.2", candidate], out / (name + ".validate.log"))
    expected, actual = reflect(assembly(stock)), reflect(assembly(candidate))
    for field in expected:
        player.need(expected[field] == actual[field], f"réflexion différente pour {name} : {field}\n"
                    f"GLSL {expected[field]}\nSlang {actual[field]}")
    return dict(file=str(candidate), sha256=sha(candidate), source=str(source), source_sha256=sha(source),
                compiled_source_sha256=sha(program), explicit_push_std430=program != source,
                raw_sha256=sha(raw), stock_sha256=sha(stock), spirv_normalizations=patched, abi=actual)


def compile_matrix(out, catalog):
    dispatches = [d for stage in catalog.values() for d in stage["dispatches"] if d["shader"] == MATRIX]
    keys = sorted(set(d["spec"] for d in dispatches))
    result = {}
    for index, key in enumerate(keys):
        cfg = dict(zip(MATRIX_KEYS, key, strict=True))
        player.need(cfg["TX"] == cfg["TY"] == cfg["LX"] == cfg["N"] == cfg["GROUPS"] == 1 and
                    cfg["TR"] in (0, 1) and (cfg["RESIDUAL"] == 0 or cfg["TR"] == 1) and
                    cfg["SGS"] == 32 and cfg["NTG"] == 0 and cfg["ACT"] in (0, 1, 2, 5) and
                    all(d["bindings"] == 6 and d["push"] == 0 and d["grid"][2] == 1 and d["subgroup"] in (0, 32)
                        for d in dispatches if d["spec"] == key), f"matrice hors contrat : {cfg}")
        flags = {"HALO", "DIRECT", "SHARED_B", "SPACE_CRD"}
        defines = [f"-D{name}={str(bool(value)).lower() if name in flags else str(value) + 'u'}"
                   for name, value in cfg.items()]
        name = f"matrix_{index:02}"
        file = out / (name + ".spv")
        player.call([SLANGC, HERE / "matrix.slang", "-entry", "main", "-target", "spirv", "-O3", *defines,
                     "-o", file], out / (name + ".compile.log"))
        player.call(["spirv-val", "--target-env", "vulkan1.2", file], out / (name + ".validate.log"))
        code = assembly(file)
        abi = reflect(code)
        slots = {slot: layout for ds, slot, layout in abi["storage"] if ds == 0}
        player.need("Generator: Khronos Slang Compiler" in code and "OpCooperativeMatrixMulAddKHR" in code and
                    "OpTypeCooperativeMatrixKHR %half" in code and "OpTypeCooperativeMatrixKHR %float" in code and
                    abi["local"] == [cfg["WG"], 1, 1] and not abi["push"] and not abi["spec"] and
                    set(slots) == {0, 1, 2, 5} | ({4} if cfg["RESIDUAL"] else set()) and
                    all(layout == ("StorageBuffer", ("TypeStruct", ((0, ("TypeRuntimeArray", width,
                        ("TypeFloat", (str(width * 8),)))),))) for slot, layout in slots.items()
                        for width in [4 if slot == 2 else 2]), f"ABI coopmat invalide : {name}")
        result[name] = dict(file=str(file), sha256=sha(file), specialization=key, abi=abi)
    player.need(len(result) == 23 and len(dispatches) == 61, "fermeture matricielle différente")
    return result


def compile_catalog(out, catalog, expected):
    stock_dir = BUILD / "src/gpu/vulkan/backend/kirari_vk_backend_spirv"
    shaders = SRC / "gpu/vulkan/shaders"
    gfx = SRC / "kernels/glsl"
    generic = {}
    for name, digest in sorted(expected.items()):
        old = stock_dir / (name + ".spv")
        player.need(f"{fnv(old.read_bytes()):x}" == digest, f"SPIR-V stock étranger au cache : {name}")
        if name != MATRIX:
            fp16 = name.endswith("_f16")
            variant = shaders / (name.removesuffix("_f16") + ".comp")
            generic[name] = compile_glsl(out, name, variant, old, ("KIRARI_NET_F16",) if fp16 else ())
    glue = {}
    for name, digest in sorted(MOTION["shaders"].items()):
        old = MOTION_GPU / (name + ".spv")
        player.need(sha(old) == digest, f"SPIR-V B2 étranger au lecteur : {name}")
        source = MOTION_GPU / "glsl" / ("finish-inc" if name == "finish" else "") / (name + ".comp")
        glue[name] = compile_glsl(out, "glue_" + name, source, old, ("KIRARI_TENSOR_F16",), (gfx,))
    for kernel in ("warp_blend_ring_f16",):
        old = BUILD / "src/gpu/vulkan/compute/kirari_vk_compute_spirv" / (kernel + ".spv")
        glue[kernel] = compile_glsl(out, kernel, gfx / (kernel.removesuffix("_f16") + ".comp"), old,
                                    ("KIRARI_TENSOR_F16",))
    return generic, compile_matrix(out, catalog), glue


def words(name, path):
    source = Path(path).read_bytes()
    values = (f"0x{value:08x}u" for (value,) in struct.iter_unpack("<I", source))
    return f"inline constexpr std::uint32_t {name}[] = {{" + ",".join(values) + "};\n"


def build_module(out, catalog, generic, matrix, glue):
    raw = []
    routes = []
    for name, row in {**generic, **matrix}.items():
        raw.append(words(name, row["file"]))
        constants = "{}"
        if "specialization" in row:
            constants = name + "_spec"
            spec = ",".join(f"{word}u" for word in row["specialization"])
            raw.append(f"inline constexpr std::uint32_t {constants}[] = {{{spec}}};\n")
        stock = MATRIX if "specialization" in row else name
        routes.append(f'{{"{stock}", "{NAME}{name}", {name}, {constants}}},\n')
    raw.extend(["inline constexpr Shader kShaders[] = {\n", *routes, "};\n",
                "inline constexpr Stage kStages[] = {\n"])
    for file, row in catalog.items():
        raw.append(f'{{"{file}", "{row["sha256"]}", "{row["model_sha256"]}", {len(row["dispatches"])}u}},\n')
    (out / "graph_words.inc").write_text("".join([*raw, "};\n"]))

    mixed = (MOTION_GPU / "mixed_spirv.h").read_text()
    for name, row in glue.items():
        if name == "warp_blend_ring_f16":
            (out / "ring_words.inc").write_text(words("kSlangWarpBlendRing", row["file"]))
            continue
        needle, = re.findall(rf"^inline constexpr std::uint32_t {name}\[\]=[^\n]+\n", mixed, re.MULTILINE)
        mixed = player.substitute(mixed, needle, words(name, row["file"]))
    (out / "mixed_spirv.h").write_text(mixed)

    source = SRC / player.ENGINE
    player.need(sha(source) == player.ENGINE_SHA, "NetEngine stock différent")
    engine = player.substitute(source.read_text(), '#include "gpu/vulkan/backend/net_engine.h"\n',
                               '#include "gpu/vulkan/backend/net_engine.h"\n#include "route.h"\n')
    engine = player.substitute(engine, "    const std::span<const std::uint32_t> words = spirv::words(d.shader);\n",
                              "    const std::span<const std::uint32_t> words = d.shader.starts_with(\"" + NAME + "\")\n"
                              "        ? private_slang_x4::shader_words(d.shader) : spirv::words(d.shader);\n")
    (out / "net_engine.cpp").write_text(engine)

    source = SRC / "gpu/vulkan/compute/pipeline.cpp"
    pipeline = player.substitute(source.read_text(), '#include "gpu/vulkan/compute/pipeline.h"\n',
                                 '#include "gpu/vulkan/compute/pipeline.h"\n#include "ring_words.inc"\n')
    pipeline = player.substitute(pipeline, "  const std::span<const std::uint32_t> words = spirv.empty() ? spirv::words(shader) : spirv;\n",
                                 "  const std::span<const std::uint32_t> words = shader == \"warp_blend_ring_f16\"\n"
                                 "      ? std::span<const std::uint32_t>(kSlangWarpBlendRing)\n"
                                 "      : (spirv.empty() ? spirv::words(shader) : spirv);\n")
    (out / "pipeline.cpp").write_text(pipeline)

    motion_sources = {}
    for unit in ("vulkan_backend.cpp", "rife_fused_engine.cpp"):
        command = MOTION["commands"][unit]
        src_path, = [Path(p) for p in command if p.endswith("/" + unit)]
        player.need(sha(src_path) == MOTION["sources"][unit]["overlay_sha256"], f"source B2 différente : {unit}")
        data = src_path.read_text()
        if unit == "vulkan_backend.cpp":
            data = player.substitute(data, '#include "gpu/vulkan/backend/vulkan_backend.h"\n',
                                     '#include "gpu/vulkan/backend/vulkan_backend.h"\n'
                                     '#include "prepare/sha256.h"\n#include "route.h"\n')
            start = data.index('  // Mêmes graphe, choix, appareil et shaders, mais un abaissement qui a changé sans changer de\n')
            end = data.index('  net::NetEngineOptions engine_options{.profile_dispatches = options_.profile_dispatches};\n', start)
            data = data[:start] + f'''  const auto file = core::to_utf8(artifact.path.filename());
  const auto* stage = net::private_slang_x4::find_stage(file);
  const auto digest = prepare::sha256_file(artifact.path);
  if (!stage || !digest || *digest != stage->artifact_sha || program->dispatches != data->dispatches ||
      net::shader_hashes(program->dispatches) != data->shaders)
    return refuse_backend(RefusalCode::InputMismatch, "{REFUSAL} d'un artefact hors expérience");
  if (auto result = net::private_slang_x4::remap(*stage, data->model_sha256, *program); !result)
    return refuse_backend(RefusalCode::InputMismatch, std::format("{REFUSAL} : {{}}", result.error()));
''' + data[end:]
            data = player.substitute(data, '  if (!engine) return std::unexpected(engine.error());\n  return std::make_unique<VulkanEngine>(std::move(*engine));\n',
                                     '  if (!engine) return std::unexpected(engine.error());\n'
                                     f'  log(BackendLogLevel::Info, std::format("{MARKER} {{}}", file));\n'
                                     '  return std::make_unique<VulkanEngine>(std::move(*engine));\n')
        dest = out / unit
        dest.write_text(data)
        motion_sources[unit] = (src_path, dest)

    database = json.loads((BUILD / "compile_commands.json").read_text())
    objects = []
    for unit in ("net_engine.cpp", "pipeline.cpp", *motion_sources):
        obj = out / unit.replace(".cpp", ".o")
        log = out / (unit + ".compile.log")
        if unit in motion_sources:
            before, after = motion_sources[unit]
            args = player.definitions(MOTION["commands"][unit], source=str(before), obj=after)
            player.call([*args[:1], "-I" + str(HERE), "-I" + str(out), *args[1:], "-o", obj], log, 120)
        else:
            row, = [r for r in database if "/gpu/vulkan/" in r["file"] and Path(r["file"]).name == unit]
            args = player.definitions(shlex.split(row["command"]), source=row["file"], obj=out / unit)
            player.call([*args, "-I" + str(HERE), "-I" + str(out), "-Werror", "-o", obj], log, 120)
        objects.append(obj)

    args = player.definitions(MOTION["commands"]["link"])
    archive, = [Path(p) for p in args if p.endswith("libkirari_vk_backend.a")]
    entry, = [Path(p) for p in args if p.endswith("entry.cpp.o")]
    player.need(sha(archive) == MOTION["archive"]["private_sha256"] and
                sha(entry) == MOTION["objects"]["entry.cpp"]["sha256"], "objets témoins modifiés")
    link_map = out / "module.map"
    index = args.index(str(archive))
    args[index:index] = [*map(str, objects), "-Wl,-Map," + str(link_map)]
    module = out / "kirari_backend_vulkan.so"
    player.call([*args, "-o", module], out / "module.link.log", 120)
    for unit in ("net_engine.cpp", "pipeline.cpp", *motion_sources):
        player.need(not re.search(rf"\.a\({re.escape(unit)}\.o\)", link_map.read_text()),
                    f"objet stock extrait : {unit}")
    mapping = sha(link_map)
    link_map.unlink()
    abi = player.read_abi(module)
    player.need(abi == player.read_abi(CONTROL), "ABI du module modifiée")
    binary = module.read_bytes()
    player.need(all(Path(row["file"]).read_bytes() in binary for row in [*generic.values(), *matrix.values(), *glue.values()]),
                "un shader Slang manque au module")
    pre_obj = out / "preflight.o"
    row, = [r for r in database if Path(r["file"]).name == "onnx_info_main.cpp"]
    args = player.definitions(shlex.split(row["command"]), source=row["file"], obj=HERE / "preflight.cpp")
    player.call([*args, "-I" + str(HERE), "-I" + str(out), "-Werror", "-o", pre_obj],
                out / "preflight.compile.log", 120)
    pre = out / "preflight"
    args = [str(pre_obj) if command.endswith("onnx_info_main.cpp.o") else command
            for command in player.definitions(player.ninja_link("kirari_onnx_info"))]
    player.call([*args, "-o", pre], out / "preflight.link.log", 120)
    player.call([pre, *(row["path"] for row in catalog.values())], out / "preflight.log", 30)
    span, = [row for key, row in catalog.items() if key.startswith("2x_AnimeJaNai")]
    return dict(name="slang", module=str(module), module_sha256=sha(module), control_module_sha256=sha(CONTROL),
                span_artifact_sha256=span["sha256"], marker=MARKER, refusal_marker=REFUSAL, abi=abi,
                link_map_sha256=mapping, expected_loaded_files=sorted(catalog), matrix=61, graph=151,
                glue_modules=sorted(glue), preflight=(out / "preflight.log").read_text().splitlines()[-1],
                gpu_accessed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    catalog, expected = collect(out)
    (out / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    generic, matrix, glue = compile_catalog(out, catalog, expected)
    receipt = {"gpu_accessed": False, "control_module_sha256": sha(CONTROL), "slangc_sha256": sha(SLANGC),
               "generic": generic, "matrix": matrix, "glue": glue}
    (out / "compile.json").write_text(json.dumps(receipt, indent=2) + "\n")
    arm = build_module(out, catalog, generic, matrix, glue)
    (out / "arm.json").write_text(json.dumps(arm, indent=2) + "\n")
    print(json.dumps({"catalog": str(out / 'catalog.json'), "generic": len(generic), "matrix": len(matrix),
                      "glue": len(glue), "arm": str(out / 'arm.json'), "gpu_accessed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
