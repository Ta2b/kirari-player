#!/usr/bin/env python3
"""Relink CPU nonconv-f32 à partir des objets exacts du relink flow-f32, sans retoucher la base."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import relink_candidate as base

FLOW_OUT = base.OUT
FLOW_SRC = base.OVERLAY
base.OVERLAY = base.HERE / "candidate-nonconv"
base.OUT = base.UP / "gmfss-nonconv-product-relink"
base.CERT = base.OVERLAY / "src/gpu/cuda/backend/gmfss_split_bounds.h"


def link(target, replacements, new=()):
    dest = base.OUT / target
    dest.parent.mkdir(parents=True, exist_ok=True)
    args = [str(replacements[a]) if a in replacements else a for a in base.linker(target)]
    if new:
        index = max(i for i, a in enumerate(args) if a.endswith(".o")) + 1
        args[index:index] = [str(p) for p in new]
    print("link", target, flush=True)
    subprocess.run(args, cwd=base.BUILD, check=True)
    if target.endswith(".a"):
        subprocess.run(["/usr/bin/ranlib", str(dest)], check=True)
    replacements[target] = dest


def main():
    assert not base.OUT.exists() and FLOW_OUT.is_dir()
    base.OUT.mkdir()
    commands = base.command_map()
    # Les headers modifiés sont gmfss_split115.h et gmfss_split_guard.h
    # (mêmes seuils, reçu positif chiffré). Le transformateur n'est consommé que par gmfss_fused.cpp.
    changed = {str(p.relative_to(base.OVERLAY)) for p in base.OVERLAY.rglob("*.cpp")
               if not (FLOW_SRC / p.relative_to(base.OVERLAY)).exists() or
               p.read_bytes() != (FLOW_SRC / p.relative_to(base.OVERLAY)).read_bytes()}
    includes = {str(p.relative_to(base.OVERLAY)) for p in base.OVERLAY.rglob("*.cpp")
                if b'prepare/gmfss_split115.h' in p.read_bytes() or
                b'gpu/cuda/backend/gmfss_split_guard.h' in p.read_bytes()}
    wanted = changed | includes
    replacements = {str(p.relative_to(FLOW_OUT)): p for p in FLOW_OUT.rglob("*.o")}
    replacements[base.APP] = FLOW_OUT / base.APP
    tasks = []
    for obj, c in commands.items():
        rel = str(Path(c["file"]).relative_to(base.UP / "src")) if Path(c["file"]).is_relative_to(base.UP / "src") else ""
        if rel in wanted:
            tasks.append((obj, rel, c))
    exemplar, _, command = next(t for t in tasks if t[1] == "src/prepare/gmfss_fused.cpp")
    precision = "src/prepare/gmfss_nonconv_precision.cpp"
    new_obj = exemplar.replace("gmfss_fused.cpp", "gmfss_nonconv_precision.cpp")
    tasks.append((new_obj, precision, command))
    exemplar, _, command = next(t for t in tasks if t[1] == "src/gpu/cuda/backend/gmfss_fused_engine.cpp")
    guard_source = "src/gpu/cuda/backend/gmfss_split_guard.cpp"
    guard_obj = exemplar.replace("gmfss_fused_engine.cpp", "gmfss_split_guard.cpp")
    tasks.append((guard_obj, guard_source, command))
    assert {t[1] for t in tasks} == wanted
    assert len(tasks) == 7, tasks
    with ThreadPoolExecutor(max_workers=2) as pool:
        for obj in pool.map(lambda item: base.compile_one(*item), tasks):
            replacements[obj] = base.OUT / obj
    link(base.PREP, replacements, [base.OUT / new_obj])
    guard = next(path for obj, path in replacements.items() if obj.endswith("/gmfss_split_guard.cpp.o"))
    link(base.MODULE, replacements, [guard])
    link(base.PLAYER, replacements)
    link(base.TEST, replacements)
    app = base.OUT / base.PLAYER
    (app.parent / "kirari_backend_tensorrt.so").symlink_to(base.OUT / base.MODULE)
    (app.parent / "kirari_backend_vulkan.so").symlink_to(base.BUILD / "src/gpu/vulkan/backend/kirari_backend_vulkan.so")
    print("Relink CPU nonconv terminé :", app, flush=True)


if __name__ == "__main__":
    main()
