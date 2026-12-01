#!/usr/bin/env python3
"""Relink local combo14, conservant le prepare/plan IFNet nonconv exactement."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import relink_candidate as base
import relink_nonconv as helper

FLOW = base.UP / "gmfss-flow-product-relink"
NONCONV = base.UP / "gmfss-nonconv-product-relink"
base.OVERLAY = base.HERE / "candidate-grid-fast"
base.OUT = base.UP / "gmfss-gridfast-product-relink"
base.CERT = base.OVERLAY / "src/gpu/cuda/backend/gmfss_split_bounds.h"


def main():
    assert not base.OUT.exists() and FLOW.is_dir() and NONCONV.is_dir()
    base.OUT.mkdir()
    commands = base.command_map()
    objects = set()
    obj = ""
    for row in base.ninja("deps").splitlines():
        if row and not row.startswith(" "):
            obj = row.split(":")[0]
        elif obj in commands and row.strip().endswith("/src/gpu/cuda/backend/gmfss_fused_engine.h"):
            objects.add(obj)
    tasks = [(k, str(Path(commands[k]["file"]).relative_to(base.UP / "src")), commands[k]) for k in sorted(objects)]
    exemplar, _, command = next(t for t in tasks if t[1].endswith("/gmfss_fused_engine.cpp"))
    guard = exemplar.replace("gmfss_fused_engine.cpp", "gmfss_split_guard.cpp")
    tasks.append((guard, "src/gpu/cuda/backend/gmfss_split_guard.cpp", command))
    assert len(tasks)==6, tasks
    replacements = {}
    for tree in (FLOW, NONCONV):
        replacements.update({str(p.relative_to(tree)): p for p in tree.rglob("*.o")})
    replacements[base.PREP] = NONCONV / base.PREP
    replacements[base.APP] = FLOW / base.APP
    with ThreadPoolExecutor(max_workers=3) as pool:
        for obj in pool.map(lambda item: base.compile_one(*item), tasks):
            replacements[obj]=base.OUT/obj
    helper.link(base.MODULE,replacements,[base.OUT/guard])
    helper.link(base.PLAYER,replacements)
    app=base.OUT/base.PLAYER
    (app.parent/"kirari_backend_tensorrt.so").symlink_to(base.OUT/base.MODULE)
    (app.parent/"kirari_backend_vulkan.so").symlink_to(base.BUILD/"src/gpu/vulkan/backend/kirari_backend_vulkan.so")
    print("Relink combo14 terminé",app,flush=True)

if __name__=="__main__":
    main()
