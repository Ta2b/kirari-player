#!/usr/bin/env python3
"""Relink après revue : API TrtEngine additive, tous dépendants réels recompilés."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import relink_candidate as base
import relink_nonconv as helper

base.OVERLAY=base.HERE/"candidate-full-f32-reviewed"
base.OUT=base.UP/"gmfss-full-f32-reviewed-relink"
base.CERT=base.OVERLAY/"src/gpu/cuda/backend/gmfss_split_bounds.h"

def main():
    assert not base.OUT.exists()
    base.OUT.mkdir()
    commands=base.command_map()
    objects=set()
    obj=""
    for row in base.ninja("deps").splitlines():
        if row and not row.startswith(" "):
            obj=row.split(":")[0]
        elif obj in commands and row.strip().endswith("/src/gpu/cuda/backend/trt_engine.h"):
            objects.add(obj)
    tasks=[(obj,str(Path(commands[obj]["file"]).relative_to(base.UP/"src")),commands[obj]) for obj in sorted(objects)]
    exemplar,_,c=next(t for t in tasks if t[1].endswith("/gmfss_fused_engine.cpp"))
    guard=exemplar.replace("gmfss_fused_engine.cpp","gmfss_split_guard.cpp")
    tasks.append((guard,"src/gpu/cuda/backend/gmfss_split_guard.cpp",c))
    assert len(tasks)==29,tasks
    replacements={}
    for name in ("gmfss-flow-product-relink","gmfss-nonconv-product-relink",
                 "gmfss-grid-ladder-product-relink","gmfss-grid-ladder-product-relink-v2",
                 "gmfss-full-f32-product-relink"):
        tree=base.UP/name
        replacements.update({str(p.relative_to(tree)):p for p in tree.rglob("*.o")})
    replacements[base.PREP]=base.UP/"gmfss-full-f32-product-relink"/base.PREP
    replacements[base.APP]=base.UP/"gmfss-flow-product-relink"/base.APP
    with ThreadPoolExecutor(max_workers=3) as pool:
        for obj in pool.map(lambda item:base.compile_one(*item),tasks):
            replacements[obj]=base.OUT/obj
    helper.link(base.MODULE,replacements,[base.OUT/guard])
    helper.link(base.PLAYER,replacements)
    app=base.OUT/base.PLAYER
    (app.parent/"kirari_backend_tensorrt.so").symlink_to(base.OUT/base.MODULE)
    (app.parent/"kirari_backend_vulkan.so").symlink_to(base.BUILD/"src/gpu/vulkan/backend/kirari_backend_vulkan.so")
    print("Relink full-f32 revue terminé",app,flush=True)

if __name__=="__main__": main()
