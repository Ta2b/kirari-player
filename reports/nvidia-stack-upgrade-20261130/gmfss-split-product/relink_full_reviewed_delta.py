#!/usr/bin/env python3
"""Borne de lecture attestée : une TU modifiée, relink sans toucher au précédent."""
from pathlib import Path
import relink_full_reviewed
import relink_candidate as base
import relink_nonconv as helper

PRIOR=base.OUT
base.OVERLAY=base.HERE/"candidate-full-f32-reviewed-v2"
base.OUT=base.UP/"gmfss-full-f32-reviewed-relink-v2"

def main():
    assert not base.OUT.exists() and PRIOR.is_dir()
    base.OUT.mkdir()
    commands=base.command_map()
    rel="src/gpu/cuda/backend/trt_engine.cpp"
    obj,c=next((k,c) for k,c in commands.items() if c["file"].endswith("/"+rel))
    base.compile_one(obj,rel,c)
    replacements={}
    for tree in (base.UP/"gmfss-flow-product-relink",base.UP/"gmfss-nonconv-product-relink",
                 base.UP/"gmfss-full-f32-product-relink",PRIOR,base.OUT):
        replacements.update({str(p.relative_to(tree)):p for p in tree.rglob("*.o")})
    replacements[base.PREP]=base.UP/"gmfss-full-f32-product-relink"/base.PREP
    replacements[base.APP]=base.UP/"gmfss-flow-product-relink"/base.APP
    guard=next(path for obj,path in replacements.items() if obj.endswith("/gmfss_split_guard.cpp.o"))
    helper.link(base.MODULE,replacements,[guard])
    helper.link(base.PLAYER,replacements)
    app=base.OUT/base.PLAYER
    (app.parent/"kirari_backend_tensorrt.so").symlink_to(base.OUT/base.MODULE)
    (app.parent/"kirari_backend_vulkan.so").symlink_to(base.BUILD/"src/gpu/vulkan/backend/kirari_backend_vulkan.so")

if __name__=="__main__": main()
