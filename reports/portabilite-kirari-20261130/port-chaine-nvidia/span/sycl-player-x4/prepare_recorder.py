#!/usr/bin/env python3
"""Active uniquement shaderInt64 dans une copie privée du recorder Vulkan."""
import shutil
import sys
from pathlib import Path


repo, out = map(Path, sys.argv[1:])
include = out / "include/gpu/slang"
include.mkdir(parents=True)
source = repo / "src/gpu/slang"
for name in ("data.h", "plan.h", "network.h"):
    shutil.copyfile(source / name, include / name)
header = (source / "vulkan.h").read_text()
edits = {
    "  vkGetPhysicalDeviceFeatures2(physical, &features);\n":
        "  vkGetPhysicalDeviceFeatures2(physical, &features);\n"
        '  require(features.features.shaderInt64, "le rejeu clspv exige shaderInt64");\n',
    "  VkDeviceCreateInfo device_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};\n":
        "  VkPhysicalDeviceFeatures enabled{};\n"
        "  enabled.shaderInt64 = VK_TRUE;\n"
        "  VkDeviceCreateInfo device_ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};\n"
        "  device_ci.pEnabledFeatures = &enabled;\n",
}
for before, after in edits.items():
    if header.count(before) != 1:
        raise ValueError(f"ancre unique requise : {before!r}")
    header = header.replace(before, after)
(include / "vulkan.h").write_text(header)
