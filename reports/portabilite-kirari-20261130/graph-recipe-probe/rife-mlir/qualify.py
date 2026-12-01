#!/usr/bin/env python3
"""Compare les sorties capturées aux références RIFE 4.25 CPU et au garde 55 dB."""

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np

from build import need, sha
from build_probe import DIAG, REFERENCE, SCENES

sys.path.insert(0, str(DIAG))
import mixed_motion_cpu as cpu
import stage_oracle as oracle


def peak55(metric):
    return metric["finite"] and (metric["rmse"] == 0 or
                                 (metric["db_peak"] is not None and metric["db_peak"] >= 55))


def qualify(capture, scene, image_baseline):
    old = json.loads((REFERENCE / f"gpu-425-1080-{scene}-v1.json").read_text())
    wide = json.loads((DIAG / "wide-private/prepare-v1.json").read_text())
    contract = wide["contracts"]["425-1080"]
    whole = contract["whole"]
    need(sha(Path(whole["file"])) == whole["sha256"], "Empreinte de l'oracle ONNX complet")
    h, w, top, ch = 1088, 1920, 4, 1080
    shapes = {"input": (11, h, w), "flow": (4, h, w), "mask": (1, h, w), "tail-x": (4, h, w),
              "tail-y": (20, h // 2, w // 2), "warp1": (3, ch, w), "warp2": (3, 2 * ch, 2 * w)}
    sizes = {name + ".f16": int(np.prod(shape)) * 2 for name, shape in shapes.items()}
    sizes["ring1.rgba16"] = ch * w * 8
    need({p.name: p.stat().st_size for p in capture.iterdir()} == sizes, "Formes des huit captures")
    hashes = {name: sha(capture / name) for name in sizes}
    need(hashes["input.f16"] == old["raw_sha256"]["input.f16"], "Empreinte de la fixture capturée")

    def read(name):
        return np.fromfile(capture / (name + ".f16"), "<f2").astype(np.float32).reshape(shapes[name])

    data, flow, mask, tail_x, tail_y = (read(name) for name in ("input", "flow", "mask", "tail-x", "tail-y"))
    need(all(np.isfinite(v).all() for v in (data, flow, mask, tail_x, tail_y)) and
         mask.min() >= 0 and mask.max() <= 1, "Tenseurs finis et masque dans [0,1]")
    oracle.H, oracle.W = h, w
    oracle.GY, oracle.GX = np.mgrid[:h, :w].astype(np.float32)
    z = tail_y.reshape(5, 2, 2, h // 2, w // 2).transpose(0, 3, 1, 4, 2).reshape(5, h, w)
    q = oracle.rounder(True)
    teacher = {"flow": oracle.metric(flow, q(tail_x + z[:4])),
               "mask": oracle.metric(mask, q(1 / (1 + np.exp(-z[4:5]))))}
    del tail_x, tail_y, z
    gc.collect()

    ref, ref_flow, ref_mask, tensors = cpu.whole_outputs(contract, data)
    fields = cpu.field_metrics(flow, mask, ref_flow, ref_mask)
    normalized = cpu.normalized_image(data, flow, mask)
    rgb = {"whole": oracle.metric(normalized, ref),
           "crop": oracle.metric(normalized[:, top:top + ch], ref[:, top:top + ch])}
    image = None
    if image_baseline:
        previous = json.loads((DIAG / "wide-private" / f"gpu-425-1080-{scene}-v1.json").read_text())
        need(sha(image_baseline) == previous["raw_sha256"]["output.f16"], "Empreinte du témoin image seule")
        actual_image = np.fromfile(image_baseline, "<f2").astype(np.float32).reshape(3, h, w)
        image = oracle.metric(normalized, actual_image)
        del actual_image
    del normalized, ref
    gc.collect()

    consumers = {}
    ring_exact = False
    for scale in (1, 2):
        actual = read(f"warp{scale}")
        need(np.isfinite(actual).all(), f"Sortie physique {scale}× non finie")
        teacher_rgb = cpu.physical_warp(data, flow, mask, top, ch, w, scale, True)
        whole_rgb = cpu.physical_warp(data, ref_flow, ref_mask, top, ch, w, scale, False)
        consumers[str(scale)] = {"teacher_same_actual_fields": oracle.metric(actual, teacher_rgb),
                                 "vs_independent_whole_fields": oracle.metric(actual, whole_rgb)}
        if scale == 1:
            ring = np.full((ch, w, 4), 65535, dtype="<u2")
            rgb16 = np.clip(actual, 0, 1).transpose(1, 2, 0) * np.float32(65535) + np.float32(0.5)
            ring[:, :, :3] = rgb16.astype("<u2")
            ring_exact = bool(np.array_equal(ring, np.fromfile(capture / "ring1.rgba16", "<u2").reshape(ch, w, 4)))
        del actual, teacher_rgb, whole_rgb
        gc.collect()
    gate = (all(peak55(m) for m in teacher.values()) and fields["finite_and_mask_in_unit"] and ring_exact
            and all(cpu.psnr55(m) for m in rgb.values())
            and all(cpu.psnr55(m) for route in consumers.values() for m in route.values()))
    status = ("completed" if cpu.psnr55(image) else "red-unchanged-gate") if gate and image else (
        "image-baseline-pending" if gate else "red-unchanged-gate")
    return {"case": "425-1080", "scene": scene, "status": status, "raw_sha256": hashes,
            "whole": whole, "whole_tensors": tensors, "finish_teacher": teacher,
            "fields_vs_independent_whole": fields, "normalized_rgb_vs_whole": rgb,
            "normalized_rgb_vs_actual_image_route": image,
            "physical_consumers": consumers, "ring1_exact": ring_exact, "available_55db_gates": gate,
            "admitted_55db": status == "completed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("out", type=Path)
    parser.add_argument("--image-baseline", type=Path)
    args = parser.parse_args()
    result = qualify(args.capture, args.scene, args.image_baseline)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.scene} {result['status']}")
    return 0 if result["admitted_55db"] else 3


if __name__ == "__main__":
    sys.exit(main())
