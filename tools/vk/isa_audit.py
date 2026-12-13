#!/usr/bin/env python3
"""Résumé de l'audit du code machine Vulkan (tests/unit/vk_backend/net_isa_audit_test.cpp).

Le test compile, sans rien exécuter, chaque pipeline que la lecture créerait (« [.isa_audit] », lignes
« AUDIT| ») ou chaque candidat des grandes couches (« [.isa_audit_candidats] », lignes « CAND| »), et
imprime les statistiques du compilateur du pilote (VK_KHR_pipeline_executable_properties). Sur RADV, ce
sont celles d'ACO pour une carte AMD absente, par la cale drm-shim de Mesa (paquet mesa-drm-shim) :

  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libamdgpu_noop_drm_shim.so AMDGPU_GPU_ID=navi31 \\
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json KIRARI_AB_VK_PIPELINE_STATS=1 \\
  KIRARI_TEST_VULKAN_VALIDATION=off XDG_RUNTIME_DIR=/tmp \\
  kirari_vk_backend_tests "[.isa_audit]" > navi31.txt

AMDGPU_GPU_ID : navi21 et vangogh (RDNA 2), navi31 et navi33 (RDNA 3), gfx1150 (Mesa 25.2) ou strix1
(Mesa 26.3) pour RDNA 3.5, proche du gfx1152 de la Radeon 860M, gfx1201 (RDNA 4). L'appareil nul de
RADV_FORCE_FAMILY ne suffit pas : ses sémaphores temporels échouent (VK_ERROR_INVALID_EXTERNAL_HANDLE) et
VkContext ne se crée pas.

Intel : ANV sous libintel_noop_drm_shim.so (Mesa construit avec -Dtools=drm-shim,intel, absent du paquet
d'Ubuntu), INTEL_STUB_GPU_PLATFORM=tgl (Xe-LP), mtl (Xe-LPG), dg2 (Arc A), bmg ou lnl (Xe2), et
VK_ICD_FILENAMES vers son intel_icd. Ses statistiques sont celles de brw : Spills, Fills, Scratch Memory
Size, Max dispatch width (SIMD8, 16 ou 32).

Ce script relit ces sorties et liste : les pipelines qui débordent leurs registres ou prennent de la mémoire
scratch (un tableau indexé par une variable y suffit, voir net_conv_coopmat.glsl), puis ceux à quatre
vagues par SIMD ou moins, par nombre de groupes lancés. Avec --candidats, une couche (motif sur sa
signature) et tous ses candidats. Ce sont des chiffres de compilation : aucun ne dit qu'un choix est plus
rapide, seulement qu'un débordement ou une occupation basse le ralentira.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def stats_of(fields: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for kv in fields:
        if "=" in kv:
            key, value = kv.split("=", 1)
            out[key] = value
    return out


def number(stats: dict[str, str], key: str) -> int:
    try:
        return int(float(stats.get(key, "0")))
    except ValueError:
        return 0


def spilled(stats: dict[str, str]) -> int:
    """Registres débordés : VGPR et SGPR d'ACO, ou Spills de brw."""
    return number(stats, "Spilled VGPRs") + number(stats, "Spilled SGPRs") + number(stats, "Spills")


def scratch(stats: dict[str, str]) -> int:
    return number(stats, "Scratch size") + number(stats, "Scratch Memory Size")


def audit_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            if not line.startswith("AUDIT|"):
                continue
            parts = line.split("|")
            _, matrices, mode, net, _piece, shader, spec, sg, n, groups = parts[1:11]
            rows.append(
                {
                    "file": path.stem,
                    "matrices": matrices,
                    "mode": mode,
                    "net": net,
                    "shader": shader,
                    "spec": spec,
                    "sg": sg.removeprefix("sg="),
                    "n": int(n.removeprefix("n=")),
                    "groups": int(groups.removeprefix("groups=")),
                    "stats": stats_of(parts[11:]),
                }
            )
    return rows


def report_audit(rows: list[dict], waves_max: int, limit: int) -> int:
    print("== Débordements et mémoire scratch ==")
    seen = set()
    bad = 0
    for r in rows:
        st = r["stats"]
        if not (scratch(st) or spilled(st)):
            continue
        key = (r["file"], r["shader"], r["spec"], r["sg"])
        if key in seen:
            continue
        seen.add(key)
        bad += 1
        print(
            f"{r['file']:10} {r['matrices']:8} {r['mode']:7} {r['net']:24} {r['shader']:28} sg={r['sg']:3} "
            f"VGPR={number(st, 'VGPRs'):3} débordés={spilled(st):4} scratch={scratch(st):6} "
            f"vagues={number(st, 'Subgroups per SIMD')} SIMD={number(st, 'Max dispatch width')} n={r['n']} "
            f"{r['spec'][:90]}"
        )
    if not bad:
        print("aucun")
    print(f"\n== Occupation basse (au plus {waves_max} vagues par SIMD, AMD), par groupes lancés ==")
    low = [r for r in rows if "Subgroups per SIMD" in r["stats"] and number(r["stats"], "Subgroups per SIMD") <= waves_max]
    low.sort(key=lambda r: -r["groups"])
    seen = set()
    shown = 0
    for r in low:
        key = (r["file"], r["shader"], r["spec"], r["sg"])
        if key in seen:
            continue
        seen.add(key)
        st = r["stats"]
        print(
            f"{r['file']:10} {r['matrices']:8} {r['mode']:7} {r['net']:24} {r['shader']:28} sg={r['sg']:3} "
            f"VGPR={number(st, 'VGPRs'):3} LDS={number(st, 'LDS size'):6} "
            f"vagues={number(st, 'Subgroups per SIMD'):2} groupes={r['groups']:8} n={r['n']} {r['spec'][:80]}"
        )
        shown += 1
        if shown >= limit:
            break
    return 1 if bad else 0


def report_candidates(paths: list[Path], pattern: str) -> None:
    seen = set()
    for path in paths:
        for line in path.read_text(errors="replace").splitlines():
            if not line.startswith("CAND|"):
                continue
            f = line.split("|")
            if pattern not in f[3]:
                continue
            variant, precision, tuning, shader = f[4:8]
            key = (path.stem, variant, tuning, shader)
            if key in seen:
                continue
            seen.add(key)
            st = stats_of(f[8:])
            print(
                f"{path.stem:10} {variant:14} {precision} {tuning:26} {shader:30} g={st.get('groups', '?'):>7} "
                f"VGPR={number(st, 'VGPRs'):3} débordés={spilled(st):3} "
                f"scratch={scratch(st):6} LDS={number(st, 'LDS size'):6} SIMD={number(st, 'Max dispatch width'):2} "
                f"vagues={number(st, 'Subgroups per SIMD'):2} instr={number(st, 'Instructions'):5}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sorties", nargs="+", type=Path, help="sorties du test, une par appareil")
    parser.add_argument("--vagues", type=int, default=4, help="seuil de l'occupation basse")
    parser.add_argument("--max", type=int, default=40, help="lignes d'occupation basse au plus")
    parser.add_argument("--candidats", metavar="MOTIF", help="les candidats d'une couche ([.isa_audit_candidats])")
    args = parser.parse_args()
    if args.candidats:
        report_candidates(args.sorties, args.candidats)
        return 0
    return report_audit(audit_rows(args.sorties), args.vagues, args.max)


if __name__ == "__main__":
    sys.exit(main())
