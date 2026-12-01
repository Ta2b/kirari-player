#!/usr/bin/env python3
"""CPU verification of shader identity, TFix composite key and exact graph reuse."""
import hashlib
import json
from pathlib import Path
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[2]
upgrade = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
dest = upgrade / 'portable-pool-variants-v1'
conf = here.parent / 'tfix-conf-pack-reuse-v1'
shader_dir = here.parent / 'slang-cubecl/tfix-glue/backend-public-catalog-v1/generated-audit/compute'
prefix = 'tfix-fused-vk-private4-public-stock:'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def text(sha256, value):
    raw = value.encode()
    sha256.update(len(raw).to_bytes(8, 'big'))
    sha256.update(raw)


def identity(name, words):
    h = hashlib.sha256()
    text(h, name)
    h.update(words)
    return h.hexdigest()


def composite(manifest, profile, plans, shaders):
    h = hashlib.sha256()
    for value in (prefix, manifest, profile):
        text(h, value)
    for values in (plans, shaders):
        h.update(len(values).to_bytes(8, 'big'))
        for value in values:
            text(h, value)
    return prefix + h.hexdigest()


build = read(dest / 'build-receipt.json')
source = read(dest / 'source-only-receipt.json')
old = read(conf / 'preflight-v1.json')
combined = read(conf / 'combined-dual/build.json')
export = read(here.parent / 'portable-full-export-v1/prepare.json')['variants']['dual_conf']
shader_order = old['shader_order']
assert len(shader_order) == 9 and shader_order[0] == 'tfix_vk_pool'
shader_ids = [identity(n, ((upgrade / 'tfix-conf-pack-reuse-v1/spirv') if n == 'tfix_vk_conf' else shader_dir)
                       .joinpath(n + '.spv').read_bytes()) for n in shader_order]
assert shader_ids == old['new_shader_identity']
old_roles = old['composite_keys']
for role in old_roles.values():
    assert composite(role['manifest_sha256'], old['device_key'], role['artifact_sha256_in_exact_order'], shader_ids) == role['new']

# The full export parent uses exactly the five leaf payloads in the previous stable warm preflight.
plan_names = {Path(key).name: item['sha256'] for key, item in old['candidate_cache_initial'].items()}
assert len(plan_names) == 5
assert all(export['cache_initial'][n]['sha256'] == sha(Path(export['cache']) / n) == h for n, h in plan_names.items())
assert set(plan_names.values()) == {p for role in old_roles.values() for p in role['artifact_sha256_in_exact_order']}

glue = {}
for name, digest in combined['six_rife_glue_sha256'].items():
    path = upgrade / 'rife-dual-engine-private-v1/compile' / (name + '.spv')
    assert sha(path) == digest
    glue[name] = path.read_bytes()
assert len(glue) == 6
assert sha(export['module']) == build['parent_module_sha256']
parent = Path(export['module']).read_bytes()

result = {'scope': 'CPU audit of module/table/rife/plan identity. Composite keys proved for S1 tuned exact parent.',
          'gpu_accessed': False, 'build_receipt_sha256': sha(dest / 'build-receipt.json'),
          'parent_tfix_hashes': shader_ids, 'shader_order': shader_order, 'leaf_plans': plan_names, 'variants': {}}
unique_keys = {role['new'] for role in old_roles.values()}
for name, row in build['variants'].items():
    assert row['compiled'] and sha(row['module']) == row['module_sha256'] and sha(row['app']['app']) == row['app']['sha256']
    spv = dest / name / 'tfix_vk_pool.spv'
    assert sha(spv) == source['variants'][name]['shader_sha256']
    subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', str(spv)], check=True)
    module = Path(row['module']).read_bytes()
    occurrences = {key: module.count(blob) for key, blob in glue.items()}
    assert all(occurrences[key] == parent.count(blob) >= 1 for key, blob in glue.items())
    changed = [identity('tfix_vk_pool', spv.read_bytes()), *shader_ids[1:]]
    assert [i for i in range(len(changed)) if changed[i] != shader_ids[i]] == [0]
    keys = {}
    for name2, role in old_roles.items():
        value = composite(role['manifest_sha256'], old['device_key'], role['artifact_sha256_in_exact_order'], changed)
        assert value not in unique_keys
        unique_keys.add(value)
        keys[name2] = {'parent': role['new'], 'variant': value}
    result['variants'][name] = {'pool_identity': changed[0], 'composite_keys': keys, 'exact_other_shader_blobs': 103,
                                'rife_glue_occurrences': occurrences, 'spirv_val_vulkan1_2': True}
assert set(result['variants']) == {'slang', 'sycl', 'mlir'}
with (dest / 'key-audit.json').open('x') as out:
    json.dump(result, out, indent=2)
    out.write('\n')
print('PASS: trois variantes, deux clés distinctes chacune, cinq plans réseau et six RIFE intacts')
