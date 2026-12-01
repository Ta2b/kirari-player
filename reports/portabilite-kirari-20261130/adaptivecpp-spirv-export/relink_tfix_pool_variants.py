#!/usr/bin/env python3
"""Compile/link the three private TFix pool cells against the exact stage-clock parent."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[2]
upgrade = root / 'build/chantier-nvidia/upgrade-11.5-20261130'
build = upgrade / 'build'
rc11 = upgrade / 'rc115-stack-only-candidate'
dest = upgrade / 'portable-pool-variants-v1'
combined = here.parent / 'tfix-conf-pack-reuse-v1'
pub = here.parent / 'slang-cubecl/tfix-glue/backend-public-catalog-v1/generated-audit'
parent_export = here.parent / 'portable-full-export-v1/prepare.json'
parent_build = combined / 'combined-dual/build.json'
original_backend = upgrade / 'portable-combined-dual-conf-v1/libkirari_vk_backend.a'
original_compute = upgrade / 'tfix-conf-pack-reuse-v1/libkirari_vk_compute.a'
conf_spirv = original_compute.parent / 'spirv'
limit = 150 * 1024**2


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(argv, log, timeout=180):
    with log.open('x') as out:
        out.write(shlex.join(argv) + '\n')
        out.flush()
        subprocess.run(argv, cwd=build, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=timeout)
    return argv


def substitute(argv, src, dst):
    assert argv.count(str(src)) == 1, str(src)
    return [str(dst) if x == str(src) else x for x in argv]


def output(argv, path):
    return substitute(argv, argv[argv.index('-o') + 1], path)


def reflink(src, dst):
    subprocess.run(['cp', '--reflink=always', '--preserve=mode,timestamps', str(src), str(dst)], check=True)
    assert sha(src) == sha(dst)


def archive(original, target, obj):
    if not target.exists():
        reflink(original, target)
        subprocess.run(['ar', 'rcs', str(target), str(obj)], timeout=25, check=True)
    def members(path):
        return subprocess.check_output(['ar', 't', str(path)], text=True).splitlines()
    def digest(path, name):
        data = subprocess.check_output(['ar', 'p', str(path), name])
        return hashlib.sha256(data).hexdigest()
    names = members(original)
    assert names == members(target) and len(names) == len(set(names))
    changed = [name for name in names if digest(original, name) != digest(target, name)]
    assert changed == [obj.name] and digest(target, obj.name) == sha(obj), changed
    return {'path': str(target), 'sha256': sha(target), 'changed': changed, 'unchanged': len(names) - 1}


def abi(path):
    lib = ctypes.CDLL(str(path))
    lib.kirari_backend_abi.restype = ctypes.c_int
    lib.kirari_backend_layout.restype = ctypes.c_uint64
    symbols = subprocess.check_output(['nm', '-D', '--defined-only', str(path)], text=True).splitlines()
    return (lib.kirari_backend_abi(), lib.kirari_backend_layout(), sorted(line.split()[-1] for line in symbols))


def unique_replace(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new)


def sycl_app(stage, variant, parent):
    source = rc11 / 'src/app/play/placebo_open.cpp'
    source_copy = variant / source.name
    code = source.read_text()
    code = unique_replace(code, 'ComputeFeatures() { features.features.shaderInt16 = VK_TRUE; }',
                          '''ComputeFeatures() {
    features.features.shaderInt16 = VK_TRUE;
    features.features.shaderInt64 = VK_TRUE;
  }''')
    code = unique_replace(code, '''    return refuse(RefusalCode::DeviceMismatch, "pl_vulkan_create : aucun appareil ne convient");
  const pl_gpu gpu = impl->vk->gpu;''', '''    return refuse(RefusalCode::DeviceMismatch, "pl_vulkan_create : aucun appareil ne convient");
  if (impl->vk->features == nullptr || impl->vk->features->features.shaderInt64 != VK_TRUE)
    return refuse(RefusalCode::FeatureUnavailable, "banc pool SYCL : shaderInt64 absent du VkDevice adopté");
  impl->channel->info("banc pool SYCL : shaderInt64 actif sur le VkDevice adopté");
  const pl_gpu gpu = impl->vk->gpu;''')
    source_copy.write_text(code)
    row, = (r for r in read(build / 'compile_commands.json') if r['file'].endswith('/app/play/placebo_open.cpp'))
    argv = shlex.split(row['command'])
    argv = substitute(argv, row['file'], source_copy)
    argv = [arg.replace(str(upgrade / 'src'), str(rc11)) for arg in argv]
    argv.insert(1, '-I' + str(source.parent))
    obj = variant / 'placebo_open.cpp.o'
    argv = run(output(argv, obj) + ['-Werror'], variant / 'placebo.compile.log')
    app = stage / 'kirari'
    link = output(parent['app_link']['argv'], app)
    old_map, = (arg for arg in link if arg.startswith('-Wl,-Map,'))
    new_map = variant / 'app.map'
    link = substitute(link, old_map, '-Wl,-Map,' + str(new_map))
    old_app_arch, = (arg for arg in link if arg.endswith('libkirari_app_diagnostic.a'))
    index = link.index(old_app_arch)
    link.insert(index, str(obj))
    run(link, variant / 'app.link.log')
    # Override precedes the archive. GNU ld must not additionally extract the original TU.
    maps = new_map.read_text()
    assert str(obj) in maps and 'libkirari_app_diagnostic.a(placebo_open.cpp.o)' not in maps
    assert b'banc pool SYCL : shaderInt64 actif' in app.read_bytes()
    # The linker map is sizable and reproducible from its preserved command.
    map_digest = sha(new_map)
    new_map.unlink()
    return {'app': str(app), 'sha256': sha(app), 'source_sha256': sha(source_copy),
            'base_source_sha256': sha(source), 'object_sha256': sha(obj),
            'compile': argv, 'link': link, 'map_sha256': map_digest,
            'shader_int64_request_and_actual_check': True, 'old_member_not_extracted': True}


def main():
    assert shutil.disk_usage(dest).free > 1024**3 + limit
    source = read(dest / 'source-only-receipt.json')
    combined_manifest = read(parent_build)
    parent = read(parent_export)
    stack = parent['variants']['dual_conf']
    conf_build = read(combined / 'prepare-v1.json')
    old_module = Path(stack['module'])
    old_app = Path(stack['app'])
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert sha(old_module) == stack['module_sha256'] and sha(old_app) == stack['app_sha256']
    assert sha(original_backend) == source['parent_backend_sha256'] == combined_manifest['backend_archive_sha256']
    assert sha(original_compute) == source['parent_compute_sha256'] == combined_manifest['compute_archive_sha256']
    old_bytes = old_module.read_bytes()
    shaders = {}
    for key, digest in conf_build['unchanged_shader_blobs'].items():
        group, name = key.split('/')
        path = pub / group / (name + '.spv')
        assert sha(path) == digest and path.read_bytes() in old_bytes
        shaders[key] = path
    conf = conf_spirv / 'tfix_vk_conf.spv'
    assert sha(conf) == conf_build['candidate_shader']['sha256'] and conf.read_bytes() in old_bytes
    shaders['compute/tfix_vk_conf'] = conf
    assert len(shaders) == 104
    for glue in combined_manifest['six_rife_glue_sha256'].values():
        assert len(glue) == 64
    expected_abi = abi(old_module)
    receipt = {'scope': 'private CPU build of exact same complete chain, independent pool variants',
               'parent_export_receipt_sha256': sha(parent_export), 'source_receipt_sha256': sha(dest / 'source-only-receipt.json'),
               'parent_module_sha256': sha(old_module), 'parent_app_sha256': sha(old_app),
               'cap_bytes': limit, 'gpu_accessed': False, 'variants': {}}
    result_path = dest / 'build-receipt.json'
    if result_path.exists():
        previous = read(result_path)
        assert all(previous[key] == receipt[key] for key in receipt if key != 'variants')
        receipt['variants'] = previous['variants']
    for name, row in source['variants'].items():
        variant = dest / name
        stage = variant / 'bin'
        if name in receipt['variants']:
            cert = receipt['variants'][name]
            assert sha(Path(cert['module'])) == cert['module_sha256']
            assert sha(Path(cert['app']['app'])) == cert['app']['sha256']
            continue
        stage.mkdir(exist_ok=True)
        assert sha(variant / 'tfix_vk_pool.spv') == row['shader_sha256']
        assert sha(variant / 'tfix_fused_engine.cpp') == row['source_sha256']
        table = conf_spirv / 'kirari_vk_compute_spirv.cpp'
        assert sha(table) == source['table_sha256']
        # A quoted include searches its source directory first. Read the local table, then local pool,
        # existing guarded conf blob, then all unmodified catalogue headers in their original order.
        compile_table = substitute(conf_build['table_compile'], table, variant / table.name)
        compile_table.insert(1, '-I' + str(variant))
        compobj = variant / 'kirari_vk_compute_spirv.cpp.o'
        if not compobj.exists():
            run(output(compile_table, compobj), variant / 'table.compile.log')
        ca = variant / original_compute.name
        compute_proof = archive(original_compute, ca, compobj)
        ba = original_backend
        backend_proof = {'sha256': sha(ba), 'changed': []}
        if name != 'slang':
            engine = combined / 'overlay/src/gpu/vulkan/backend/tfix_fused_engine.cpp'
            compile_engine = substitute(conf_build['engine_compile'], engine, variant / engine.name)
            backobj = variant / 'tfix_fused_engine.cpp.o'
            if not backobj.exists():
                run(output(compile_engine, backobj), variant / 'engine.compile.log')
            ba = variant / original_backend.name
            backend_proof = archive(original_backend, ba, backobj)
        module = stage / old_module.name
        link = output(stack['link']['argv'], module)
        link = substitute(link, original_compute, ca)
        if ba != original_backend:
            link = substitute(link, original_backend, ba)
        module_map = variant / 'module.map'
        old_map, = (arg for arg in link if arg.startswith('-Wl,-Map,'))
        link = substitute(link, old_map, '-Wl,-Map,' + str(module_map))
        if not module.exists():
            run(link, variant / 'module.link.log')
        assert abi(module) == expected_abi
        if module_map.exists():
            assert 'vulkan_backend.cpp.o' in module_map.read_text()
            map_digest = sha(module_map)
            module_map.unlink()
        else:
            # Resume the already linked cell after a subsequent app source assertion.
            assert (variant / 'module.link.log').read_text().splitlines()[0] == shlex.join(link)
            map_digest = None
        new_bytes = module.read_bytes()
        old_pool = shaders['compute/tfix_vk_pool'].read_bytes()
        new_pool = (variant / 'tfix_vk_pool.spv').read_bytes()
        assert new_pool in new_bytes and old_pool not in new_bytes
        assert all(path.read_bytes() in new_bytes for key, path in shaders.items() if key != 'compute/tfix_vk_pool')
        # Module keeps all RIFE entries by reusing the exact engine TU and other 41/44 archive members.
        for asset in ('models', 'fonts', 'lib', 'luts', 'engines.lock', 'kirari.png'):
            installed = stage / asset
            if not installed.is_symlink():
                installed.symlink_to(old_app.parent / asset)
            assert installed.readlink() == old_app.parent / asset
        if name == 'sycl':
            app = sycl_app(stage, variant, parent)
        else:
            reflink(old_app, stage / old_app.name)
            app = {'app': str(stage / old_app.name), 'sha256': sha(old_app), 'shader_int64_request_and_actual_check': False}
        receipt['variants'][name] = {**row, 'compiled': True, 'module': str(module), 'module_sha256': sha(module),
                                     'module_link_map_sha256': map_digest, 'abi': expected_abi[:2],
                                     'backend_archive': backend_proof, 'compute_archive': compute_proof,
                                     'other_shader_blobs_exact': len(shaders)-1, 'app': app}
        # Count independent physical extents, since original app clones share extents on Btrfs.
        used = subprocess.check_output(['btrfs', 'filesystem', 'du', '-s', '--raw', str(dest)], text=True)
        receipt['disk_exclusive_bytes'] = int(used.splitlines()[-1].split()[1])
        assert receipt['disk_exclusive_bytes'] < limit
        result_path.write_text(json.dumps(receipt, indent=2) + '\n')
        print('CPU pool stage', name, sha(module), flush=True)


if __name__ == '__main__':
    main()
