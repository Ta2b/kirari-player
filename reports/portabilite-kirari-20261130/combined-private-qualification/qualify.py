#!/usr/bin/env python3
"""CPU preparation, then separately reserved real Vulkan stage for private4+wide.

No cache from the old local-catalogue RIFE is copied. All strict plans cold
build on the combined archive/public compute catalogue. No product mutation.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
ROOT = REPORT.parents[1]
UP = ROOT / 'build/chantier-nvidia/upgrade-11.5-20261130'
DEST = UP / 'portable-combined-qualification-v1'
COMBINED = REPORT / 'combined-private-wide-tfix-v1/build-receipt.json'
TF = REPORT / 'slang-cubecl/tfix-glue'
CAT = TF / 'backend-public-catalog-v1'
RIFE = REPORT / 'rife-fused-diagnostic'
OLD = RIFE / 'wide-private'
BASE = UP / 'rc115-stack-only-candidate'
BUILD = UP / 'build'
MODELS = DEST / 'models'
FIXTURES = DEST / 'fixtures'
BIN = DEST / 'wide-stage-probe'
PRE = HERE / 'preflight-v1.json'
CASES = ('425-1080', '422lite-1080')
SCENES = ('stress1080', 'nia1080')
sys.path.insert(0, str(RIFE))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write('\n')


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def copy_checked(source, dest, digest):
    need(sha(source) == digest, f'source SHA: {source}')
    if not dest.exists():
        shutil.copyfile(source, dest)
    need(sha(dest) == digest, f'copie SHA: {dest}')


def identity():
    comp, tf = read(COMBINED), read(CAT / 'relink-receipt.json')
    need(comp['gpu'] is False and comp['abi'] == tf['abi'] == {'abi': 66, 'layout': 'b7be1118b57903de'}, 'identité ABI')
    compute = tf['outputs']['libkirari_vk_compute.a']
    need(sha(compute['path']) == compute['sha256'] == comp['private4_compute_archive_sha256'], 'catalogue compute')
    for k in ('archive', 'reader', 'module'):
        need(sha(comp[k]) == comp[k + '_sha256'], f'combined SHA {k}')
    need(comp['parent_sha256'] == tf['outputs']['kirari_backend_vulkan.so']['sha256'], 'parent public SHA')
    need(len(comp['private_rife_glue']) == 5 and set(comp['private_rife_glue_occurrences'].values()) == {1}, 'cinq blobs glue')
    need(tf['embedded_byte_exact'] == 104, 'catalogue parent exact 104 attendu')
    return comp, compute


def prepare_assets(comp):
    import numpy as np
    import mixed_wide_cpu as wide
    old = read(OLD / 'prepare-v1.json')
    nia = read(OLD / 'nia1080-fixture-v1.json')
    contracts = {}
    for case in CASES:
        row = old['contracts'][case]
        album = UP / 'rife-wide-reader-ab-v1' / case / 'mixed/profil/.cache/kirari/modeles'
        need(sha(row['manifest_source']) == row['manifest_sha256'], 'manifest motion source')
        model = Path(comp['reader']).parent / 'models/rife' / (row['model'] + '.onnx')
        need(sha(model) == row['whole']['sha256'], 'source stage différente')
        row['whole']['file'] = str(model)
        for p in row['pieces']:
            for name, digest in ((p['source_name'], p['source_sha256']), (p['run_name'], p['run_sha256'])):
                copy_checked(album / name, MODELS / name, digest)
        image_manifest = album / Path(row['manifest_source']).name.replace('-motion.rifefused', '-image.rifefused')
        h, reductions, entries = wide.manifest(image_manifest)
        need(h == (row['height'], row['width']) and list(reductions) == row['reduce'], 'manifest image shape')
        need(entries == [(p['source_name'], p['source_size'], p['source_sha256']) for p in row['pieces']], 'manifest image contenu non exact')
        copy_checked(image_manifest, MODELS / image_manifest.name, sha(image_manifest))
        row['image_manifest'] = {'name': image_manifest.name, 'sha256': sha(image_manifest)}
        contracts[case] = row
    stress = old['fixtures']['stress1080']
    need(sha(stress['source']) == stress['source_sha256'], 'stress archive source')
    v = np.fromfile(stress['source'], '<f4').reshape(11, 384, 640)
    rgb = np.tile(v[:6], (1, 3, 3))[:, :1080, :1920]
    padded = wide.padded_inputs(rgb[:3], rgb[3:6], 1088, 1920)
    stress['file'] = str(FIXTURES / 'stress1080.f16')
    padded.tofile(stress['file'])
    need(sha(stress['file']) == stress['sha256'], 'fixture stress SHA exact')
    del v, rgb, padded
    trip = read(wide.NIA / 'inputs.json')
    need(sha(wide.NIA / 'inputs.json') == nia['triplet_receipt_sha256'], 'triplet Nia receipt')
    frames = []
    for p in trip['frames']:
        path = wide.NIA / p['file']
        need(sha(path) == nia['frame_sha256'][p['file']] == p['sha256'], 'Nia frame SHA')
        frames.append(np.fromfile(path, '<f2').reshape(3, 1080, 1920))
    need([v['pts'] for v in trip['frames']] == [751, 792, 834], 'PTS Nia')
    nia['file'] = str(FIXTURES / 'nia1080.f16')
    wide.padded_inputs(frames[0], frames[2], 1088, 1920).tofile(nia['file'])
    need(sha(nia['file']) == nia['sha256'], 'fixture Nia SHA exact')
    return contracts, {'stress1080': stress, 'nia1080': nia}


def compile_probe(comp, compute, strict_abi=False):
    overlay = [OLD / 'engine-private/overlay/src', CAT / 'overlay/src',
               TF / 'backend-private-levels-v1/overlay/src', TF / 'backend-private-corrected-v1/overlay/src']
    d = DEST / 'compile'
    d.mkdir()
    source = (RIFE / 'stage_probe.inc').read_text()
    helper = source[source.index('namespace kirari::gpu::vk::test {'):source.index('TEST_CASE("Diagnostic étage')]
    inc = d / 'wide_helpers.inc'
    inc.write_text(source[:source.index('namespace kirari::gpu::vk {')] + helper + '} // namespace kirari::gpu::vk::test\n')
    probe = d / 'mixed_wide_probe.inc'
    source = (RIFE / 'mixed_wide_probe.inc').read_text()
    source = source.replace('/dev/shm/kirari-rife-wide-stage-v1', str(DEST)).replace('/dev/shm/kirari-rife-wide-cpu-v1', str(DEST))
    # Omit Lite 360: not a qualified shape in this experiment.
    source = '\n'.join(line for line in source.splitlines() if '[.rife_wide_lite360_stress]' not in line) + '\n'
    if strict_abi:
        # Fail before any creation if caller/helper disagree; the helper checks it again
        # after constructing the options passed to VulkanBackend::create.
        source = source.replace('auto backend=make_backend(root/contract/"cache",{.strict_precision=true,.rife_fused_for_tests=true});',
            'BackendOptions requested{.strict_precision=true,.rife_fused_for_tests=true};\n'
            '  REQUIRE(requested.strict_precision); REQUIRE(requested.rife_fused_for_tests); REQUIRE_FALSE(requested.tfix_private);\n'
            '  auto backend=make_backend(root/contract/"cache",requested);')
        need('BackendOptions requested' in source,'strict caller guard')
    probe.write_text(source)
    wrapper = d / 'wide.cpp'
    wrapper.write_text(f'#include "{BASE}/tests/unit/vk_backend/rife_fused_chain_test.cpp"\n#include "{inc}"\n#include "{probe}"\n')
    db = read(BUILD / 'compile_commands.json')
    objects, commands = {}, {}
    compile_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', TMPDIR=str(d))
    units = [('rife_fused_chain_test.cpp', wrapper)]
    if strict_abi:
        rig = (BASE/'tests/unit/vk_backend/backend_rig.cpp').read_text()
        anchor='  auto backend = kirari::test::with_validation([&](bool validation, kirari::test::ValidationSink sink) {'
        need(rig.count(anchor)==1,'backend rig guard anchor')
        rig=rig.replace(anchor,'  if (options.rife_fused_for_tests) {\n'
                    '    REQUIRE(options.strict_precision); REQUIRE_FALSE(options.tfix_private);\n'
                    '  }\n'+anchor)
        anchor='    return VulkanBackend::create(BackendInit{.cache_dir = cache_dir}, std::move(wanted));'
        need(rig.count(anchor)==1,'backend rig create anchor')
        rig=rig.replace(anchor,'    if (options.rife_fused_for_tests) {\n'
                    '      REQUIRE(wanted.strict_precision); REQUIRE(wanted.rife_fused_for_tests); REQUIRE_FALSE(wanted.tfix_private);\n'
                    '      std::fprintf(stderr,"COMBINED_RIFE_STRICT_OPTIONS: strict=1 rife=1 tfix=0\\n");\n'
                    '    }\n'+anchor)
        rig='#include <cstdio>\n'+rig; rigpath=d/'backend_rig.cpp';rigpath.write_text(rig)
        units.append(('backend_rig.cpp',rigpath))
    else: units.append(('rife_fused_test.cpp', BASE / 'tests/unit/vk_backend/rife_fused_test.cpp'))
    for name, src in units:
        spec = next(e for e in db if e['file'].endswith('/' + name) and '/vk_backend/' in e['file'])
        obj = d / (name + '.o')
        raw = shlex.split(spec['command'])
        args = [raw[0], *('-I' + str(p) for p in overlay), '-I' + str(d), '-I' + str(BASE / 'tests/unit/vk_backend')]
        i = 1
        while i < len(raw):
            a = raw[i]; i += 1
            if a == '-o':
                i += 1; continue
            if a == '-c' or a == spec['file']:
                continue
            if a.startswith('-DKIRARI_RIFE_MODEL_DIR='):
                a = '-DKIRARI_RIFE_MODEL_DIR="' + str(Path(comp['reader']).parent / 'models/rife') + '"'
            args.append(a.replace(str(UP / 'src/src'), str(BASE / 'src')).replace(str(UP / 'src/tests/support'), str(BASE / 'tests/support')))
        args += ['-O1', '-Werror', '-c', str(src), '-o', str(obj)]
        with (HERE / (name + '.compile.log')).open('x') as log:
            subprocess.run(args, cwd=spec['directory'], env=compile_env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
        commands[name] = args; objects[name] = obj
    line = subprocess.check_output(['ninja', '-C', str(BUILD), '-t', 'commands', 'kirari_vk_backend_tests'], text=True).splitlines()[-1]
    link = shlex.split(line)
    need(link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'], 'link command')
    link = link[2:-2]
    mapping = {'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/' + n + '.o': str(o) for n, o in objects.items()}
    mapping.update({'src/gpu/vulkan/backend/libkirari_vk_backend.a': comp['archive'], 'src/gpu/vulkan/compute/libkirari_vk_compute.a': compute['path']})
    need(all(link.count(a) == 1 for a in mapping), 'link archive closure')
    if strict_abi:
        # No unrelated stale test TUs sharing the private class layout. net_rig
        # supplies describe(); it does not include VulkanBackend or BackendOptions.
        keep = {'tests/unit/vk_backend/CMakeFiles/kirari_vk_backend_tests.dir/net_rig.cpp.o', *mapping}
        link = [a for a in link if not a.startswith('tests/unit/vk_backend/CMakeFiles/') or a in keep]
    link = [mapping.get(a, a) for a in link if not a.startswith('-Wl,--dependency-file=')]
    link[link.index('-o') + 1] = str(BIN)
    with (HERE / 'link.log').open('x') as log:
        subprocess.run(link, cwd=BUILD, env=compile_env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    commands['link'] = link
    return {'binary': str(BIN), 'sha256': sha(BIN), 'probe_sha256': sha(probe), 'commands': commands,
            'strict_abi_helper_recompiled': strict_abi,
            'helper_sha256':sha(d/'backend_rig.cpp') if strict_abi else None}


def prepare(resume=False):
    need(not PRE.exists() and shutil.disk_usage(UP).free > 2 * 1024**3, 'scratch existant/quota')
    comp, compute = identity()
    if resume:
        need(set(DEST.iterdir()) == {MODELS, FIXTURES} and not list(MODELS.iterdir()) and not list(FIXTURES.iterdir()), 'resume seulement après refus de visibilité avant préparation')
    else:
        need(not DEST.exists(), 'destination existe')
        DEST.mkdir(); MODELS.mkdir(); FIXTURES.mkdir()
    contracts, fixtures = prepare_assets(comp)
    oracle = {}
    for case in CASES:
        cache = DEST / case / 'cache/vulkan'; cache.mkdir(parents=True)
        need(not list(cache.iterdir()), 'cache doit être entièrement vierge, sans autotune')
        for scene in SCENES:
            (DEST / case / scene).mkdir()
            proof = OLD / f'oracle-{case}-{scene}-v1.json'
            need(read(proof)['admitted_55db'], 'ancien proxy CPU non qualifié')
            oracle[f'{case}/{scene}'] = sha(proof)
    compiled = compile_probe(comp, compute)
    dump(PRE, {'gpu': False, 'combined_sha256': sha(COMBINED), 'compute_sha256': compute['sha256'],
               'module_sha256': comp['module_sha256'], 'contracts': contracts, 'fixtures': fixtures,
               'prior_proxy_sha256': oracle, 'probe': compiled, 'cold_policy': 'empty cache; no old RIFE plans, no autotune seed'})
    print('CPU combined stage PASS', compiled['sha256'])


def inventory(cache):
    return {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns, 'inode': p.stat().st_ino}
            for p in sorted(cache.iterdir()) if p.is_file() and (p.suffix == '.ajpvk' or p.name == 'autotune.tsv')}


def check_stage(case, scene):
    from mixed_wide_compare import expected_keys
    prep = read(PRE); comp, compute = identity()
    need(sha(COMBINED) == prep['combined_sha256'] and sha(BIN) == prep['probe']['sha256'], 'stage changed')
    c, f = prep['contracts'][case], prep['fixtures'][scene]
    need(sha(c['whole']['file']) == c['whole']['sha256'] and sha(f['file']) == f['sha256'], 'source/fixture SHA')
    for p in c['pieces']:
        need(sha(MODELS / p['source_name']) == p['source_sha256'] and sha(MODELS / p['run_name']) == p['run_sha256'], 'derived SHA')
    m = c['image_manifest']; need(sha(MODELS / m['name']) == m['sha256'], 'manifest SHA')
    keys = expected_keys(c)
    cache = DEST / case / 'cache/vulkan'; inv = inventory(cache)
    name = f'{case}-{scene}'; path = HERE / (name + '.json')
    need(not path.exists() and not (HERE / (name + '.before.json')).exists() and not list((DEST / case / scene).iterdir()), 'pas de reroll')
    if scene == 'stress1080':
        need(not list(cache.iterdir()), 'froid: tout cache doit être vide')
    else:
        old = read(HERE / (case + '-stress1080.json'))
        need(old['status'] == 'completed' and old['cache_after'] == inv, 'stress non vert ou cache réécrit')
        need({n for n in inv if n.endswith('.ajpvk')} == keys, 'clés warm')
    return prep, c, f, cache, inv, keys


def compare_capture(c, f, dest, scene):
    import numpy as np
    import mixed_wide_cpu as w
    import stage_oracle as s
    import onnx
    h, width = c['height'], c['width']; top, ch, cw = f['crop']
    sizes = {'input.f16': 11*h*width*2, 'output.f16': 3*h*width*2, 'crop.f16': 3*ch*width*2, 'ring.rgba16': ch*width*4*2}
    need({p.name: p.stat().st_size for p in dest.iterdir()} == sizes, 'captures non conformes')
    raw_sha = {p.name: sha(p) for p in dest.iterdir()}; need(raw_sha['input.f16'] == f['sha256'], 'entrée GPU non exacte')
    data = np.fromfile(dest / 'input.f16', '<f2').astype(np.float32).reshape(11,h,width)
    raw = np.fromfile(dest / 'output.f16', '<u2').reshape(3,h,width)
    crop = np.fromfile(dest / 'crop.f16', '<u2').reshape(3,ch,width)
    need(np.array_equal(crop, raw[:,top:top+ch]), 'crop non exact')
    image = raw.view('<f2').astype(np.float32); cropped = crop.view('<f2').astype(np.float32)
    need(np.isfinite(image).all(), 'sortie non finie')
    ring = np.full((ch,width,4), 65535, dtype='<u2')
    ring[:,:,:3] = (np.clip(cropped,0.,1.).transpose(1,2,0)*np.float32(65535)+np.float32(.5)).astype('<u2')
    need(np.array_equal(ring, np.fromfile(dest/'ring.rgba16','<u2').reshape(ch,width,4)), 'ring non exact')
    whole = w.session(s.promote(onnx.load(c['whole']['file'])))
    ref = s.run(whole, data[None])[0]
    result = {'raw_sha256': raw_sha, 'crop_ring_byte_exact': True, 'output_to_whole': s.metric(image,ref), 'crop_to_whole': s.metric(cropped,ref[:,top:top+ch])}
    result['admitted_55db'] = all(x['finite'] and (x['rmse']==0 or x['db_unit'] is not None and x['db_unit']>=55.) for x in (result['output_to_whole'],result['crop_to_whole']))
    if scene == 'nia1080':
        need(sha(f['B_file']) == f['B_sha256'], 'B changé')
        b = np.fromfile(f['B_file'],'<f2').astype(np.float32).reshape(3,ch,width)
        result['diagnostic_vs_B'] = {'gpu': s.metric(cropped,b), 'whole': s.metric(ref[:,top:top+ch],b), 'scope': 'diagnostic only'}
    return result


def capture(case, scene):
    prep, c, f, cache, before, keys = check_stage(case, scene)
    name = f'{case}-{scene}'; log = HERE / (name + '.log')
    tag = '[.rife_wide_' + ('425' if case == CASES[0] else 'lite') + ('_stress]' if scene == SCENES[0] else '_nia]')
    cap = 600 if scene == SCENES[0] else 90
    with Path('/run/user/1000/kirari-banc-zml-1000.lock').open('rb') as a, (ROOT/'build/chantier-nvidia/rtx.lock').open('rb') as b:
        for lock in (a,b): fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Repeat gate under lock; artifact files/code immutable since CPU receipt.
        check_stage(case, scene)
        sys.path.insert(0,str(TF/'backend-private-corrected-v1'))
        import qualify_reader as q
        telemetry = HERE/(name+'-telemetry'); telemetry.mkdir()
        q.graphics_preflight(telemetry); q.snapshot(telemetry/'gpu-before.csv')
        dump(HERE/(name+'.before.json'), {'cache_before':before,'strict_keys':sorted(keys),'probe_sha256':prep['probe']['sha256'],'cap_s':cap})
        result = {'case': case, 'fixture': scene, 'phase': 'cold' if scene==SCENES[0] else 'warm'}
        try:
            env = {k:v for k,v in os.environ.items() if not k.startswith('KIRARI_AB_') and k not in ('LD_PRELOAD','LD_AUDIT')}
            env.update(VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json', TMPDIR=str(DEST))
            with log.open('x') as out:
                with subprocess.Popen([str(BIN),tag], env=env, stdout=out, stderr=subprocess.STDOUT) as proc:
                    deadline=time.monotonic()+cap
                    try:
                        while proc.poll() is None:
                            actual={p.name for p in cache.glob('*.ajpvk')}
                            need(actual<=keys,'clé strict inexacte détectée pendant cold build')
                            need(time.monotonic()<deadline,'cap stage GPU dépassé')
                            need(shutil.disk_usage(UP).free>2*1024**3,'réserve disque')
                            time.sleep(.5)
                        need(proc.returncode==0,f'exit stage {proc.returncode}')
                    finally:
                        if proc.poll() is None:proc.kill();proc.wait()
            text = log.read_text()
            m = re.search(r'All tests passed \((\d+) assertions in 1 test case\)',text)
            need(m and '734b8f770247bd1e82eb5a94bb031e31' in text and 'NVIDIA 620.70.06' in text, 'GPU terminal identité')
            if prep['probe'].get('strict_abi_helper_recompiled'):
                need('COMBINED_RIFE_STRICT_OPTIONS: strict=1 rife=1 tfix=0' in text,'startup options strict absentes')
            result['assertions'] = int(m[1]); current = inventory(cache); result['cache_after'] = current
            need({n for n in current if n.endswith('.ajpvk')} == keys, 'clés exactes')
            if scene == SCENES[1]: need(current == before, 'warm a réécrit le cache')
            result.update(compare_capture(c,f,DEST/case/scene,scene))
            result['status'] = 'completed' if result['admitted_55db'] else 'red-unchanged-gate'
        except Exception as err:
            result.update(status='stopped', reason=str(err))
        finally:
            q.snapshot(telemetry/'gpu-after.csv')
        if log.exists(): result['capture_log_sha256'] = sha(log)
        dump(HERE/(name+'.json'),result)
        print(json.dumps({k:result.get(k) for k in ('status','case','fixture','reason','admitted_55db','output_to_whole','crop_to_whole')}))
        return 0 if result['status']=='completed' else 3


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true'); p.add_argument('--case',choices=CASES); p.add_argument('--fixture',choices=SCENES)
    p.add_argument('--resume-empty-preparation',action='store_true')
    p.add_argument('--local-authorized',action='store_true')
    a = p.parse_args()
    if a.prepare:
        need(not a.local_authorized and not a.case and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'CPU-only preparation'); prepare(a.resume_empty_preparation)
    else:
        need(a.case and a.fixture,'case+fixture obligatoire')
        if a.local_authorized: sys.exit(capture(a.case,a.fixture))
        else: check_stage(a.case,a.fixture); print('CPU preflight PASS',a.case,a.fixture)
