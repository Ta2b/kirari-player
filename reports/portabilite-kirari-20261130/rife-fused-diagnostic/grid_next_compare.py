#!/usr/bin/env python3
"""Preflight and CPU-only assessment of one distinct RIFE grid + crop + ring case."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from grid_compare import HERE, dump_shapes, require, sha

BUILD = HERE / 'grid-next-build-v1.json'
ARCHIVE = Path('/tmp/kirari-vk-real-diagnosis')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument('--before', action='store_true')
    m.add_argument('--after', action='store_true')
    p.add_argument('--scene', required=True, choices=('anime', 'stress'))
    p.add_argument('--capture-log', type=Path)
    a = p.parse_args()
    h, w = (360 if a.scene == 'anime' else 384), 640
    build = json.loads(BUILD.read_text())
    scene = build['scenes'][a.scene]
    cache = Path(scene['cache'])
    dest = cache.parents[1]
    result_path = HERE / f'grid-next-{a.scene}-compare-v1.json'
    analysis = HERE / f'rife425-{a.scene}-stage-grid-next-v1.json'
    report = {'scope': 'one distinct scene, RIFE4.25 384x640, image/crop/ring; no full player presentation',
              'scene': a.scene, 'source_height': h, 'build_receipt_sha256': sha(BUILD),
              'cpu_analysis_only': True}
    require(not result_path.exists() and not analysis.exists(), 'reçu existant : aucun reroll')
    if a.after:
        require(a.capture_log and a.capture_log.is_file(), 'journal obligatoire')
        report['capture_log_sha256'] = sha(a.capture_log)
    try:
        require(sha(build['binary']) == build['binary_sha256'], 'binaire différent')
        calibration = json.loads((HERE/'grid-variant-build-v1.json').read_text())
        for name in ('glue', 'finish'):
            require(build['shader'][name]['spirv_sha256'] == calibration['shader'][name]['spirv_sha256'], 'SPIR-V changé')
        require({f.name:sha(f) for f in cache.glob('*.ajpvk')} == build['piece_artifact_sha256'], 'six caches modifiés')
        require(sha(cache/'autotune.tsv') == scene['autotune_sha256'] == build['autotune_sha256'], 'autotune modifié')
        require(build['piece_artifact_sha256'] == calibration['piece_artifact_sha256'], 'pièces différentes de calibration')
        report['same_calibration_shaders_pieces_autotune'] = True
        for name, digest in scene['sources'].items():
            require(sha(ARCHIVE/name) == digest, f'archive scène changée : {name}')
        prior = json.loads((HERE/'rife425-calibration-stage-gpu.json').read_text())
        for path, digest in prior['source_sha256'].items():
            require(sha(path) == digest, f'oracle historique changé : {path}')
        report['archived_sources_sha256'] = scene['sources']
        input_path = ARCHIVE / ('rife_v4.25-anime-input.f32' if a.scene == 'anime' else 'rife_v4.25-stress-public-input.f32')
        expected_input = np.fromfile(input_path, '<f4')
        require(expected_input.size == 11*384*w and np.isfinite(expected_input).all(), 'archive entrée invalide')
        require(np.array_equal(expected_input, expected_input.astype('<f2').astype('<f4')), 'archive pas exactement half')
        if a.before:
            require(not list(dest.glob('*.f16')) and not (dest/'ring.rgba16').exists(), 'capture déjà effectuée')
            print(json.dumps({'preflight':'PASS', 'scene':a.scene, 'binary_sha256':build['binary_sha256'],
                              'cache_artifacts':6, 'duration_bound_s':90, 'gpu_accessed':False}))
            return 0
        log = a.capture_log.read_text(errors='strict')
        assertions = re.search(r'All tests passed \((\d+) assertions in 1 test case\)', log)
        require(assertions and int(assertions[1])>=160 and '734b8f770247bd1e82eb5a94bb031e31' in log
                and 'NVIDIA 620.70.06' in log, 'journal GPU non terminal ou matériel différent')
        report['assertions'] = int(assertions[1])
        dims = dump_shapes() | {'crop':3*h*w*2}
        require({f.stem:f.stat().st_size for f in dest.glob('*.f16')} == dims, '17 dumps f16 incomplets')
        ring = dest/'ring.rgba16'
        require(ring.stat().st_size == h*w*4*2, 'taille RGBA16 incorrecte')
        report['capture_sha256'] = {f.name:sha(f) for f in [*(dest.glob('*.f16')), ring]}
        hashes = report['capture_sha256']
        require(hashes['input.f16']==hashes['input-legacy.f16']==hashes['input-after.f16']
                and hashes['output.f16']==hashes['output-legacy.f16'], 'readbacks non identiques')
        require((dest/'input.f16').read_bytes() == expected_input.astype('<f2').tobytes(), 'entrée non identique aux octets archive')
        report['input_readbacks_byte_identical'] = True
        top = ((384-h)//2)&~1
        padded = np.fromfile(dest/'output.f16','<u2').reshape(3,384,w)
        crop = np.fromfile(dest/'crop.f16','<u2').reshape(3,h,w)
        require(np.array_equal(crop,padded[:,top:top+h]), 'crop non identique à sortie moteur')
        values = crop.view('<f2').astype(np.float32)
        require(np.isfinite(values).all(), 'crop non fini')
        expected_ring = np.full((h,w,4),65535,dtype='<u2')
        expected_ring[:,:,:3] = (np.clip(values,0.,1.).transpose(1,2,0)*np.float32(65535.)+np.float32(.5)).astype('<u2')
        require(np.array_equal(np.fromfile(ring,'<u2').reshape(h,w,4), expected_ring), 'ring différent de la référence unorm16')
        report['crop_and_rgba16_ring_byte_exact'] = True
        cmd = [sys.executable,'-B',str(HERE/'stage_oracle.py'),'--scene',a.scene,'--gpu-dump',str(dest),
               '--gpu-grid','normalized','--crop-height',str(h),'--out',str(analysis)]
        subprocess.run(cmd,check=True,timeout=180)
        report['analysis_sha256'] = sha(analysis)
        stages = json.loads(analysis.read_text())['gpu_stages']
        require(stages['geometry']=='normalized' and stages['input_to_archive']['max_abs']==0, 'contrat oracle différent')
        report['output_to_whole'] = stages['output_to_whole']
        report['crop_to_whole'] = stages['crop_to_whole']
        report['finish_teacher'] = stages['finish_teacher']
        report['historical_signature'] = stages['signature']
        report['blocks'] = stages['blocks']
        report['admitted_55db'] = all(m['finite'] and (m['rmse']==0 or (m['db_unit'] is not None and m['db_unit']>=55.))
                                         for m in (stages['output_to_whole'], stages['crop_to_whole']))
        report['status'] = 'completed' if report['admitted_55db'] else 'red-unchanged-gate'
    except Exception as err:
        if not a.after:
            raise
        report.update(status='stopped',reason=str(err))
    if a.after:
        result_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:report.get(k) for k in ('status','scene','reason','admitted_55db','crop_and_rgba16_ring_byte_exact','output_to_whole','crop_to_whole')}))
        return 0 if report['status']=='completed' else 3


if __name__=='__main__':
    sys.exit(main())
