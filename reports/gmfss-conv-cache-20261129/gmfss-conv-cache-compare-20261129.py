"""Différence YUV 10 bits décodée, à PTS identiques, sans conserver le brut volumineux."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path('/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/gmfss-conv-cache-export-20261129')
work = Path('/tmp/kirari-gmfss-conv-cache-export-20261129')
a, b = sys.argv[1:3]
probe_a, probe_b = (json.loads((work / m / 'probe.json').read_text()) for m in (a, b))
assert probe_a['frames'] == probe_b['frames']
assert len(probe_a['frames']) == 47
for probe in (probe_a, probe_b):
    stream = probe['streams'][0]
    assert (stream['codec_name'], stream['width'], stream['height'], stream['pix_fmt']) == ('ffv1', 3840, 2160, 'yuv420p10le')
size = 3840 * 2160 * 3
process = [subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(root / f'{m}.mkv'),
                             '-map', '0:v:0', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', '-'],
                            stdout=subprocess.PIPE) for m in (a, b)]
hist = np.zeros(1024, dtype=np.int64)
weights = np.arange(1024, dtype=np.int64) ** 2
frames = []
for i in range(47):
    raw = [p.stdout.read(size) for p in process]
    assert all(len(x) == size for x in raw)
    arrays = [np.frombuffer(x, dtype='<u2').astype(np.int16) for x in raw]
    d = np.abs(arrays[0] - arrays[1])
    assert d.max() <= 1023
    counts = np.bincount(d, minlength=1024)
    hist += counts
    samples = int(counts.sum())
    mse = float(counts @ weights) / samples
    frames.append({'index': i, 'pts': probe_a['frames'][i], 'same': mse == 0,
                   'psnr_db': 10 * math.log10(1023**2 / mse) if mse else None,
                   'max_lsb': int(d.max()), 'p99_lsb': int(np.searchsorted(np.cumsum(counts), math.ceil(.99 * samples))),
                   'different_samples': int(samples - counts[0])})
for p in process:
    assert not p.stdout.read(1) and p.wait() == 0
total = int(hist.sum())
different = [f for f in frames if not f['same']]
result = {'a': a, 'b': b, 'equal_pts': True, 'frames': len(frames),
          'identical_frames': len(frames) - len(different),
          'different_indices': [f['index'] for f in different],
          'worst_psnr_db': min((f['psnr_db'] for f in different), default=None),
          'max_lsb': max(f['max_lsb'] for f in frames),
          'worst_frame_p99_lsb': max(f['p99_lsb'] for f in frames),
          'all_pixels_p99_lsb': int(np.searchsorted(np.cumsum(hist), math.ceil(.99 * total))),
          'different_fraction': float(total - hist[0]) / total, 'detail': frames}
out = work / f'{a}-vs-{b}.json'
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'detail'}))
