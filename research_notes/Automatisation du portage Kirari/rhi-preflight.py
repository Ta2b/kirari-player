"""CPU-only compile/link against official prebuilt RHI shipped by SlangPy 0.43.1."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent;root=here.parents[1]
work=root/'build/chantier-nvidia/portable-slang-rhi-20261130';wheel=work/'slangpy-0.43.1-cp314-cp314-manylinux_2_34_x86_64.whl'
pkg=work/'wheel/slangpy';headers=work/'official-headers'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(cmd,name,env=None):
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=30,env=env)
    with (work/name).open('x') as f:f.write(p.stdout+p.stderr)
    if p.returncode!=0:raise RuntimeError(f'{name} exit {p.returncode}')
    return {'cmd':cmd,'exit':p.returncode,'log_sha256':sha(work/name),'stdout':p.stdout.strip()}


def main():
    assert sha(wheel)=='b1fa32b60f867f085e1b626232561d785f69d78950d929c2a9d704da80e2a1dd'
    assert sha(headers/'rhi-exact.h')==sha(pkg/'include/slang-rhi.h')=='6b941ec91308a6d94cb185f9bf6468b8228994ad77db53df47dea80190a29a90'
    assert sha(headers/'slang.h')==sha(pkg/'include/slang.h')=='521e62dd34ea069ce1dee1442923146d4ca3a2bc2c18da11a00e4e17efac732e'
    impl=(headers/'vk-device.cpp').read_text();buffer=(headers/'vk-buffer.cpp').read_text()
    assert 'findQueue(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)' in impl and 'vkGetDeviceQueue(m_device, m_queueFamilyIndex, 0, &queue)' in impl
    assert 'buffer->m_buffer.m_buffer = (VkBuffer)handle.value;' in buffer
    env={**os.environ,'VK_ICD_FILENAMES':'/nonexistent-kirari-rhi-preflight.json','VK_DRIVER_FILES':'/nonexistent-kirari-rhi-preflight.json',
         'PYTHONPATH':str(pkg.parent)}
    source=here/'rhi-adoption-preflight.cpp';exe=work/'rhi-adoption-preflight-proof'
    compile=run(['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-isystem',str(pkg/'include'),'-isystem',str(headers),str(source),
                 '-L',str(pkg),'-Wl,-rpath,'+str(pkg),'-Wl,-rpath-link,'+str(pkg),'-lsgl','-o',str(exe)],'proof-compile.log',env)
    smoke=run([str(exe)],'proof-smoke.log',env);assert 'no VkDevice created' in smoke['stdout']
    symbols=run(['nm','-C',str(exe)],'proof-symbols.log',env);assert 'compile_adoption_path(rhi::NativeHandle' in symbols['stdout'];del symbols['stdout']
    py='''import json, slangpy as s
print(json.dumps({'version':s.__version__,'device_handles':hasattr(s.DeviceDesc,'existing_device_handles'),
 'native_buffer_wrapper':hasattr(s.Device,'create_buffer_from_native_handle'),
 'buffer_native_handle':hasattr(s.Buffer,'native_handle'), 'vkqueue_type':hasattr(s.NativeHandleType,'VkQueue'),
 'queue_options':[x for x in dir(s.DeviceDesc) if 'queue' in x.lower()]}))'''
    pycheck=run([sys.executable,'-B','-c',py],'proof-python.log',env);python_api=json.loads(pycheck['stdout'])
    assert python_api['version']=='0.43.1' and python_api['device_handles'] and python_api['buffer_native_handle'] and not python_api['native_buffer_wrapper'] and not python_api['queue_options']
    result={'gpu':False,'adoption_executed':False,'scope':'CPU link and ABI smoke only, no physical or software Vulkan device',
            'wheel_sha256':sha(wheel),'slangpy_tag':'v0.43.1','rhi_commit':'1a9768741246b1f356116d5dfa305933034ce049','slang_tag':'v2026.12',
            'header_sha256':sha(pkg/'include/slang-rhi.h'),'libsgl_sha256':sha(pkg/'libsgl.so'),'source_sha256':sha(source),'exe_sha256':sha(exe),
            'official_sources':{p.name:sha(p) for p in headers.iterdir() if p.is_file()},
            'compile':compile,'smoke':smoke,'symbols':symbols,'python_api':python_api,
            'queue_contract':'RHI picks graphics+compute family/index 0 even for adopted VkDevice; no existing VkQueue parameter',
            'buffer_contract':'C++ native wrapper exists; Python current wheel lacks method; only compiled, never called'}
    with (work/'preflight-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS exact RHI header+library ABI, queue limitation confirmed from exact source, no GPU')


if __name__=='__main__':main()
