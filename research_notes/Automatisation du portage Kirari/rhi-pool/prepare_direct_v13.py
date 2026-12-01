"""CPU-only mechanical continuation: direct harness Vulkan 1.3 + explicit VulkanMemoryModel."""
import json
import hashlib
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];WORK=ROOT/'build/chantier-nvidia/portable-slang-rhi-20261130'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(ok,why):
    if not ok:raise RuntimeError(why)
def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
def record(p):return {'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}


def main():
    # First RHI dispatch was exact. Reuse its real runtime SPIR-V, never modify its header/version.
    first=HERE/'gpu-v1';r=json.loads((first/'quality-rhi-16x16-half.raw-result.json').read_text());c=json.loads((HERE/'preflight.json').read_text())
    check(r['returncode']==0 and r['output']['sha256']==c['fixtures']['16x16-half']['pool.ref.f16']['sha256'] and
          sha(r['output']['path'])==r['output']['sha256'] and sha(r['spv']['path'])==r['spv']['sha256'],'first RHI proof')
    check('queue\t0\t0' in (first/'quality-rhi-16x16-half.log').read_text(),'RHI queue0 proof')
    spv=Path(r['spv']['path']);subprocess.run(['spirv-val','--target-env','vulkan1.3',str(spv)],check=True)
    dis=subprocess.check_output(['spirv-dis',str(spv)],text=True);check('OpCapability VulkanMemoryModel' in dis and 'OpCapability Float16' not in dis,'actual RHI capabilities')
    overlay=WORK/'direct-v13-include/gpu/slang';overlay.mkdir(parents=True)
    stock=ROOT/'src/gpu/slang';proofs={}
    for name in ('network.h','vulkan.h','plan.h','data.h'):
        source=stock/name;value=source.read_text();new=value
        if name=='vulkan.h':
            old='application.apiVersion = VK_API_VERSION_1_2;';check(new.count(old)==1,'version source');new=new.replace(old,'application.apiVersion = VK_API_VERSION_1_3;')
            old='properties.apiVersion < VK_API_VERSION_1_2';check(new.count(old)==1,'device version source');new=new.replace(old,'properties.apiVersion < VK_API_VERSION_1_3')
            anchor='  ck(vkCreateDevice(physical, &device_ci, nullptr, &device));'
            check(new.count(anchor)==1,'device create anchor');new=new.replace(anchor,'''  // Private standalone direct RHI-code compatibility: adopted RHI emits SPIR-V 1.6 + VulkanMemoryModel.
  // Query support; enable only this feature for the generic path, no cooperative matrices/FP16 required.
  VkPhysicalDeviceVulkan12Features generic_enabled{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  if (generic) {
    require(!tile_n && !stats, "generic private VMM path");
    VkPhysicalDeviceVulkan12Features generic_supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 support{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &generic_supported};
    vkGetPhysicalDeviceFeatures2(physical, &support);
    require(generic_supported.vulkanMemoryModel, "VulkanMemoryModel unavailable");
    generic_enabled.vulkanMemoryModel = VK_TRUE;
    device_ci.pNext = &generic_enabled;
  }
'''+anchor)
        path=overlay/name
        with path.open('x') as f:f.write(new)
        proofs[name]={'stock_sha256':sha(source),'overlay':record(path),'changed':value!=new}
    check([k for k,v in proofs.items() if v['changed']]==['vulkan.h'],'only context header changed')
    exe=WORK/'pool_direct-v13';cmd=['g++','-std=c++23','-O2','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers',
        '-I',str(overlay.parents[1]),'-isystem','/home/ta2b/ajp-deps-main/include',str(HERE/'pool_direct.cpp'),'-l:libvulkan.so.1','-o',str(exe)]
    with (WORK/'direct-v13.compile.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
    subprocess.run([str(exe),'--help'],check=True,timeout=10)
    dump(HERE/'continuation-v13.json',{'gpu':False,'original_preflight_sha256':sha(HERE/'preflight.json'),'first_result':r,
          'first_result_sha256':sha(first/'quality-rhi-16x16-half.raw-result.json'),'first_log_sha256':sha(first/'quality-rhi-16x16-half.log'),
          'actual_runtime_spv':record(spv),'direct':record(exe),'headers':proofs,'command':cmd,
          'scope':'Only Vulkan API1.3 + VulkanMemoryModel queried/enabled for direct generic; same actual SPIR-V and fixture, no changed shader'})
    print('CPU PASS mechanical direct Vulkan1.3/VMM, original RHI quality preserved, no GPU')


if __name__=='__main__':main()
