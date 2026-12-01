"""Compilation CPU de Winograd et témoin HALO réel RC11 (choix B3/C1 du lecteur)."""
import json
from pathlib import Path
import subprocess

from oracle import job,root,shapes,sha,dump

base=root/'build/chantier-nvidia/upgrade-11.5-20261130/build/src/gpu/vulkan/backend/kirari_vk_backend_spirv/net_conv_coopmat_f16.spv'


def build():
    records={};commands=[]
    for n in (2,4):
        out=job/f'vertical-n{n}-glslc.spv'
        argv=['glslc','--target-env=vulkan1.2','-O','-Werror',f'-DNOUT={n}','-o',str(out),str(job/'span_vertical.comp')]
        subprocess.run(argv,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',out],check=True);commands.append(argv)
        dis=subprocess.check_output(['spirv-dis',str(out)],text=True)
        assert 'OpCooperativeMatrixMulAddKHR' in dis and 'OpFAdd' in dis and 'OpFSub' in dis and 'OpTypeCooperativeMatrixKHR' in dis
        records[f'vertical-n{n}']={'shader':str(out),'sha256':sha(out),'source_sha256':sha(job/'span_vertical.comp'),'NT':n,'WG':128,'KC':16,'rows':8}
    # Choix certifié coopmat {4,8,0,0,1} : TM=4, 8 SG, HALO, pas sharedB/directEPI.
    plan=json.loads((root/'reports/portabilite-kirari-20261130/span-full-vulkan/choice-plan-v2.json').read_text())
    assert plan['artifact_sha256']=='9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574'
    assert '/block_3/c1_r/eval_conv/Conv\t64x64x3x3\t1x64x540x960\t1\t0\t0\t1\t0\t1\tcoopmat:4,8,0,0,1,' in plan['stdout']
    # 32 lignes +2 halo ×18, double-buffer KC16 + 8 tuiles C : 47 360 o ; KC32 ne tient pas 48 K.
    for shape,(w,h) in shapes.items():
        const={0:1,1:1,2:1,3:1,4:1,5:1,6:64,7:64,8:64,9:1,10:64,11:h,12:w,13:64,14:h,15:w,
               16:3,17:3,18:1,19:1,20:1,21:1,22:1,23:1,24:1,25:1,26:'0.0',27:'0.0',28:'0.0',29:0,
               30:4,31:256,32:32,33:16,34:0,35:0,36:0,37:0,38:1,39:0}
        out=job/f'glsl-halo-stock-{shape}.spv'
        argv=['spirv-opt','--set-spec-const-default-value',' '.join(f'{k}:{v}' for k,v in const.items()),'--freeze-spec-const','--fold-spec-const-op-composite',str(base),'-o',str(out)]
        subprocess.run(argv,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',out],check=True);commands.append(argv)
        records[f'glsl-halo-stock-{shape}']={'shader':str(out),'sha256':sha(out),'source_sha256':sha(base),'const':const,'rows':32,'WG':256,'KC':16,'grid':[(w+15)//16,(h+31)//32]}
    dump(job/'shader-plan.json',{'scope':'CPU, no GPU','arms':records,'commands':commands,'reader_plan_sha256':sha(root/'reports/portabilite-kirari-20261130/span-full-vulkan/choice-plan-v2.json')})
    print('CPU PASS : N2, N4, témoin GLSL HALO réel odd et 540p')


if __name__=='__main__':build()
