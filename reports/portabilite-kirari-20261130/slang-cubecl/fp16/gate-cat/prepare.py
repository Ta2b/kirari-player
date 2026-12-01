"""Compile GLSL/C3+gate(+cat) et témoins RC11, aucune ouverture de périphérique."""
import json
import subprocess
from oracle import job,root,shapes,sha,dump

base=root/'build/chantier-nvidia/upgrade-11.5-20261130/build/src/gpu/vulkan/backend/kirari_vk_backend_spirv/net_conv_coopmat_f16.spv'
def build():
    arms={};commands=[]
    for n,cat,keep in [('gate-stock',0,0),('gate-native-like',0,1),('gate-cat-stock',1,0),('cat-assemble',None,None)]:
        src=job/('cat_assemble.comp' if cat is None else 'span_gate_cat.comp');out=job/f'{n}.spv';args=[] if cat is None else [f'-DCAT={cat}',f'-DKEEP_V_FLOAT={keep}']
        argv=['glslc','--target-env=vulkan1.2','-O','-Werror',*args,'-o',str(out),str(src)];subprocess.run(argv,check=True)
        subprocess.run(['spirv-val','--target-env','vulkan1.2',out],check=True);commands.append(argv)
        if cat is not None:
            dis=subprocess.check_output(['spirv-dis',str(out)],text=True);assert 'OpCooperativeMatrixMulAddKHR' in dis and 'OpTypeCooperativeMatrixKHR %float' in dis
        arms[n]={'shader':str(out),'sha256':sha(out),'source_sha256':sha(src)}
    plan=json.loads((root/'reports/portabilite-kirari-20261130/span-full-vulkan/choice-plan-v2.json').read_text())
    assert plan['artifact_sha256']=='9964f00d2d35acd6284e26fde171280d9b036911597754f3628ad3dbd6718574'
    for node,choice in [('/block_8/c3_r/eval_conv/Conv','coopmat:4,8,0,0,1,'),('/block_8/att_conv/Conv','coopmat:1,16,'),('/conv_cat/Conv','coopmat:1,2,')]:
        line=next(l for l in plan['stdout'].splitlines() if l.startswith('NODE\t') and f'\t{node}\t' in l);assert choice in line
    for shape,(w,h) in shapes.items():
        for arm,cin,kernel,act,res,tm,wg,kc,halo in [('c3',64,3,0,0,4,256,16,1),('gate',64,1,5,2,1,512,16,0),('cat',256,1,0,0,1,64,64,0)]:
            pad=kernel//2
            const={0:1,1:1,2:1,3:1,4:1,5:1,6:cin,7:64,8:64,9:1,10:cin,11:h,12:w,13:64,14:h,15:w,
                   16:kernel,17:kernel,18:1,19:1,20:1,21:1,22:pad,23:pad,24:1,25:act,26:'0.0',27:'0.0',28:'0.0',29:res,
                   30:tm,31:wg,32:32,33:kc,34:0,35:0,36:0,37:0,38:halo,39:0}
            out=job/f'stock-{arm}-{shape}.spv';argv=['spirv-opt','--set-spec-const-default-value',' '.join(f'{k}:{v}' for k,v in const.items()),'--freeze-spec-const','--fold-spec-const-op-composite',str(base),'-o',str(out)]
            subprocess.run(argv,check=True);subprocess.run(['spirv-val','--target-env','vulkan1.2',out],check=True);commands.append(argv)
            arms[f'stock-{arm}-{shape}']={'shader':str(out),'sha256':sha(out),'source_sha256':sha(base),'constants':const}
    dump(job/'shader-plan.json',{'scope':'CPU only','arms':arms,'commands':commands});print('CPU PASS : 4 nouveaux + 6 témoins stock SPIR-V')
if __name__=='__main__':build()
