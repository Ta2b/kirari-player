"""Port mécanique des prototypes qualifiables vers des descripteurs de fenêtre indépendants (half S1)."""
from pathlib import Path
import subprocess

job=Path(__file__).resolve().parent;src=job.parent;dst=job/'overlay/src/kernels/glsl';spv=job/'spv'
spv.mkdir(exist_ok=True)
def edit(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

common=(src/'blocks_common.glsl').read_text()
old='layout(std430,binding=0) readonly buffer Packs { uint v[]; } packs;\nlayout(std430,binding=1) buffer Zone { uint v[]; } zone;\nlayout(std430,binding=2) readonly buffer Shape { uint v[]; } s;'
decl='\n'.join(f'layout(std430,binding={i}) readonly buffer Pack{i} {{uint v[];}} pack{i};' for i in range(7))
decl+='\nlayout(std430,binding=7) buffer Zone {uint v[];} zone;\nlayout(std430,binding=8) readonly buffer Shape {uint v[];} s;'
decl+='\nuint pack_word(uint r,uint i){switch(r){'+''.join(f'case {i}u:return pack{i}.v[i];' for i in range(6))+'default:return pack6.v[i];}}'
common=edit(common,old,decl)
common=edit(common,'uint i=r*s.v[0]+s.v[1u+l]+c*(width(l)*height(l))+p;','uint i=s.v[1u+l]+c*(width(l)*height(l))+p;')
common=edit(common,'packs.v[i/2u]','pack_word(r,i/2u)')
(dst/'tfix_vk_blocks.glsl').write_text(common)
final=(src/'final_common.glsl').read_text()
final=edit(final,'#include "blocks_common.glsl"','#include "tfix_vk_blocks.glsl"')
final=edit(final,'layout(std430,binding=3) readonly buffer RGB {uint v[];} rgb;\nlayout(std430,binding=4) buffer Full {uint v[];} full_cell;',
          'layout(std430,binding=9) readonly buffer RGB {uint v[];} rgb;\nlayout(std430,binding=10) buffer Full {uint v[];} full_cell;\nlayout(std430,binding=11) writeonly buffer Output {uint v[];} ext_out;')
start=final.index('float image(');end=final.index('float round_half(',start)
# Mode half uniquement : les RGB moyennés appartiennent déjà aux 7 packs, un seul RGB original (centre) pour half_out.
final=final[:start]+'''float image(uint r,uint c,uint p){
    uint i=c*net_plane()+p;return unpackHalf2x16(pack_word(r,i/2u))[i%2u];
}
'''+final[end:]
(dst/'tfix_vk_final.glsl').write_text(final)
names=('pool','pyramid','first','glue','conf_full','conf','blend','half_out')
for name in names:
    text=(src/f'tfix_{name}.comp').read_text()
    if '#include "blocks_common.glsl"' in text:text=edit(text,'#include "blocks_common.glsl"','#include "tfix_vk_blocks.glsl"')
    if '#include "final_common.glsl"' in text:text=edit(text,'#include "final_common.glsl"','#include "tfix_vk_final.glsl"')
    if name=='half_out':
        text=edit(text,'uint at=3u*s.v[38]+i;','uint at=i;')
        text=edit(text,'zone.v[(s.v[36]+i)/2u]','ext_out.v[i/2u]')
    if name=='blend':text=edit(text,'uint off=half_mode()?s.v[35]:s.v[36];','uint off=s.v[35];')
    path=dst/f'tfix_vk_{name}.comp';path.write_text(text)
    out=spv/f'tfix_vk_{name}.spv'
    subprocess.run(['glslangValidator','-V','--target-env','vulkan1.2',f'-I{dst}','-o',str(out),str(path)],check=True)
    subprocess.run(['spirv-val','--target-env','vulkan1.2',str(out)],check=True)
print('CPU PASS : huit SPIR-V à vues directes')
