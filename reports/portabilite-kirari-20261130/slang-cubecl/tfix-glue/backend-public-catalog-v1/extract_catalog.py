"""Extraction CPU des tableaux SPIR-V nommés de l'ELF public authentifié, pas de désassemblage opaque."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess


job=Path(__file__).resolve().parent;root=job.parents[4]
up=root/'build/chantier-nvidia/upgrade-11.5-20261130'
build=up/'build'
previous=job.parent/'backend-private-corrected-v1'
public=Path('/dev/shm/kirari-rc11-published.mxqODU/app/kirari-linux-x64/kirari_backend_vulkan.so')
PUBLIC_SHA='bf4072fd7d61005b0076dcdb933db5c1de586bdc16f3bdeccbd386d942ddc995'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def require(ok,why):
    if not ok:raise RuntimeError(why)


def fnv(data):
    h=0xCBF29CE484222325
    for b in data:h=((h^b)*0x100000001b3)&0xffffffffffffffff
    return f'{h:016x}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-stock',action='store_true',help='inventaire des refus des shaders publics préexistants ; pas de qualification')
    args=parser.parse_args()
    require(sha(public)==PUBLIC_SHA,'module public différent')
    receipt=json.loads((previous/'relink-receipt.json').read_text())
    private=Path(receipt['scratch'])/'spirv'
    private_shaders={s['id']:s for s in receipt['shaders']}
    sections=subprocess.check_output(['readelf','-WS',str(public)],text=True)
    symbols=subprocess.check_output(['readelf','-Ws','--demangle',str(public)],text=True)
    suffix='-audit' if args.audit_stock else ''
    with (job/f'sections{suffix}.log').open('x') as f:f.write(sections)
    ro=re.search(r'^\s*\[\s*(\d+)\]\s+\.rodata\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)',sections,re.M)
    require(ro is not None,'section .rodata introuvable')
    index=int(ro[1]);address,offset,length=(int(ro[i],16) for i in (2,3,4))
    image=public.read_bytes();data=image[offset:offset+length]
    require(len(data)==length,'section tronquée')
    generated=job/('generated'+suffix);generated.mkdir()
    catalogs={};public_red=[]
    for cat,namespace,stock,template in (
        ('backend','net::spirv',35,build/'src/gpu/vulkan/backend/kirari_vk_backend_spirv'),
        ('compute','spirv',59,private)):
        out=generated/cat;out.mkdir()
        prefix=f'kirari_vk_{cat}_spirv'
        cpp=template/(prefix+'.cpp');header=template/(prefix+'.h')
        rows=re.findall(r'SpirvShader\{"([^\"]+)"',cpp.read_text())
        require(len(rows)==len(set(rows)),'catalogue local dupliqué')
        # Extraction par symboles de tableau locaux exacts, pas de recherche heuristique du magic.
        pattern=(rf'^\s*\d+:\s+([0-9a-f]+)\s+(\d+)\s+OBJECT\s+LOCAL\s+DEFAULT\s+{index}\s+'
                 rf'kirari::gpu::vk::{re.escape(namespace)}::\(anonymous namespace\)::k_([A-Za-z0-9_]+)\s*$')
        found={}
        for addr,size,name in re.findall(pattern,symbols,re.M):
            require(name not in found,'symbole dupliqué')
            start=int(addr,16)-address;size=int(size)
            require(start>=0 and size>=20 and size%4==0 and start+size<=length,'symbole hors section')
            blob=data[start:start+size]
            require(blob[:4]==b'\x03\x02#\x07','magic SPIR-V absent')
            found[name]=(blob,int(addr,16),offset+start)
        require(len(found)==stock,'nombre de symboles public inattendu')
        require(set(found)<=set(rows),'nouveau nom public absent du catalogue local')
        missing=set(rows)-set(found)
        require(missing==({'net_conv_coopmat_fp8_f16'} if cat=='backend' else set(private_shaders)),'écart catalogue inattendu')
        shutil.copyfile(cpp,out/cpp.name);shutil.copyfile(header,out/header.name)
        entries={}
        for name in rows:
            if name in found:
                blob,addr,fileoff=found[name];origin='public ELF .rodata'
            else:
                source=template/(name+'.spv');blob=source.read_bytes();addr=fileoff=None
                origin='private TFix glue' if cat=='compute' else 'local extra FP8 not used by stock FP16'
                if cat=='compute':require(sha(source)==private_shaders[name]['sha256'],'shader TFix modifié')
            p=out/(name+'.spv');p.write_bytes(blob)
            include=out/(name+'.spv.inc')
            include.write_text(''.join(f'0x{w:08x}u,\n' for w in struct.unpack(f'<{len(blob)//4}I',blob)))
            proc=subprocess.run(['spirv-val','--target-env','vulkan1.2',str(p)],capture_output=True,text=True)
            valid=proc.returncode==0
            if not valid:
                require(args.audit_stock and origin=='public ELF .rodata',f'spirv-val {name}: {proc.stderr}')
                public_red.append({'catalog':cat,'name':name,'stderr':proc.stderr,'returncode':proc.returncode})
            entries[name]={'origin':origin,'public_vaddr':addr,'public_file_offset':fileoff,'bytes':len(blob),
                           'sha256':sha(p),'fnv64':fnv(blob),'spirv_val':valid}
        catalogs[cat]={'entries':entries,'public_count':stock,'template_sha256':sha(cpp),'names_count':len(rows)}
    result={'scope':'exact compiled public SPIR-V bytes by named ELF objects; 35 network +59 compute; no GPU',
            'public_module':str(public),'public_module_sha256':PUBLIC_SHA,'catalogs':catalogs,'gpu':False,
            'stock_validation_failures':public_red,'all_spirv_val':not public_red,
            'audit_only':args.audit_stock}
    with (job/f'catalog{suffix}-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU extraction: public 35 network +59 compute, nine private TFix, one private FP8; stock validation failures:',len(public_red))
    return 3 if public_red else 0


if __name__=='__main__':raise SystemExit(main())
