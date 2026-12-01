"""Témoin sans textes : modèles FP32 CPU à t=5/7, source entière / SPAN d'abord.

Le choix du témoin RIFE est mesuré contre la capture GPU dans une ROI sans
texte. Les résultats de raccord restent une simulation, pas un rendu GPU.
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

HERE=Path(__file__).parent
def load(name,file):
    s=importlib.util.spec_from_file_location(name,HERE/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

rr=load('raccord','raccord-region.py');cr=load('rifecomp','comparatif-rife-coherent.py');rec=rr.rec;ROOT=rr.ROOT


def middle_at(flow,mask,u,v,t):
    f=cr.flow_at(flow,u,v);u2=u-(1-t)*f[0]-t*f[2];v2=v-(1-t)*f[1]-t*f[3];s=cr.flow_at(flow,u2,v2);dx=s[2]-s[0];dy=s[3]-s[1]
    m=np.clip(cr.mask_at(mask,u2,v2),1e-4,1-1e-4);z=np.log(m/(1-m))+2.591*np.log((1-t)/t);w=1/(1+np.exp(-z))
    return np.array([-t*dx,-t*dy,(1-t)*dx,(1-t)*dy]),w


def main():
    # 416 pixels de hauteur en affichage, tout le panneau et l'actrice ; aucune couche texte CPU.
    x0,y0,x1,y1=0,1024,2560,1440;y,x=np.mgrid[y0:y1,x0:x1];fx=(x+.5)*1.5-.5;fy=(y+.5)*1.5-.5
    u=(fx+.5)/2-.5;v=(fy+.5)/2-.5-704;ly=fy-1408;lx=fx;t=5/7
    a=np.load(ROOT/'f37-span-wide.npy')*255;b=np.load(ROOT/'f38-span-wide.npy')*255
    mid=np.load(ROOT/'rife-37-38-wide.npz');previous=np.load(ROOT/'rife-36-37-wide.npz')['flow'];direct=np.load(ROOT/'rife-37-38-wide-direct.npz')
    f=cr.flow_at(direct['flow'],u,v);m=cr.mask_at(direct['mask'],u,v);direct_img=cr.blend(a,b,lx,ly,f,m,2)
    fm,mm=middle_at(mid['flow'],mid['mask'],u,v,t);middle_img=cr.blend(a,b,lx,ly,fm,mm,2)
    fp,mp,tp=cr.warp_poses(mid['flow'],mid['mask'],previous,u,v,t);poses_img=cr.blend(a,b,lx,ly,fp,mp,2)
    data=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');model=[data[37][f'm{k}'] for k in range(6)]
    qa,qb=rec.map_points(fx,fy,model,t);qa[1]-=1408;qb[1]-=1408;wa,wb=rec.sample(a,qa),rec.sample(b,qb);g=(1-t)*wa+t*wb
    variants={'direct':np.clip(direct_img,0,255),'middle':np.clip(middle_img,0,255),'poses':np.clip(poses_img,0,255)};g=np.clip(g,0,255)
    off=np.array(Image.open(rec.CAPS/'off-003.ppm'),float)[y0:y1];roi=(slice(1140-y0,1340-y0),slice(120,420))
    stats={name:rr.phase.phase(value[roi],off[roi]) for name,value in variants.items()};name=max(stats,key=lambda k:stats[k]['corr_at_zero']);r=variants[name]
    mask=rr.camera_mask(37,x,y);permission=mask>=.999;source_delta=np.max(abs(wa-wb),axis=-1);flat=rr.flat_transport(g,r,source_delta,mask>0)
    # Le test de raccord utilise toute l'interface potentielle, puis la zone physique du grillage sous la barre.
    results={};preview=[]
    for label,(xa,ya,xb,yb) in [('bande_entière',(0,1024,2560,1440)),('grillage',(0,1120,2560,1440)),('gauche',(0,1120,1120,1440)),('droite',(1440,1120,2560,1440))]:
        sl=np.s_[ya-y0:yb-y0,xa:xb];gg=g[sl];pr=r[sl];pa=permission[sl];fl=flat[sl]
        res={}
        for bs,ss,ft in [(8,2,None),(4,2,None),(2,1,None),(8,2,fl)]:
            k=f'{bs}'+('-flat' if ft is not None else '')
            alpha,components,_=rr.partition(gg,pr,pa,block=bs,strip=ss,minimum=64*(8//bs)**2,flat=ft)
            res[k]={'coverage':float(alpha.mean()),'seam':rr.seam(alpha,gg,pr),'candidate_components':[c for c in components if c['selected']],
                    'largest_forbidden':max(c['blocks'] for c in components)}
            if bs==8 and ft is None:preview.append((label,gg,pr,np.clip(pr+alpha[:,:,None]*(gg-pr),0,255)))
        results[label]=res
    out={'RIFE_vs_GPU_roi':stats,'chosen':name,'raccord':results,'note':'CPU FP32, rendu approximé ; permission A optimiste, aucune preuve atlas ajoutée'}
    (ROOT/'raccord-clean-cpu.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
    np.savez(ROOT/'raccord-clean-cpu-rasters.npz',g=g.astype(np.float32),r=r.astype(np.float32),wa=wa.astype(np.float32),wb=wb.astype(np.float32),permission=permission)
    sheet=Image.new('RGB',(1280,3*228));draw=ImageDraw.Draw(sheet)
    for i,(k,im) in enumerate([('G',g),(name,r),('OFF GPU',off)]):
        p=Image.fromarray(np.clip(im,0,255).astype(np.uint8)).resize((1280,208));sheet.paste(p,(0,228*i+20));draw.text((5,228*i+4),k,fill='white')
    sheet.save(ROOT/'cpu-clean-preview.png')


if __name__=='__main__':main()
