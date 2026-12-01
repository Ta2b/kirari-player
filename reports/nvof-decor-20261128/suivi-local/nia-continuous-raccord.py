"""Diagnostic Nia composition-only : traces et matière grille transportée, sans seuil de promotion.

Ne mesure pas les pixels de l'écran, ni une vérité intermédiaire cachée. Les affines historiques
locales A viennent des sources et sont fixées avant lecture des sorties ON/OFF.
"""
import argparse
from collections import defaultdict, Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import statistics

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
HIST = Path('/tmp/nia-decor/deux-locaux/nia7-local-gap')
DECODE = ROOT/'build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/decode.log'
FLOW_W,FLOW_H = 960,540
DISPLAY_W,DISPLAY_H = 1280,720
SCALE = DISPLAY_W/FLOW_W
ANCHOR = (60,570,210,670)
PERIOD = 19.75/2
BT709 = np.array([.2126,.7152,.0722])


def pts_to_frame():
    pattern = re.compile(r'n:\s*(\d+)\s+pts:[^ ]+\s+pts_time:([0-9.]+)')
    return {int(Decimal(m[2])*1000000):int(m[1]) for m in pattern.finditer(DECODE.read_text())}


def affine(row):
    a,b,c,d,e,f = (row[f'a{k}'] for k in range(6))
    s=.5*max(FLOW_W,FLOW_H)
    mat=np.array([[1+b/s,c/s],[e/s,1+f/s]])
    off=np.array([a,d])-(mat-np.eye(2))@np.array([FLOW_W*.5,FLOW_H*.5])
    return mat,off


def compose(a,b):
    return a[0]@b[0],a[0]@b[1]+a[1]


def moved(m,p):
    return (m[0]@p.reshape(2,-1)+m[1][:,None]).reshape(p.shape)


def fractional(m,t):
    return np.eye(2)+t*(m[0]-np.eye(2)),t*m[1]


def sample(im,xy):
    x,y=xy
    h,w=im.shape[:2]
    x=np.clip(x,0,w-1); y=np.clip(y,0,h-1)
    ix=np.floor(x).astype(int); iy=np.floor(y).astype(int)
    jx=np.minimum(ix+1,w-1); jy=np.minimum(iy+1,h-1)
    fx=x-ix; fy=y-iy
    if im.ndim==3:fx=fx[...,None];fy=fy[...,None]
    return ((1-fx)*(1-fy)*im[iy,ix]+fx*(1-fy)*im[iy,jx]+(1-fx)*fy*im[jy,ix]+fx*fy*im[jy,jx])


def count_metrics(x):
    return {'mean':float(x.mean()),'p95':float(np.quantile(x,.95)),'max':float(x.max())} if x.size else None


def texture(im):
    y=im@BT709; y0=y-y.mean(); h,w=y.shape
    dy,dx=np.mgrid[:h,:w-int(np.ceil(PERIOD))-1]
    p=y[:,:dx.shape[1]];q=sample(y,np.stack([dx+PERIOD,dy]))
    fft=abs(np.fft.rfft2(y0*np.hanning(h)[:,None]*np.hanning(w)[None,:]))**2
    fy=np.fft.fftfreq(h)[:,None]; fx=np.fft.rfftfreq(w)[None,:];rad=np.sqrt(fx*fx+fy*fy)
    lap=4*y[1:-1,1:-1]-y[1:-1,2:]-y[1:-1,:-2]-y[2:,1:-1]-y[:-2,1:-1]
    return {'period_corr':float(np.corrcoef(p.ravel(),q.ravel())[0,1]),
            'period_mae_Y':float(abs(p-q).mean()),'hf_power_percent_native_gt_0.22':float(100*fft[rad>.22].sum()/fft.sum()),
            'lap_rms':float(np.sqrt(np.mean(lap**2)))}


def phase(im,g):
    y=im@BT709;z=g@BT709;h,w=y.shape
    row,col=np.mgrid[:h,6:w-6];target=y[:,6:w-6]
    scores=[]
    for shift in np.linspace(-PERIOD/2,PERIOD/2,41):
        q=sample(z,np.stack([col+shift,row]));scores.append((float(np.corrcoef(target.ravel(),q.ravel())[0,1]),float(shift)))
    v,s=max(scores)
    return {'best_shift_display_px':s,'best_corr':v,'zero_corr':scores[len(scores)//2][0],
            'scope':'corrélation proxy G source ; phase périodique ambiguë possible, pas mesure de vitesse vraie'}


def rgb(path):
    im=np.asarray(Image.open(path))
    if im.shape!=(DISPLAY_H,DISPLAY_W,3):raise ValueError('forme native inattendue')
    return im


def run(campaign,output):
    folder=campaign/'composition-seule'
    proof=json.loads((folder/'report.json').read_text())
    if not proof['qualified'] or not proof['timeline_qualified']:raise ValueError('timeline incomplète')
    frames=json.loads((folder/'frames.json').read_text())['frames']
    trace=json.loads((campaign/'trace-pairs-diagnostic.json').read_text())['pairs']
    pairs={(r['A']['left']['id'],r['A']['right']['id']):r for r in trace}
    by_index={f['index']:f for f in frames}
    groups=defaultdict(list); admitted=[]
    selected=[]
    for f in frames:
        l,r,num,den=f['source_identity']
        if l==r:kind='source'
        else:
            tr=pairs[l,r]; kind='secondary' if 'mask' in tr['B']['secondary'] else 'primary' if 'mask' in tr['A']['primary'] else 'no_layers'
            admitted.append((f['pts_us'],kind))
            if kind=='secondary':selected.append(f['index'])
        groups[kind].append(f)
    aggregate={}
    for k,items in groups.items():
        diffs=[x['rgb_diff'] for x in items]
        aggregate[k]={'count':len(items),'identical':sum(d['max_abs_code']==0 for d in diffs),
                      'median_mean_abs':statistics.median(d['mean_abs_code'] for d in diffs),
                      'worst_mean_abs':max(d['mean_abs_code'] for d in diffs),'worst_max_abs':max(d['max_abs_code'] for d in diffs)}
    transitions={'primary_available_changes':sum((a[1]!='no_layers')!=(b[1]!='no_layers') for a,b in zip(admitted,admitted[1:])),
                 'secondary_changes':sum((a[1]=='secondary')!=(b[1]=='secondary') for a,b in zip(admitted,admitted[1:]))}
    all_rows=np.genfromtxt(HIST/'ref.tsv',names=True,delimiter='\t');rows={int(r['pair']):r for r in all_rows}
    historical=pts_to_frame(); anchor_frame=historical[frames[0]['pts_us']]
    last=historical[frames[-1]['pts_us']]
    cumulative={anchor_frame:(np.eye(2),np.zeros(2))}
    for i in range(anchor_frame,last):
        if rows[i]['cut'] or rows[i]['fade'] or not rows[i]['first']:
            raise ValueError(f'continuité historique A absente f{i}')
        cumulative[i+1]=compose(affine(rows[i]),cumulative[i])
    x0,y0,x1,y1=ANCHOR;yy,xx=np.mgrid[y0:y1,x0:x1];anchor=np.stack([(xx+.5)/SCALE,(yy+.5)/SCALE])
    metrics=[];proxy_rows=[]
    for idx in sorted({j for i in selected for j in (i-2,i,i+2) if 1<=j<len(frames)-1}):
        mid=by_index[idx];left=by_index[idx-1];right=by_index[idx+1]; f=historical[left['pts_us']]
        if mid['source_identity'][:2]!=[left['source_identity'][0],right['source_identity'][0]]:raise ValueError('provenance endpoints')
        if historical[right['pts_us']]!=f+1:raise ValueError('sources historiques non consécutives')
        t=mid['source_identity'][2]/mid['source_identity'][3];m=affine(rows[f]);pa=moved(cumulative[f],anchor);pb=moved(m,pa);pt=moved(fractional(m,t),pa)
        mask=np.fromfile(HIST/'masks'/f'{f:03}.mask',np.uint8).reshape(2,34,60)[0]>0
        owner=sample(mask.astype(float),pa/16-.5)>=.999  # ancien masque coarse ; pas oracle d'acteur
        valid=np.ones_like(owner)
        for p in (pa,pb,pt):valid&=(p[0]>=.5/SCALE)&(p[0]<(DISPLAY_W-.5)/SCALE)&(p[1]>=.5/SCALE)&(p[1]<(DISPLAY_H-.5)/SCALE)
        if not valid.all():raise ValueError('ROI transportée hors cadre')
        read=lambda arm,record:rgb(campaign/arm.upper()/'frames'/record[arm]['file'])
        sa=sample(read('a',left),pa*SCALE-.5);sb=sample(read('a',right),pb*SCALE-.5)
        off=read('a',mid);on=read('b',mid);a=sample(off,pt*SCALE-.5);b=sample(on,pt*SCALE-.5);g=(1-t)*sa+t*sb
        textures={name:texture(im) for name,im in [('left',sa),('right',sb),('off',a),('on',b),('G',g)]}
        alt={arm:{k:textures[arm][k]-.5*(textures['left'][k]+textures['right'][k]) for k in textures[arm]} for arm in ('off','on')}
        delta=abs(on.astype(np.int16)-off).max(axis=2)
        # Rejeu de la formule Y4–12 sur des sources affichées déjà transportées, pas une parité CUDA.
        # Il sert seulement à distinguer le mélange de deux phases du rendu géométrique pur.
        d_y=abs((sa-sb)@BT709); alpha=np.clip(1-(d_y-4)/8,0,1); mix=a+alpha[...,None]*(g-a)
        delta_proxy=((mix-a)@BT709)[owner];delta_real=((b-a)@BT709)[owner]
        proxy={'alpha_zero':float((alpha[owner]==0).mean()),'alpha_full':float((alpha[owner]==1).mean()),
               'alpha_partial':float(((alpha[owner]>0)&(alpha[owner]<1)).mean()),
               'texture':texture(mix),'mean_maxRGB_error_to_ON':float(abs(mix-b).max(axis=2)[owner].mean()),
               'delta_corr_to_ON':float(np.corrcoef(delta_proxy,delta_real)[0,1]) if np.std(delta_proxy)>0 and np.std(delta_real)>0 else None}
        if idx in selected:proxy_rows.append((mid['pts_us'],[sa,a,b,mix,g,sb]))
        metrics.append({'pts_us':mid['pts_us'],'historical_pair':f,'secondary':idx in selected,
                        'display_roi_bbox':[(float(pt[0].min()*SCALE-.5),float(pt[1].min()*SCALE-.5)),(float(pt[0].max()*SCALE-.5),float(pt[1].max()*SCALE-.5))],
                        'historical_A_mask_share':float(owner.mean()),'source_closure_maxRGB':count_metrics(abs(sa-sb).max(axis=2)[owner]),
                        'texture_on_full_transported_roi':textures,'alternance_mid_minus_endpoint_average':alt,
                        'G_proxy_error_RGB':{name:count_metrics(abs(im-g).max(axis=2)[owner]) for name,im in [('off',a),('on',b)]},
                        'G_proxy_phase':{'off':phase(a,g),'on':phase(b,g)},'transported_roi_delta_maxRGB':count_metrics(abs(a-b).max(axis=2)[owner]),
                        'Y4_12_mixture_proxy':proxy,
                        'screen_delta_far_left':count_metrics(delta[570:710,:400]),
                        'screen_delta_near_silhouette_band_not_actor_mask':count_metrics(delta[560:710,440:760]),
                        'screen_delta_right':count_metrics(delta[570:710,760:1200])})
    output.write_text(json.dumps({'scope':'composition-only; historique A et ROI matière, proxy affichage non oracle',
                                  'groups':aggregate,'transitions':transitions,'trace':admitted,'anchor_roi':ANCHOR,
                                  'metrics':metrics},ensure_ascii=False,indent=2)+'\n')
    if proxy_rows:
        # Zoom nearest x2 pour inspection des motifs, métriques calculées avant ce zoom.
        w,h=2*(x1-x0),2*(y1-y0);labels=('Source A transportée','OFF réel','ON réel','Proxy micro-alpha Y4-12','G pur proxy','Source B transportée')
        montage=Image.new('RGB',(w*len(labels),(h+24)*len(proxy_rows)),'#111111');draw=ImageDraw.Draw(montage)
        for i,(pts,images) in enumerate(proxy_rows):
            for j,(label,im) in enumerate(zip(labels,images)):
                tile=Image.fromarray(np.clip(np.rint(im),0,255).astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST)
                montage.paste(tile,(w*j,(h+24)*i+24));draw.text((w*j+3,(h+24)*i+3),f'{label} {pts}',fill='white')
        montage.save(output.with_name('raccord-material-proxy.png'))
    print('paires choisies:',len(metrics),'transitions:',transitions)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.campaign,a.out)
