"""Reconstruction CPU locale de l'artefact ON003 au PTS exact, sources SPAN FP32.

Le RIFE OFF est une capture affichée 2560x1440 ; son agrandissement à la
grille interne 3840x2160 est un témoin approché, pas une parité GPU.
On compare des deltas (aucun filtre sur OFF si la garde est nulle).
"""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path.cwd()/'tools/bench/qualite/scene_secondary_spike'))
from guard import cubic,bilinear

ROOT=Path('/tmp/nia-decor/deux-locaux/span-grillage')
CAPS=Path('build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/fraction-1266-20261128')
BT709=np.array([.2126,.7152,.0722])


def resize_float(rgb,w,h,mode):
    return np.stack([np.asarray(Image.fromarray(rgb[:,:,c].astype(np.float32)).resize((w,h),resample=mode),float) for c in range(rgb.shape[2])],axis=-1)


def map_points(x,y,model,t):
    c=model;lin=np.array([[1+c[1]/480,c[2]/480],[c[4]/480,1+c[5]/480]])
    offset=np.array([c[0],c[3]])-(lin-np.eye(2))@np.array([480,270]);m=np.eye(2)+t*(lin-np.eye(2));back=np.linalg.inv(m)
    q=np.stack([(x.ravel()+.5)/4,(y.ravel()+.5)/4]);a=back@(q-t*offset[:,None]);b=lin@a+offset[:,None]
    return (4*a-.5).reshape(2,*x.shape),(4*b-.5).reshape(2,*x.shape)


def sample(rgb,q):
    x,y=q
    return np.stack([cubic(rgb[:,:,c],x,y) for c in range(3)],axis=-1)


def minimum_filter(alpha,r):
    """Ne peut qu'abaisser l'opacité : jamais de détente de garde."""
    z=np.pad(alpha,((r,r),(r,r)),mode='edge');out=np.ones_like(alpha)
    for dy in range(2*r+1):
        for dx in range(2*r+1):out=np.minimum(out,z[dy:dy+alpha.shape[0],dx:dx+alpha.shape[1]])
    return out


def conservative_blocks(alpha,size,x0,y0):
    out=np.zeros_like(alpha);h,w=alpha.shape
    for gy in range(y0//size,(y0+h+size-1)//size):
        for gx in range(x0//size,(x0+w+size-1)//size):
            x=max(0,gx*size-x0);xx=min(w,(gx+1)*size-x0);y=max(0,gy*size-y0);yy=min(h,(gy+1)*size-y0)
            if x<xx and y<yy:out[y:yy,x:xx]=float(alpha[y:yy,x:xx].min())
    return out


def texture_stats(im):
    y=im@BT709;v=y-y.mean();h,w=y.shape
    # Période horizontale observée ≈19.75 pixels dans la capture 2560.
    yy,xx=np.mgrid[:h,:w-22];q=bilinear(y,xx+19.75,yy)
    p=y[:,:w-22];period=float(np.mean(abs(p-q)));corr=float(np.corrcoef(p.ravel(),q.ravel())[0,1])
    lap=4*y[1:-1,1:-1]-y[1:-1,2:]-y[1:-1,:-2]-y[2:,1:-1]-y[:-2,1:-1]
    fft=abs(np.fft.rfft2(v*np.hanning(h)[:,None]*np.hanning(w)[None,:]))**2
    fy=np.fft.fftfreq(h)[:,None];fx=np.fft.rfftfreq(w)[None,:];rad=np.sqrt(fx*fx+fy*fy)
    return dict(period_mae=period,period_corr=corr,lap_rms=float(np.sqrt(np.mean(lap**2))),highfreq_energy=float(fft[rad>.22].sum()/fft.sum()*100))


def alpha_stats(a):
    return {'mean':float(a.mean()),'zero':float((a<=1e-6).mean()),'one':float((a>=1-1e-6).mean()),
            'transition':float((np.mean(abs(np.diff(a,axis=0)))+np.mean(abs(np.diff(a,axis=1))))*.5)}


def main():
    # Gauche du grillage, aucun texte ou sujet. Alignement 3840:2560 =3:2.
    sx0,sx1,sy0,sy1=120,420,1140,1340;x0,x1,y0,y1=180,630,1710,2010
    xw,yh=x1-x0,y1-y0;sw,sh=sx1-sx0,sy1-sy0
    off=np.asarray(Image.open(CAPS/'off-003.ppm'),float)[sy0:sy1,sx0:sx1]
    on=np.asarray(Image.open(CAPS/'on-003.ppm'),float)[sy0:sy1,sx0:sx1]
    # Crop input SPAN (x0=0,y0=704), ressort x0=0,y0=1408. Sorties FP32, valeurs brutes.
    a=np.load(ROOT/'f37-span.npy')*255;b=np.load(ROOT/'f38-span.npy')*255
    rows=np.genfromtxt('/tmp/nia-decor/masque-fin/baseline/ref.tsv',names=True,delimiter='\t');model=[rows[37][f'm{k}'] for k in range(6)]
    t=5/7;yy,xx=np.mgrid[y0:y1,x0:x1];qa,qb=map_points(xx,yy,model,t);qa[1]-=1408;qb[1]-=1408
    wa,wb=sample(a,qa),sample(b,qb);g=(1-t)*wa+t*wb
    delta=wa-wb;d=abs(delta@BT709);dmax=np.max(abs(delta),axis=-1)
    alpha=np.clip(1-(d-4)/8,0,1);rgb_alpha=np.clip(1-(dmax-4)/8,0,1)
    off4=resize_float(off,xw,yh,Image.Resampling.BICUBIC)
    alphas={'garde_pixel':alpha,'garde_rgb_pixel':rgb_alpha,'min3':minimum_filter(alpha,1),'min5':minimum_filter(alpha,2),
            'min9':minimum_filter(alpha,4),'min17':minimum_filter(alpha,8),'tuile16':conservative_blocks(alpha,16,x0,y0),
            'tuile64':conservative_blocks(alpha,64,x0,y0),'affine_sans_garde':np.ones_like(alpha)}
    for name,m in alphas.items():
        if name!='affine_sans_garde':assert np.all(m<=alpha+1e-8)
    actual_delta=on-off;stats={'capture_OFF':texture_stats(off),'capture_ON':texture_stats(on),'alphas':{k:alpha_stats(v) for k,v in alphas.items()},'variants':{},'capture_delta_y_mae':float(np.mean(abs(actual_delta@BT709)))}
    frames={'OFF':off,'ON':on}
    for name,m in alphas.items():
        # Le terme en delta préserve OFF exactement si la garde coupe toute la zone.
        pred=np.clip(off+resize_float(np.clip(off4+m[:,:,None]*(g-off4),0,255)-off4,sw,sh,Image.Resampling.LANCZOS),0,255)
        frames[name]=pred
        pd=(pred-off)@BT709;od=actual_delta@BT709
        stats['variants'][name]={**texture_stats(pred),'delta_y_mae':float(np.mean(abs(pd))),'on_y_mae':float(np.mean(abs((pred-on)@BT709))),
            'delta_corr_with_ON':float(np.corrcoef(pd.ravel(),od.ravel())[0,1]) if np.std(pd)>1e-8 else 0.0}
    for name,source in [('A_seul',wa),('B_seul',wb),('G_affine',g)]:
        pred=np.clip(resize_float(source,sw,sh,Image.Resampling.LANCZOS),0,255);frames[name]=pred;stats['variants'][name]=texture_stats(pred)
    (ROOT/'composition.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2),flush=True)
    order=['OFF','ON','garde_pixel','affine_sans_garde','min5','min17','A_seul','B_seul','G_affine']
    preview=Image.new('RGB',(3*sw,3*(sh+20)));draw=ImageDraw.Draw(preview)
    for i,key in enumerate(order):
        px,py=(i%3)*sw,(i//3)*(sh+20);preview.paste(Image.fromarray(np.clip(frames[key],0,255).astype(np.uint8)),(px,py+20));draw.text((px+4,py+3),key,fill='white')
    preview.save(ROOT/'comparaison.png')


if __name__=='__main__':main()
