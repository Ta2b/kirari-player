"""CPU-only attribution du X2 22x18-half-planar rouge. Aucun changement d'oracle."""
import hashlib
import itertools
import json
import functools

import numpy as np
import blocks_fixture as b

F=np.float32
TARGET='994471e142f78c32a5bab1e34b1f151d74f213bef72a9f31972e87b609db3373'


def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def ratios(n,m):
    r=F(n)/F(m);items=[('division',r),('recip_mul',F(n)*F(F(1)/F(m)))]
    for sign in (-1,1):
        cur=r
        for i in range(1,4):
            cur=np.nextafter(cur,F(np.inf if sign>0 else -np.inf));items.append((f'{sign*i:+}ulp',cur))
    unique={}
    for k,v in items:unique.setdefault(int(v.view(np.uint32)),(k,v))
    return list(unique.values())


def fma(a,b,c):return (np.asarray(a,dtype=np.float64)*np.asarray(b,dtype=np.float64)+np.asarray(c,dtype=np.float64)).astype(F)


def resize(v,h,w,rx,ry,coord_fma=False,row_fma=0,last_fma=0):
    def axis(n,m,r):
        pos=np.arange(m,dtype=F)+F(.5);q=fma(pos,r,F(-.5)) if coord_fma else pos*r-F(.5)
        q=np.clip(q,F(0),F(n-1));a=q.astype(np.int64)
        return a,np.minimum(a+1,n-1),q-a.astype(F)
    def lerp(a,b,w,m):
        if m==1:return fma(b,w,a*(F(1)-w))
        if m==2:return fma(a,F(1)-w,b*w)
        return a*(F(1)-w)+b*w
    y0,y1,wy=axis(v.shape[-2],h,ry);x0,x1,wx=axis(v.shape[-1],w,rx)
    a=v[...,y0[:,None],x0];b=v[...,y0[:,None],x1];c=v[...,y1[:,None],x0];d=v[...,y1[:,None],x1]
    return lerp(lerp(a,b,wx,row_fma),lerp(c,d,wx,row_fma),wy[:,None],last_fma)


def main():
    w,h=22,18;s,p,z,ref,_=b.fixture(w,h,True,False,2);off=int(s[6]);lw,lh=int(s[12]),int(s[15]);prev_w,prev_h=int(s[11]),int(s[14]);yw,yh=int(s[17]),int(s[20]);n=6*26*lw*lh
    assert digest(ref)=='97518bee1e37989a85b3bd97f5c3f77ec00d6a72390d478e64e59c649e714945'
    current=ref[off:off+n].view('<f2').reshape(6,26,lh,lw).copy();base=current.view('<u2')
    x1=z[int(s[5]):int(s[5])+6*26*prev_w*prev_h].view('<f2').reshape(6,26,prev_h,prev_w)
    y1=z[int(s[8]):int(s[8])+6*11*yw*yh].view('<f2').reshape(6,11,yh,yw).astype(F)
    supports=np.stack([b.pyramid(r,2,lw,lh) for r in b.frame_ids])
    def finish(data):
        x=current.copy();flows=(F(2)*data[:,:2]).astype('<f2');x[:,24:26]=flows;x[:,15:24]=data[:,2:].astype('<f2')
        for k in range(6):
            moved,_=b.warp(supports[k],flows[k]);x[k,3:6]=moved[:3];x[k,10:14]=moved[3:]
        return x.view('<u2')
    def prev(rx,ry,mode=(False,0,0)):
        a=resize(y1,prev_h,prev_w,rx,ry,*mode);a[:,:2]+=x1[:,24:26].astype(F);return a
    baseline=prev(F(yw)/F(prev_w),F(yh)/F(prev_h))
    assert np.array_equal(finish(resize(baseline,lh,lw,F(prev_w)/F(lw),F(prev_h)/F(lh))),base)
    tested=0;max_bad=0;match=[];bad_dist={}
    for (ax,rx),(ay,ry),(bx,sx),(by,sy) in itertools.product(ratios(yw,prev_w),ratios(yh,prev_h),ratios(prev_w,lw),ratios(prev_h,lh)):
        x=finish(resize(prev(rx,ry),lh,lw,sx,sy));bad=int(np.count_nonzero(x!=base));max_bad=max(max_bad,bad);bad_dist[bad]=bad_dist.get(bad,0)+1
        if bad!=233:continue
        result=ref.copy();result[off:off+n]=x.ravel();tested+=1
        if digest(result)==TARGET:match.append((ax,ay,bx,by))
    print('ratios only',len(bad_dist),'different mismatch counts','max',max_bad,'233 candidates',tested,'hash matches',match,flush=True)
    modes=list(itertools.product((False,True),range(3),range(3)))
    for ia,ib in itertools.product(modes,modes):
        x=finish(resize(prev(F(yw)/F(prev_w),F(yh)/F(prev_h),ia),lh,lw,F(prev_w)/F(lw),F(prev_h)/F(lh),*ib));bad=int(np.count_nonzero(x!=base))
        max_bad=max(max_bad,bad)
        if bad==233:
            result=ref.copy();result[off:off+n]=x.ravel();tested+=1
            if digest(result)==TARGET:match.append((ia,ib))
    print('with exact ratio FMA','max',max_bad,'tested233',tested,'matches',match,flush=True)

    def report(name,codes):
        result=ref.copy();result[off:off+n]=codes.ravel();bad=int(np.count_nonzero(result!=ref));sha=digest(result)
        print(name,'bad',bad,'sha',sha,'matches',sha==TARGET)
    rx,ry,sx,sy=F(yw)/F(prev_w),F(yh)/F(prev_h),F(prev_w)/F(lw),F(prev_h)/F(lh)
    first=resize(y1,prev_h,prev_w,rx,ry);old=x1[:,24:26].astype(F)
    def second(v):return resize(v,lh,lw,sx,sy)
    for name,a in [('no-residual',first.copy()),('round-first',first.astype('<f2').astype(F)),('double-residual',first.copy()),('half-residual',first.copy())]:
        if name=='round-first':a[:,:2]+=old
        if name=='double-residual':a[:,:2]+=F(2)*old
        if name=='half-residual':a[:,:2]+=F(.5)*old
        report(name,finish(second(a)))
    report('round-first-plus-residual',finish(second(baseline.astype('<f2').astype(F))))
    deferred=second(first);deferred[:,:2]+=second(old);report('residual-after-second',finish(deferred))
    normal=second(baseline);normal_f=normal[:,:2];flow=(F(2)*normal_f).astype('<f2')
    def warp_variant(source,flow,mode):
        _,h,w=source.shape;yy,xx=np.indices((h,w),dtype=F)
        px=np.clip(xx+flow[0].astype(F),-2,w+1);py=np.clip(yy+flow[1].astype(F),-2,h+1)
        x0=np.floor(px).astype(np.int64);y0=np.floor(py).astype(np.int64);wx=px-x0.astype(F);wy=py-y0.astype(F)
        values=[];weights=[]
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x=x0+dx;y=y0+dy;valid=(x>=0)&(x<w)&(y>=0)&(y<h)
            value=np.where(valid,source[:,np.clip(y,0,h-1),np.clip(x,0,w-1)].astype(F),F(0))
            weight=(wx if dx else F(1)-wx)*(wy if dy else F(1)-wy)
            values.append(value);weights.append(weight)
        if mode=='separable':
            a=(values[0]*(F(1)-wx)+values[1]*wx);c=(values[2]*(F(1)-wx)+values[3]*wx);return (a*(F(1)-wy)+c*wy).astype('<f2')
        order=range(4) if not isinstance(mode,str) else reversed(range(4));output=np.zeros_like(source,dtype=F)
        for i in order:
            output=fma(values[i],weights[i],output) if not isinstance(mode,str) and mode&(1<<i) else output+values[i]*weights[i]
        return output.astype('<f2')
    for mode in [*range(1,16),'separable','reversed']:
        x=current.copy()
        for k in range(6):
            moved=warp_variant(supports[k],flow[k],mode);x[k,3:6]=moved[:3];x[k,10:14]=moved[3:]
        report('warp '+str(mode),x.view('<u2'))

    # Interprète scalaire des index physiques du GLSL, indépendant de la concat/référence vectorisée.
    def hval(code):return F(np.asarray(code,dtype=np.uint16).view('<f2'))
    def hcode(value):return int(np.asarray(value,dtype='<f2').view('<u2'))
    def width(l):return int(s[10+l])
    def height(l):return int(s[13+l])
    def addr(off,ld,plane,k,c,p):return off+k*ld*plane+c*plane+p
    def pcode(r,l,c,p):return int(packed_flat[r*int(s[0])+int(s[1+l])+c*width(l)*height(l)+p])
    packed_flat=p.ravel()
    @functools.lru_cache(None)
    def axis(p,ni,no):
        ratio=F(ni)/F(no);q=F(np.clip(F(F(F(p)+F(.5))*ratio)-F(.5),F(0),F(ni-1)));a=int(q)
        return a,min(a+1,ni-1),F(q-F(a))
    def lerp(a,b,c,d,x,y):
        a,b,c,d=map(F,(a,b,c,d));wx,wy=x[2],y[2]
        top=F(F(a*F(F(1)-wx))+F(b*wx));bot=F(F(c*F(F(1)-wx))+F(d*wx))
        return F(F(top*F(F(1)-wy))+F(bot*wy))
    @functools.lru_cache(None)
    def prev_at(l,k,c,x,y):
        lw,lh=width(l),height(l);yw,yh=int(s[16+l]),int(s[19+l]);ax,ay=axis(x,yw,lw),axis(y,yh,lh)
        read=lambda xx,yy:hval(z[addr(int(s[7+l]),int(s[25]),yw*yh,k,c,yy*yw+xx)])
        value=lerp(read(ax[0],ay[0]),read(ax[1],ay[0]),read(ax[0],ay[1]),read(ax[1],ay[1]),ax,ay)
        if l==1 and c<2:value=F(value+hval(z[addr(int(s[5]),int(s[23]),lw*lh,k,24+c,y*lw+x)]))
        return value
    @functools.lru_cache(None)
    def previous(l,k,c,x,y):
        ax,ay=axis(x,width(l-1),width(l)),axis(y,height(l-1),height(l));read=lambda xx,yy:prev_at(l-1,k,c,xx,yy)
        return lerp(read(ax[0],ay[0]),read(ax[1],ay[0]),read(ax[0],ay[1]),read(ax[1],ay[1]),ax,ay)
    @functools.lru_cache(None)
    def flow(l,k,c,x,y):return hval(hcode(F(2)*previous(l,k,c,x,y)))
    def warp(l,k,c,x,y):
        w,h=width(l),height(l);px=F(np.clip(F(x)+flow(l,k,0,x,y),-2,w+1));py=F(np.clip(F(y)+flow(l,k,1,x,y),-2,h+1));bx,by=int(np.floor(px)),int(np.floor(py));wx,wy=F(px-F(bx)),F(py-F(by));value=F(0)
        for i in range(4):
            xx,yy=bx+(i&1),by+(i>>1)
            if 0<=xx<w and 0<=yy<h:
                weight=F((wx if i&1 else F(F(1)-wx))*(wy if i>>1 else F(F(1)-wy)))
                value=F(value+F(weight*hval(pcode(b.frame_ids[k],l,c,yy*w+xx))))
        return value
    def one(l,k,c,x,y):
        p=y*width(l)+x
        if c<3:return pcode(3,l,c,p)
        if c<6:return hcode(warp(l,k,c-3,x,y))
        if c<10:return pcode(3,l,c-3,p)
        if c<14:return hcode(warp(l,k,c-7,x,y))
        if c==14:return hcode(b.times[k])
        if c<24:return hcode(previous(l,k,c-13,x,y))
        return hcode(F(2)*previous(l,k,c-24,x,y))
    scalar=ref.copy();out=scalar[off:off+n].reshape(6,26,lh,lw)
    for k,c,y,x in np.ndindex(out.shape):out[k,c,y,x]=one(2,k,c,x,y)
    print('scalar shader physical addressing',digest(scalar),'bad oracle',int(np.count_nonzero(scalar!=ref)),'matches GPU',digest(scalar)==TARGET,flush=True)


if __name__=='__main__':main()
