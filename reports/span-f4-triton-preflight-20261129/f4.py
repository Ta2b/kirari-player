"""F(4×4,3×3) sur bande HWC64 : V une seule fois par tuile/canal."""
import triton
import triton.language as tl


@triton.jit
def bt(a,b,c,d,e,f):
    s=e-4.*c
    t=d-4.*b
    u=e-c
    v=2.*(d-b)
    return 4.*a-5.*c+e,s+t,s-t,u+v,u-v,4.*b-5.*d+f


@triton.jit
def load1(X,x,y,c,ok,W:tl.constexpr,H:tl.constexpr):
    mask=ok & (x>=0) & (x<W) & (y>=0) & (y<H)
    return tl.load(X+(y*W+x)[:,None]*64+c[None,:],mask[:,None],0.).to(tl.float32)


@triton.jit
def read_row(X,x,y,c,ok,W:tl.constexpr,H:tl.constexpr):
    a=load1(X,x,y,c,ok,W,H)
    b=load1(X,x+1,y,c,ok,W,H)
    d=load1(X,x+2,y,c,ok,W,H)
    e=load1(X,x+3,y,c,ok,W,H)
    f=load1(X,x+4,y,c,ok,W,H)
    g=load1(X,x+5,y,c,ok,W,H)
    return bt(a,b,d,e,f,g)


@triton.jit
def input_transform(X,V,start,active,W:tl.constexpr,H:tl.constexpr,CAP:tl.constexpr,
                    BT:tl.constexpr,BC:tl.constexpr):
    t=tl.program_id(0)*BT+tl.arange(0,BT)
    c=tl.program_id(1)*BC+tl.arange(0,BC)
    tile=start+t
    TW:tl.constexpr=triton.cdiv(W,4)
    x=(tile%TW)*4-1
    y=(tile//TW)*4-1
    ok=t<active
    # Six lignes chargées UNE fois chacune, puis les six phases horizontales.
    r0=read_row(X,x,y+0,c,ok,W,H)
    r1=read_row(X,x,y+1,c,ok,W,H)
    r2=read_row(X,x,y+2,c,ok,W,H)
    r3=read_row(X,x,y+3,c,ok,W,H)
    r4=read_row(X,x,y+4,c,ok,W,H)
    r5=read_row(X,x,y+5,c,ok,W,H)
    for q in tl.static_range(6):
        col=bt(r0[q],r1[q],r2[q],r3[q],r4[q],r5[q])
        for p in tl.static_range(6):
            tl.store(V+((p*6+q)*CAP+t[:,None])*64+c[None,:],col[p].to(tl.float16),ok[:,None])


@triton.jit
def phase_mma(V,U,M,active,CAP:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    phase=tl.program_id(2)
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    j=tl.program_id(1)*BN+tl.arange(0,BN)
    acc=tl.full((BM,BN),0.,tl.float16)
    # Oracle: 16 produits en somme FP32, puis arrondi FP16 après chaque pas.
    for group in tl.static_range(4):
        k=group*16+tl.arange(0,16)
        v=tl.load(V+((phase*CAP+i[:,None])*64+k[None,:]),(i<active)[:,None],0.)
        u=tl.load(U+(phase*64+k[:,None])*64+j[None,:])
        step=tl.dot(v,u,out_dtype=tl.float32)
        acc=(acc.to(tl.float32)+step).to(tl.float16)
    tl.store(M+(phase*CAP+i[:,None])*64+j[None,:],acc,(i<active)[:,None])


@triton.jit
def at(a,b,c,d,e,f):
    s=b+c
    t=b-c
    u=d+e
    v=d-e
    return a+s+u,t+2.*v,s+4.*u,t+8.*v+f


@triton.jit
def read_phase(M,t,c,active,PHASE:tl.constexpr,CAP:tl.constexpr):
    return tl.load(M+(PHASE*CAP+t[:,None])*64+c[None,:],(t<active)[:,None],0.).to(tl.float32)


@triton.jit
def read_m_row(M,t,c,active,P:tl.constexpr,CAP:tl.constexpr):
    return at(read_phase(M,t,c,active,P*6+0,CAP),read_phase(M,t,c,active,P*6+1,CAP),
              read_phase(M,t,c,active,P*6+2,CAP),read_phase(M,t,c,active,P*6+3,CAP),
              read_phase(M,t,c,active,P*6+4,CAP),read_phase(M,t,c,active,P*6+5,CAP))


@triton.jit
def output_transform(M,B,Y,start,active,W:tl.constexpr,H:tl.constexpr,CAP:tl.constexpr,
                     BT:tl.constexpr,BC:tl.constexpr,RELU:tl.constexpr):
    t=tl.program_id(0)*BT+tl.arange(0,BT)
    c=tl.program_id(1)*BC+tl.arange(0,BC)
    tile=start+t
    TW:tl.constexpr=triton.cdiv(W,4)
    x=(tile%TW)*4
    y=(tile//TW)*4
    r0=read_m_row(M,t,c,active,0,CAP)
    r1=read_m_row(M,t,c,active,1,CAP)
    r2=read_m_row(M,t,c,active,2,CAP)
    r3=read_m_row(M,t,c,active,3,CAP)
    r4=read_m_row(M,t,c,active,4,CAP)
    r5=read_m_row(M,t,c,active,5,CAP)
    bias=tl.load(B+c)
    for j in tl.static_range(4):
        col=at(r0[j],r1[j],r2[j],r3[j],r4[j],r5[j])
        for i in tl.static_range(4):
            # Frontière d'arrondi du CUDA Winograd existant avant le biais.
            value=tl.clamp(col[i],-65504.,65504.).to(tl.float16).to(tl.float32)+bias[None,:]
            if RELU:
                value=tl.maximum(value,0.)
            value=tl.clamp(value,-65504.,65504.).to(tl.float16)
            valid=(t<active)&(x+j<W)&(y+i<H)
            tl.store(Y+((y+i)*W+x+j)[:,None]*64+c[None,:],value,valid[:,None])
