// Tuiles 2D + halo réutilisé, même pavage logique que le candidat HALO GLSL Kirari.
// La variante Slang n'est pas un port optimisé complet : staging scalaire half, sans ping-pong.
using namespace linalg;
#ifndef CHANNELS
#define CHANNELS 16
#endif
#ifndef KC
#define KC 16
#endif
#ifndef ACC16
#define ACC16 0
#endif
#ifndef RIFE_EPILOGUE
#define RIFE_EPILOGUE 0
#endif
#if RIFE_EPILOGUE && ACC16
#error RIFE requiert sommes FP32
#endif
static const uint Cn=CHANNELS, NT=CHANNELS/16;
static const uint WG=128, SGS=32, SG=4, TM=2, ROWS=8, HWID=18, HROWS=10;
#if ACC16
typealias Acc=half;
#else
typealias Acc=float;
#endif
typealias A=CoopMat<half,MemoryScope.Subgroup,16,16,CoopMatMatrixUse.MatrixA>;
typealias B=CoopMat<half,MemoryScope.Subgroup,16,16,CoopMatMatrixUse.MatrixB>;
typealias C=CoopMat<Acc,MemoryScope.Subgroup,16,16,CoopMatMatrixUse.MatrixAccumulator>;
[[vk::binding(0,0)]] StructuredBuffer<half> image;
// Même pack de poids que GLSL matrix_weights : [tap][ci][co].
[[vk::binding(1,0)]] StructuredBuffer<half> weights;
[[vk::binding(2,0)]] StructuredBuffer<float> bias;
[[vk::binding(3,0)]] RWStructuredBuffer<half> output;
struct Size{uint width;uint height;};
[[vk::push_constant]] ConstantBuffer<Size> size;
groupshared half halo[HROWS*HWID*KC];
groupshared Acc result[SG*16*16];

[shader("compute")]
[numthreads(WG,1,1)]
void main(uint3 group:SV_GroupID,uint tid:SV_GroupIndex){
    // Ada : quatre sous-groupes de 32 contigus, vérifiés par le lanceur.
    uint lane=WaveGetLaneIndex();
    uint sg=WaveReadLaneFirst(tid)/SGS;
    C accum[TM*NT];
    [unroll] for(uint i=0;i<TM*NT;++i)accum[i]=C(Acc(0));
    for(uint chunk=0;chunk<Cn;chunk+=KC){
        for(uint i=tid;i<HROWS*HWID*KC;i+=WG){
            uint pix=i/KC;
            int sx=int(group.x*16+pix%HWID)-1;
            int sy=int(group.y*ROWS+pix/HWID)-1;
            half v=half(0);
            if(sx>=0&&sy>=0&&sx<int(size.width)&&sy<int(size.height))
                v=image[(uint(sy)*size.width+uint(sx))*Cn+chunk+i%KC];
            halo[i]=v;
        }
        GroupMemoryBarrierWithGroupSync();
        for(uint tap=0;tap<9;++tap){
            [unroll] for(uint k=0;k<KC;k+=16){
                A a[TM];
                [unroll] for(uint t=0;t<TM;++t){
                    uint hp=(sg*TM+t+tap/3)*HWID+tap%3;
                    a[t]=A.Load<CoopMatMatrixLayout.RowMajor>(halo,hp*KC+k,KC);
                }
                [unroll] for(uint j=0;j<NT;++j){
                    B b=B.Load<CoopMatMatrixLayout.RowMajor>(weights,(tap*Cn+chunk+k)*Cn+j*16,Cn);
                    [unroll] for(uint t=0;t<TM;++t)
                        accum[t*NT+j]=coopMatMulAdd<Acc,false>(a[t],b,accum[t*NT+j]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for(uint t=0;t<TM;++t){
        [unroll] for(uint j=0;j<NT;++j){
            accum[t*NT+j].Store<CoopMatMatrixLayout.RowMajor>(result,sg*256,16);
            GroupMemoryBarrierWithGroupSync();
            for(uint i=lane;i<256;i+=SGS){
                uint x=group.x*16+i/16,y=group.y*ROWS+sg*TM+t,co=j*16+i%16;
                if(x>=size.width||y>=size.height)continue;
                float v=float(result[sg*256+i]);
#if ACC16
                v=isnan(v)?0.0f:clamp(v,-65504.0f,65504.0f);
#endif
                v+=bias[co];
#if RIFE_EPILOGUE
                half rounded=half(clamp(v,-65504.0f,65504.0f));
                output[(y*size.width+x)*Cn+co]=rounded<half(0)?half(float(rounded)*0.20000000298023224f):rounded;
#else
                output[(y*size.width+x)*Cn+co]=half(clamp(v,0.0f,65504.0f));
#endif
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
