// Sonde API Slang indépendante : Conv 3x3 HWC, W[CO][KY][KX][CI] FP16.
// Une tuile M16 N16 K16 par sous-groupe de 32. Le port optimisé réutilisera le halo
// entre tuiles de sortie ; ce fichier ne cherche pas le meilleur débit.
using namespace linalg;
#ifndef CHANNELS
#define CHANNELS 16
#endif
#ifndef ACC16
#define ACC16 0
#endif
#ifndef RIFE_EPILOGUE
#define RIFE_EPILOGUE 0
#endif
#if RIFE_EPILOGUE && ACC16
#error RIFE encodeur exige des sommes FP32
#endif
static const uint Cn = CHANNELS;
static const uint D = 16;
#if ACC16
typealias Acc = half;
#else
typealias Acc = float;
#endif
typealias A = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixA>;
typealias B = CoopMat<half, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixB>;
typealias C = CoopMat<Acc, MemoryScope.Subgroup, D, D, CoopMatMatrixUse.MatrixAccumulator>;

[[vk::binding(0, 0)]] StructuredBuffer<half> image;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<float> bias;
[[vk::binding(3, 0)]] RWStructuredBuffer<half> output;
struct Size { uint width; uint height; };
[[vk::push_constant]] ConstantBuffer<Size> size;
groupshared half columns[D*D];
groupshared Acc result[D*D];

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    // Les tuiles couvrent les positions aplaties (X) et les blocs de 16 CO (Y).
    // Le futur lanceur doit vérifier subgroup=32 et la forme exacte CoopMat de la carte.
    const uint count = size.width*size.height;
    const uint first = group.x*D, co0 = group.y*D;
    C acc = C(Acc(0));
    for (uint tap = 0; tap < 9; ++tap)
        for (uint k = 0; k < Cn; k += D)
        {
            for (uint i = tid; i < D*D; i += 32)
            {
                const uint p = first + i/D, ci = k + i%D;
                const int sx = int(p%size.width)+int(tap%3)-1;
                const int sy = int(p/size.width)+int(tap/3)-1;
                half v = half(0);
                if (p < count && sx >= 0 && sy >= 0 && sx < int(size.width) && sy < int(size.height))
                    v = image[(uint(sy)*size.width+uint(sx))*Cn+ci];
                columns[i] = v;
            }
            GroupMemoryBarrierWithGroupSync();
            const A a = A.Load<CoopMatMatrixLayout.RowMajor>(columns, 0, D);
            const B b = B.Load<CoopMatMatrixLayout.ColumnMajor>(weights, co0*9*Cn+tap*Cn+k, 9*Cn);
            acc = coopMatMulAdd<Acc, false>(a,b,acc);
            GroupMemoryBarrierWithGroupSync();
        }
    acc.Store<CoopMatMatrixLayout.RowMajor>(result, 0, D);
    GroupMemoryBarrierWithGroupSync();
    for (uint i = tid; i < D*D; i += 32)
    {
        const uint p = first + i/D, co = co0 + i%D;
        if (p >= count || co >= Cn) continue;
        float v = float(result[i]);
#if ACC16
        // Convention SPAN native : somme non finie bornée avant ajout du biais.
        // La sonde n'a pas encore le télémètre de débordement ni le repli production.
        v = isnan(v) ? 0.0f : clamp(v, -65504.0f, 65504.0f);
#endif
        v += bias[co];
#if RIFE_EPILOGUE
        half rounded = half(clamp(v, -65504.0f, 65504.0f));
        output[p*Cn+co] = rounded < half(0) ? half(float(rounded)*0.20000000298023224f) : rounded;
#else
        // Première convolution ReLU du corps SPAN. Ce n'est pas la porte tanh du bloc.
        output[p*Cn+co] = half(clamp(v, 0.0f, 65504.0f));
#endif
    }
}
