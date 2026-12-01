// Référence planaire, une sortie par fil. Les macros sont déduites du nœud ONNX identifié.
// Tensor Core, Winograd et épilogues fusionnés sont hors périmètre de cette sonde compilateur.
[[vk::binding(0, 0)]] StructuredBuffer<half> input_values;
[[vk::binding(1, 0)]] StructuredBuffer<half> weights;
[[vk::binding(2, 0)]] StructuredBuffer<half> bias;
[[vk::binding(3, 0)]] RWStructuredBuffer<half> output_values;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID) {
    uint index = dispatch_id.x + dispatch_id.y * (256u * 65535u);
    if (index >= BATCH * OC * OH * OW)
        return;

    int ox = int(index % OW);
    int oy = int((index / OW) % OH);
    int oc = int((index / (OW * OH)) % OC);
    int batch = int(index / (OW * OH * OC));
    int group = oc / (OC / GROUPS);
    int first_ic = group * (IC / GROUPS);
    precise float result = float(bias[oc]);

    for (int c = 0; c < IC / GROUPS; ++c) {
        int ic = first_ic + c;
        for (int ky = 0; ky < KH; ++ky) {
            for (int kx = 0; kx < KW; ++kx) {
#if TRANSPOSED
                int iy_undivided = oy + PAD_Y - ky * DILATION_Y;
                int ix_undivided = ox + PAD_X - kx * DILATION_X;
                if (iy_undivided % STRIDE_Y != 0 || ix_undivided % STRIDE_X != 0)
                    continue;
                int iy = iy_undivided / STRIDE_Y;
                int ix = ix_undivided / STRIDE_X;
                int coeff = ((ic * (OC / GROUPS) + oc % (OC / GROUPS)) * KH + ky) * KW + kx;
#else
                int iy = oy * STRIDE_Y - PAD_Y + ky * DILATION_Y;
                int ix = ox * STRIDE_X - PAD_X + kx * DILATION_X;
                int coeff = ((oc * (IC / GROUPS) + c) * KH + ky) * KW + kx;
#endif
                if (iy < 0 || iy >= IH || ix < 0 || ix >= IW)
                    continue;
                int source = ((batch * IC + ic) * IH + iy) * IW + ix;
                result += float(input_values[source]) * float(weights[coeff]);
            }
        }
    }
    output_values[index] = half(result);
}
