// Produits float16 par paires à somme float (Target::f16_dot2, KIRARI_CONV_DOT2) : deux produits de float16,
// exacts en float, ajoutés à une somme float, en une instruction (v_dot2_f32_f16 de RDNA 2 et suivantes).
// Partagé par net_conv.glsl (direct et tuiles) et net_conv_wino.glsl.
#ifndef KIRARI_NET_DOT2_GLSL
#define KIRARI_NET_DOT2_GLSL
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifdef KIRARI_DOT2_GLSL
// En GLSL ordinaire : le compilateur d'AMD (LLPC de Radeon GPU Analyzer 2.15, RDNA 3) en fait un
// v_dot2acc_f32_f16 ; ACO non (des v_fma_mix_f32).
float fdot2_mix(f16vec2 a, f16vec2 b, float acc) {
  return fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc));
}
#else
#extension GL_EXT_spirv_intrinsics : require
// OpFDot2MixAcc32VALVE (SPV_VALVE_mixed_float_dot_product, capacité DotProductFloat16AccFloat32VALVE) : la même
// opération, par GL_EXT_spirv_intrinsics. RADV la traduit en v_dot2_f32_f16 (Mesa 26.3.1, vtn_alu.c puis
// aco_select_nir_alu.cpp).
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#endif

// a · w (paires float16, le canal pair en moitié basse) ajoutés aux sommes des 4 sorties.
vec4 dot2_quad(f16vec2 a, uvec4 w, vec4 acc) {
  return vec4(fdot2_mix(a, unpackFloat2x16(w.x), acc.x), fdot2_mix(a, unpackFloat2x16(w.y), acc.y),
              fdot2_mix(a, unpackFloat2x16(w.z), acc.z), fdot2_mix(a, unpackFloat2x16(w.w), acc.w));
}
#endif  // KIRARI_NET_DOT2_GLSL
