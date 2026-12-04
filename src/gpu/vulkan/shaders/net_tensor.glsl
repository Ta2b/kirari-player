// Tenseurs des réseaux exécutés par le moteur Vulkan (lower) : rangement, lecture et écriture.
//
// Un tenseur est vu en rang 4 (n, c, h, w), les rangs plus petits alignés à droite. Deux
// dispositions, celles de lower/ir.h : 0 Nchw (ordre ligne), 1 Nhwc16 (canaux en dernier, leur
// nombre arrondi à cp, multiple de 16). Dans la variante « _f16 » (KIRARI_NET_F16), chaque tampon est
// lié deux fois au même binding, en float et en float16_t, et une constante de spécialisation par
// tenseur dit lequel lire : 0 float, 1 float16. Le calcul se fait en float.
// S'inclut en premier, avant toute déclaration : il active une extension.
#ifndef KIRARI_NET_TENSOR_GLSL
#define KIRARI_NET_TENSOR_GLSL

#ifdef KIRARI_NET_F16
#extension GL_EXT_shader_16bit_storage : require
#endif

struct TDesc {
  uint n;
  uint c;
  uint h;
  uint w;
  uint order;  // disposition : 0 Nchw, 1 Nhwc16
  uint cp;
};

uint t_index(TDesc d, uint n, uint c, uint y, uint x) {
  if (d.order == 0u) return ((n * d.c + c) * d.h + y) * d.w + x;
  return ((n * d.h + y) * d.w + x) * d.cp + c;
}

// Indice, dans d (sortie d'un DepthToSpace de blocs b × b, ordre CRD si crd, DCR sinon), de
// l'élément (n, c, y, x) de son entrée de d.c × b² canaux ; b ≤ 1 : t_index(d, n, c, y, x).
uint t_index_space(TDesc d, uint b, bool crd, uint n, uint c, uint y, uint x) {
  if (b <= 1u) return t_index(d, n, c, y, x);
  uint cell = crd ? c % (b * b) : c / d.c;
  uint ch = crd ? c / (b * b) : c % d.c;
  return t_index(d, n, ch, y * b + cell / b, x * b + cell % b);
}

uint t_count(TDesc d) {
  return d.n * d.c * d.h * d.w;
}

// Coordonnées logiques de l'élément i, dans l'ordre de la mémoire de d : écritures contiguës.
uvec4 t_coords(TDesc d, uint i) {
  uvec4 o;  // (n, c, y, x)
  if (d.order == 0u) {
    o.w = i % d.w;
    i /= d.w;
    o.z = i % d.h;
    i /= d.h;
    o.y = i % d.c;
    o.x = i / d.c;
  } else {
    o.y = i % d.c;
    i /= d.c;
    o.w = i % d.w;
    i /= d.w;
    o.z = i % d.h;
    o.x = i / d.h;
  }
  return o;
}

// Indice linéaire d'un groupe de 256 invocations dans une grille 2D (gl_NumWorkGroups.x groupes
// par ligne), pour dépasser la limite de 65535 groupes d'un axe.
uint linear_invocation() {
  return (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256u + gl_LocalInvocationIndex;
}

#ifdef KIRARI_NET_F16
// Conversion en float16 saturée (B49-02) : au-delà de ±65 504, float16_t(v) donne ±Inf, que les couches
// suivantes propagent en NaN ; ici la valeur se plafonne au plus grand float16 fini. Un NaN reste un NaN.
float16_t to_half(float v) { return float16_t(isnan(v) ? v : clamp(v, -65504.0, 65504.0)); }
// to_half par composante, pour les écritures larges (quatre ou huit canaux Nhwc16 d'un coup) : même plafond,
// même conversion, donc les mêmes bits.
f16vec4 to_half4(vec4 v) { return f16vec4(mix(clamp(v, vec4(-65504.0), vec4(65504.0)), v, isnan(v))); }
#define KIRARI_NET_BUFFER(b, name, access)                                       \
  layout(std430, binding = b) access buffer name##F { float v[]; } name##_f; \
  layout(std430, binding = b) access buffer name##H { float16_t v[]; } name##_h;
#define KIRARI_LOAD(name, type, i) ((type) == 1u ? float(name##_h.v[i]) : name##_f.v[i])
#define KIRARI_STORE(name, type, i, value) \
  if ((type) == 1u) {                   \
    name##_h.v[i] = to_half(value);      \
  } else {                              \
    name##_f.v[i] = (value);            \
  }
#else
#define KIRARI_NET_BUFFER(b, name, access) layout(std430, binding = b) access buffer name##F { float v[]; } name##_f;
#define KIRARI_LOAD(name, type, i) (name##_f.v[i])
#define KIRARI_STORE(name, type, i, value) name##_f.v[i] = (value);
#endif

#endif  // KIRARI_NET_TENSOR_GLSL
