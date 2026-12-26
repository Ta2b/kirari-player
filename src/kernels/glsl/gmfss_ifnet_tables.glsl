// What a block of the IFNet of GMFSS Fortuna Union leaves to the kernels after it (gmfss_ifnet.glsl), one pixel of its
// input at a time: its flows and its mask, a table each. KIRARI_TABLES_AT: the binding of the first.
#ifndef KIRARI_GMFSS_IFNET_TABLES_GLSL
#define KIRARI_GMFSS_IFNET_TABLES_GLSL

layout(rgba16f, binding = KIRARI_TABLES_AT) writeonly uniform image2D flow_table;
layout(r32ui, binding = KIRARI_TABLES_AT + 1) writeonly uniform uimage2D mask_table;  // sampled as RG16F

// The mask as the bits of a half.
void store_mask(ivec2 at, uint mask) {
  imageStore(mask_table, at, uvec4(mask, 0u, 0u, 0u));
}

#endif  // KIRARI_GMFSS_IFNET_TABLES_GLSL
