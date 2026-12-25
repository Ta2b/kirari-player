// The kernels of ArtCNN: the frame, as the backend gives it to all of them (nets/artcnn/engine.cpp).
#ifndef KIRARI_ARTCNN_FRAME_GLSL
#define KIRARI_ARTCNN_FRAME_GLSL

layout(push_constant) uniform Frame {
  int height;
  int width;                    // even, and that of a strip at least, where the strips are laid end to end
  int rows;                     // of a piece, where they are cut in pieces
  float luma_r, luma_g, luma_b;
  float red;                    // green = luma + red · (R' − luma) + blue · (B' − luma)
  float blue;
  float low;                    // bounds of the enlarged luma; where the strips are laid end to end, 0 and 1
  float high;                   // whatever these two say
} frame;

#endif  // KIRARI_ARTCNN_FRAME_GLSL
