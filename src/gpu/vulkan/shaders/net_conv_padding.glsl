// The padding of an Nhwc16 input, whose values are not defined; after net_conv_shape.glsl.

// Eight channels of x from 8 × q on, those beyond CIN set to zero.
uvec4 known_channels(uvec4 v, uint q) {
  [[unroll]] for (uint k = 0u; k < 4u; ++k) {
    const uint c = q * 8u + 2u * k;
    v[k] = c >= CIN ? 0u : (c + 1u >= CIN ? v[k] & 0xFFFFu : v[k]);
  }
  return v;
}
