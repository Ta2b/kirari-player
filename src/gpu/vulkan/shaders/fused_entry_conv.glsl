// The Conv of an input that the kernel makes itself: fused_entry_rows.glsl.
void main() {
  rows = (KIRARI_ENTRY_SIZE.y + 1) / 2;
  columns = (KIRARI_ENTRY_SIZE.x + 1) / 2;
  strips = (columns + int(USEFUL) - 1) / int(USEFUL);
  start_points();
  const float slope = bias.v[16u * COUT];

  // The share of the group, one step ahead: that step begins the sums of the first row.
  const int length = strips * (rows + 1);
  const int groups = int(gl_NumWorkGroups.x), g = int(gl_WorkGroupID.x);
  const int start = g * (length / groups) + min(g, length % groups) - 1;
  const int count = length / groups + (g < length % groups ? 1 : 0);

  const uint column = 16u * (MATRIX_GROUP / SHARES);         // of the strip
  tiles = MATRIX_GROUP % SHARES * OUTS;
  const uint own = OWN_AT + 32u * MATRIX_GROUP;
  // The texture units work during the weights.
  ask_flows(spot(start));
  ask_points(0u, spot(start));
  ask_flows(spot(start + 1));
  MatrixFloats base[OUTS];
  [[unroll]] for (uint o = 0u; o < OUTS; ++o) MATRIX_LOAD(base[o], bias.v, 16u * (tiles + o), COUT)
  MatrixWeights held[HELD];
  [[unroll]] for (uint i = 0u; i < HELD; ++i) held[i] = matrix_weights(held_tile(i));
  barrier();
  MatrixSums open[OUTS];  // of the row after the one that a step ends
  [[unroll]] for (uint o = 0u; o < OUTS; ++o) open[o] = matrix_sums(0.0);
  store_points(0u, spot(start));
  barrier();
  [[dont_unroll]] for (int n = 0; n <= count; ++n) {
    const uint now = uint(n);
    const bool more = n < count;
    if (more) {
      ask_points(now + 1u, spot(start + n + 1));
      ask_flows(spot(start + n + 2));
    }
    MatrixSums done[OUTS];
    [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
      done[o] = open[o];
      open[o] = matrix_sums(0.0);
    }
    // The first row of the step is the middle one of its output, the second row the last one, and the first one of the
    // next output.
    [[unroll]] for (uint row = 0u; row < 2u; ++row) {
      [[unroll]] for (uint dx = 0u; dx < 3u; ++dx) {
        KIRARI_PRODUCTS_LOOP for (uint k = 0u; k < KT; ++k) {
          const MatrixInput a = matrix_input(row_at(now, row, k, 2u * column + dx));
          [[unroll]] for (uint o = 0u; o < OUTS; ++o)
            done[o] = matrix_multiply_add(a, held[((3u * (row + 1u) + dx) * KT + k) * OUTS + o], done[o]);
          if (row == 0u) continue;
          [[unroll]] for (uint o = 0u; o < OUTS; ++o)
            open[o] = matrix_multiply_add(a, held[(dx * KT + k) * OUTS + o], open[o]);
        }
      }
    }
    const Spot at = spot(start + n);
    if (n > 0 && at.y >= 0) {
      const int x = at.x * int(USEFUL) + int(column);
#ifdef KIRARI_MATRIX_EMULATED
      const bool whole = false;  // the group takes its barriers together
#else
      const bool whole = column + 16u <= USEFUL && x + 16 <= columns;
#endif
      [[unroll]] for (uint o = 0u; o < OUTS; ++o) {
        const MatrixFloats f = matrix_floats(done[o]);
        MatrixHalves h;
        [[unroll]] for (uint e = 0u; e < MATRIX_VALUES(h); ++e) {
          const float v = MATRIX_VALUE(f, e) + MATRIX_VALUE(base[o], e);
          MATRIX_VALUE(h, e) = float16_t(max(v, v * slope));
        }
        const uint to = KIRARI_ENTRY_AT + uint(at.y * columns + x) * COUT + 16u * (tiles + o);
        if (whole) {
          MATRIX_STORE(h, head.v, to, COUT)
        } else {
          matrix_to_scratch(h, own);
          matrix_barrier();
          const uint pixel = MATRIX_LANE / 2u;
          if (column + pixel < USEFUL && x + int(pixel) < columns)
            head4.v[(to + pixel * COUT) / 8u + MATRIX_LANE % 2u] = scratch[own + MATRIX_LANE];
          matrix_barrier();
        }
      }
    }
    if (more) store_points(now + 1u, spot(start + n + 1));
    barrier();
  }
}
