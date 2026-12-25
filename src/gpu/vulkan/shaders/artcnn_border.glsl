// ArtCNN in one dispatch (artcnn.comp): the edges of the frame. Every layer of the network reads zeros
// outside it. A fold of two 3 × 3 also counts there what the first one would make just outside, which the
// second one does not read: too much for the outermost rows and columns of its output, and for them only. It
// is taken away, by row and by column, then given back to the corners, which lose it twice. Those pixels
// outside only read the outermost row or column of the frame, so that a border has few weights.
#ifndef KIRARI_ARTCNN_BORDER_GLSL
#define KIRARI_ARTCNN_BORDER_GLSL

struct Border {
  int row, column;  // 1 the first one, 2 the last one, 0 none
};
Border border(uint i) { return Border(int(i + 1u) / 3, int(i + 1u) % 3); }
bool on_row(Border b, int y) { return b.row == 0 || y == (b.row == 1 ? 0 : frame.height - 1); }
bool on_column(Border b, int x) { return b.column == 0 || x == (b.column == 1 ? 0 : frame.width - 1); }

// The rows y and y + 1 of the column x of a layer, zero outside the frame.
void keep_inside(inout f16vec2 n[2][8], int y, int x) {
  [[unroll]] for (int r = 0; r < 2; ++r) {
    const bool gone = x < 0 || x >= frame.width || y + r < 0 || y + r >= frame.height;
    [[unroll]] for (uint i = 0u; i < 8u; ++i) n[r][i] = gone ? f16vec2(0.0) : n[r][i];
  }
}

#endif  // KIRARI_ARTCNN_BORDER_GLSL
