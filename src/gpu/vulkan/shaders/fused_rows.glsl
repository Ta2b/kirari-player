// The output of a Conv of stride 2 whose input a kernel makes itself, cut in strips of USEFUL columns, a constant of
// the includer. Their rows follow each other in one list, below a row of zeros at the top of each strip: what the Conv
// reads outside the input. The groups share the list.
#ifndef KIRARI_FUSED_ROWS_GLSL
#define KIRARI_FUSED_ROWS_GLSL

int rows, columns;  // of the output
int strips;

// A row: its strip, and its row there, -1 for the zeros above the strip. Outside the list, a strip that does not
// exist.
#define Spot ivec2
Spot spot(int i) {
  const int turn = rows + 1;
  const int strip = (i + turn) / turn - 1;
  return Spot(strip, i - strip * turn - 1);
}
bool drawn(Spot at) { return at.x >= 0 && at.x < strips && at.y >= 0; }

// Of an output of that size: the share of the group, from the row before its first one, whose step begins the sums of
// the first; and how many rows it makes.
void share_rows(ivec2 size, out int start, out int count) {
  columns = size.x;
  rows = size.y;
  strips = (columns + int(USEFUL) - 1) / int(USEFUL);
  const int length = strips * (rows + 1);
  const int groups = int(gl_NumWorkGroups.x), g = int(gl_WorkGroupID.x);
  start = g * (length / groups) + min(g, length % groups) - 1;
  count = length / groups + (g < length % groups ? 1 : 0);
}

#endif  // KIRARI_FUSED_ROWS_GLSL
