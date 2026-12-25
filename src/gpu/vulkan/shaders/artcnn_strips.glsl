// The kernels of ArtCNN that make a frame with a group for each processor of the card (artcnn_held.comp and
// those for matrix units): the strips of the frame, and what a group makes of them.
//
// Laid end to end, the strips are a ribbon of stages of two rows. The groups share it out in parts of equal
// costs: they end together. A group starts above its part, and goes on at the top of the next strip, with
// stages that only bring in what the first rows read.
//
// The kernel gives first the columns of a strip, kSpan, and from a strip to the next one, kUseful: a strip
// loses five on each side. All together they cover kPast columns more than the frame, from its column kFirst
// on. Then the numbers that end the groups together: what a stage costs in the first and in the last strip,
// where the side of the frame has its own products, kOuter, and in another one, kInner; and, in stages, what
// the borders above and below add to a strip, kHead and kFoot.
#ifndef KIRARI_ARTCNN_STRIPS_GLSL
#define KIRARI_ARTCNN_STRIPS_GLSL

const int kTop = 5;      // the stages at the top of a strip that give no row
const int kBeside = kTop + kHead + kFoot;
// The rows that an output reads on each side of its own: those that come in at a stage are as many below those
// that leave, and a group starts as many stages above its part.
const int kReach = 7;

int strips, strip_stages;
int from, end;  // the stages of the ribbon that the group makes
int above;      // those that it makes before the first of them
int stages;     // all of its stages

int whole_cost() {
  return (strip_stages + kBeside) * (strips == 1 ? kOuter : kInner * (strips - 2) + 2 * kOuter);
}
int stage_after(int cost) {
  const int outer = (strip_stages + kBeside) * kOuter, inner = (strip_stages + kBeside) * kInner;
  int strip = 0, own = cost / kOuter;
  if (cost > outer) {
    strip = min(1 + (cost - outer) / inner, strips - 1);
    own = (cost - outer - inner * (strip - 1)) / (strip == strips - 1 ? kOuter : kInner);
  }
  return strip * strip_stages + clamp(own - (kTop + kHead), 0, strip_stages);
}
// False if there is nothing left for this group.
bool share_out() {
  const int more = frame.width + kPast - kSpan;
  strips = more <= 0 ? 1 : 1 + (more + kUseful - 1) / kUseful;
  strip_stages = (frame.height + 1) / 2;
  const int cost = whole_cost(), group = int(gl_WorkGroupID.x), groups = int(gl_NumWorkGroups.x);
  from = stage_after(cost * group / groups);
  end = stage_after(cost * (group + 1) / groups);
  above = min(from % strip_stages + kTop, kReach);
  stages = end - from + above + kTop * ((end - 1) / strip_stages - from / strip_stages);
  return end > from;
}

// The rows 2 · stage and 2 · stage + 1 of the frame leave at this stage of the strip.
struct Place {
  int strip, stage;
};
// Of a stage of the group, by its number, or before its first one.
Place place_at(int index) {
  const int strip = from / strip_stages;
  const int stage = max(from - strip * strip_stages - kReach, -kTop) + index;
  if (stage < strip_stages) return Place(strip, stage);
  const int more = (stage + kTop) / (strip_stages + kTop);
  return Place(strip + more, stage - more * (strip_stages + kTop));
}
void advance(inout Place p) {
  if (++p.stage == strip_stages) {
    ++p.strip;
    p.stage = -kTop;
  }
}
// The stage before.
Place before(Place p) {
  if (--p.stage < -kTop) {
    --p.strip;
    p.stage = strip_stages - 1;
  }
  return p;
}
int left_of(int strip) {
  return min(kUseful * strip, frame.width + kPast - kSpan) + kFirst;
}
// The columns of the frame that a strip gives, up to the second one: it leaves the others to its neighbours.
ivec2 columns_of(int strip) {
  return ivec2(strip == 0 ? 0 : kUseful * strip + (kFirst + 5),
               strip == strips - 1 ? frame.width : kUseful * strip + kSpan + (kFirst - 5));
}

bool outside(int row) {
  return row < 0 || row >= frame.height;
}
uint kept(int row) {
  return outside(row) ? 0u : ~0u;
}
bool at_edge(int row) {
  return row == 0 || row == frame.height - 1;
}

#endif  // KIRARI_ARTCNN_STRIPS_GLSL
