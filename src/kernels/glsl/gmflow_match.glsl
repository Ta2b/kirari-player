// The softmax of GMFlow's matchings and propagations of the flow (gmflow_global.comp, gmflow_local.comp): a
// query against tokens, of which only a vector of two values is averaged. In float: a weight there is a
// share of a displacement.
#ifndef KIRARI_GMFLOW_MATCH_GLSL
#define KIRARI_GMFLOW_MATCH_GLSL

#include "gmflow.glsl"

const float kScale = 1.4426950408889634 / 11.313708498984761;  // log2(e) / √128: the weights are powers of two

struct Average {
  float reference;
  float total;
  vec2 sum;
};

Average no_average() {
  return Average(0.0, 0.0, vec2(0.0));
}

// The weight of a value is 2^(score - reference); the reference follows the largest score by leaps, the sums
// with it.
void weigh(inout Average mean, float score, vec2 value) {
  if (mean.total == 0.0 || score > mean.reference + 32.0) {
    const float by = mean.total == 0.0 ? 0.0 : exp2(mean.reference - score);
    mean = Average(score, mean.total * by, mean.sum * by);
  }
  const float share = exp2(score - mean.reference);
  mean.total += share;
  mean.sum += share * value;
}

// The product of a query by the token whose line i is LINE(i), summed in halves over 32 channels at most.
#define GMFLOW_SCORE(score, query, LINE)                                            \
  float score = 0.0;                                                                \
  [[unroll]] for (uint part_ = 0u; part_ < 4u; ++part_) {                           \
    vec2 near_ = vec2(0.0), far_ = vec2(0.0);                              \
    EACH_WORD(i_) {                                                                 \
      const uvec4 line_ = LINE(4u * part_ + i_);                                    \
      const uint first_ = 4u * (4u * part_ + i_);                                   \
      near_ += query[first_] * vec2(halves(line_.x));                           \
      far_ += query[first_ + 1u] * vec2(halves(line_.y));                        \
      near_ += query[first_ + 2u] * vec2(halves(line_.z));                      \
      far_ += query[first_ + 3u] * vec2(halves(line_.w));                        \
    }                                                                               \
    score += dot(vec2(near_), vec2(1.0)) + dot(vec2(far_), vec2(1.0));              \
  }                                                                                 \
  score *= kScale;

// Same dot product keeping query and partial sums in packed f16vec2 (half register footprint on non-coopmat GPUs).
#define GMFLOW_SCORE_F16(score, query, LINE)                                        \
  float score = 0.0;                                                                \
  [[unroll]] for (uint part_ = 0u; part_ < 4u; ++part_) {                           \
    f16vec2 near_ = f16vec2(0.0), far_ = f16vec2(0.0);                              \
    EACH_WORD(i_) {                                                                 \
      const uvec4 line_ = LINE(4u * part_ + i_);                                    \
      const uint first_ = 4u * (4u * part_ + i_);                                   \
      near_ = fma(query[first_], halves(line_.x), near_);                           \
      far_ = fma(query[first_ + 1u], halves(line_.y), far_);                        \
      near_ = fma(query[first_ + 2u], halves(line_.z), near_);                      \
      far_ = fma(query[first_ + 3u], halves(line_.w), far_);                        \
    }                                                                               \
    const vec2 sum_ = vec2(near_) + vec2(far_);                                     \
    score += sum_.x + sum_.y;                                                       \
  }                                                                                 \
  score *= kScale;

#endif  // KIRARI_GMFLOW_MATCH_GLSL
