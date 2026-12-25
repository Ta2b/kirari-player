// What the gmflow_*.comp kernels share: GMFlow (arXiv 2111.13680) in the pair of GMFSS Fortuna Union, by
// kernels that need neither subgroup operations nor cooperative matrices (docs/engines.md). A token is 128
// channels in float16, sixteen lines of eight; an image, its tokens row by row.
//
// The products of 128 channels go by pairs of float16, one instruction a pair, in short runs that float sums
// gather: summed in float16 from end to end, the projections alone take 5 dB from the motion. A matrix is
// stored input by input, the 128 weights of its outputs side by side: an invocation reads the values of its
// token one line at a time and keeps the 128 sums in its registers, which no loop index has to address.
#ifndef KIRARI_GMFLOW_GLSL
#define KIRARI_GMFLOW_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require

const uint kLines = 16u, kPairs = 64u;  // of a token

#define EACH_LINE(i) [[unroll]] for (uint i = 0u; i < kLines; ++i)
#define EACH_WORD(j) [[unroll]] for (uint j = 0u; j < 4u; ++j)
#define EACH_PAIR(n) [[unroll]] for (uint n = 0u; n < kPairs; ++n)

f16vec2 halves(uint v) {
  return unpackFloat2x16(v);
}

// to[64] = the token whose line i is LINE(i), by the matrix of 128 × 128 weights of buffer `from` that starts
// at line `at`, plus what `to` holds.
#define GMFLOW_PROJECT(to, LINE, from, at)                                          \
  [[dont_unroll]] for (uint i_ = 0u; i_ < kLines; ++i_) {                           \
    const uvec4 line_ = LINE(i_);                                                   \
    f16vec2 run_[kPairs];                                                           \
    EACH_PAIR(n_) run_[n_] = f16vec2(0.0);                                          \
    EACH_WORD(j_) {                                                                 \
      const f16vec2 v_ = halves(line_[j_]);                                         \
      const uint row_ = (at) + ((i_ * 8u + 2u * j_) * kLines);                      \
      EACH_LINE(n_) {                                                               \
        const uvec4 a_ = from[row_ + n_], b_ = from[row_ + kLines + n_];            \
        EACH_WORD(m_) {                                                             \
          run_[4u * n_ + m_] = fma(v_.xx, halves(a_[m_]), run_[4u * n_ + m_]);      \
          run_[4u * n_ + m_] = fma(v_.yy, halves(b_[m_]), run_[4u * n_ + m_]);      \
        }                                                                           \
      }                                                                             \
    }                                                                               \
    EACH_PAIR(n_) to[n_] += vec2(run_[n_]);                                         \
  }

// The token under way of an invocation, whose sums go through shared memory: added to what the sums before
// have left there, times `by`, and set back to zero. A sum in float16 is thus no longer than its run.
#define GMFLOW_GATHER(held, run, by)                                                \
  EACH_LINE(i_) {                                                                   \
    const uvec4 before_ = (held);                                                   \
    uvec4 line_;                                                                    \
    EACH_WORD(j_) {                                                                 \
      line_[j_] = packFloat2x16(f16vec2(unpackHalf2x16(before_[j_]) * (by) + vec2(run[4u * i_ + j_]))); \
      run[4u * i_ + j_] = f16vec2(0.0);                                             \
    }                                                                               \
    (held) = line_;                                                                 \
  }

// The LayerNorm of 128 channels: what brings each to a mean of 0 and a variance of 1.
struct Norm {
  float gain;
  float offset;
};
#define GMFLOW_NORM(norm, of, epsilon)                                              \
  {                                                                                 \
    float sum_ = 0.0, square_ = 0.0;                                                \
    EACH_PAIR(n_) {                                                                 \
      const vec2 v_ = vec2(of[n_]);                                                 \
      sum_ += v_.x + v_.y;                                                          \
      square_ += dot(v_, v_);                                                       \
    }                                                                               \
    const float mean_ = sum_ / 128.0;                                               \
    const float by_ = inversesqrt(max(square_ / 128.0 - mean_ * mean_, 0.0) + (epsilon)); \
    norm = Norm(by_, -mean_ * by_);                                            \
  }

#endif  // KIRARI_GMFLOW_GLSL
