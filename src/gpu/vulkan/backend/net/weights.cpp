#include "gpu/vulkan/backend/net/weights.h"

#include <array>
#include <bit>
#include <cstring>

#include "kernels/ref/half.h"

namespace kirari::gpu::vk::net {
namespace {

// Valeurs rangées en float ou en binary16 (au plus proche, égalités au pair).
class Packer {
 public:
  Packer(std::size_t count, BlobType type)
      : type_(type), bytes_(count * (type == BlobType::F16 ? 2 : 4), std::byte{0}) {}

  void put(std::size_t index, float value) {
    if (type_ == BlobType::F16) {
      const std::uint16_t bits = kernels::ref::float_to_half(value);
      std::memcpy(bytes_.data() + (index * 2), &bits, 2);
    } else {
      std::memcpy(bytes_.data() + (index * 4), &value, 4);
    }
  }

  std::vector<std::byte> take() { return std::move(bytes_); }

 private:
  BlobType type_;
  std::vector<std::byte> bytes_;
};

std::size_t at(const lower::Dims& d, std::int64_t a, std::int64_t b, std::int64_t c, std::int64_t e) {
  return static_cast<std::size_t>((((((a * d[1]) + b) * d[2]) + c) * d[3]) + e);
}

}  // namespace

std::vector<std::byte> conv_weights(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes,
                                    BlobType type) {
  const lower::Dims& d = w.dims;  // [cout][cing][kh][kw]
  const std::int64_t cout_g = d[0] / groups;
  const std::int64_t blocks = (cout_g + lanes - 1) / lanes;
  const std::int64_t cing = d[1];
  Packer out(static_cast<std::size_t>(groups * blocks * d[2] * d[3] * cing * lanes), type);
  std::size_t pos = 0;
  for (std::int64_t g = 0; g < groups; ++g) {
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (std::int64_t ky = 0; ky < d[2]; ++ky) {
        for (std::int64_t kx = 0; kx < d[3]; ++kx) {
          for (std::int64_t ci = 0; ci < cing; ++ci) {
            for (std::int64_t l = 0; l < lanes; ++l, ++pos) {
              const std::int64_t o = (b * lanes) + l;
              if (o < cout_g) out.put(pos, w.value.f[at(d, (g * cout_g) + o, ci, ky, kx)]);
            }
          }
        }
      }
    }
  }
  return out.take();
}

std::vector<std::byte> conv_weights_pairs(const lower::Tensor& w, std::uint32_t groups, std::uint32_t lanes) {
  const lower::Dims& d = w.dims;  // [cout][cing][kh][kw]
  const std::int64_t cout_g = d[0] / groups;
  const std::int64_t blocks = (cout_g + lanes - 1) / lanes;
  const std::int64_t cing = d[1];
  const std::int64_t pairs = (cing + 1) / 2;
  Packer out(static_cast<std::size_t>(groups * blocks * d[2] * d[3] * pairs * 2 * lanes), BlobType::F16);
  std::size_t pos = 0;
  for (std::int64_t g = 0; g < groups; ++g) {
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (std::int64_t ky = 0; ky < d[2]; ++ky) {
        for (std::int64_t kx = 0; kx < d[3]; ++kx) {
          for (std::int64_t ci = 0; ci < 2 * pairs; ci += 2) {
            for (std::int64_t l = 0; l < lanes; ++l) {
              const std::int64_t o = (b * lanes) + l;
              for (std::int64_t c = 0; c < 2; ++c, ++pos) {
                if (o < cout_g && ci + c < cing)
                  out.put(pos, w.value.f[at(d, (g * cout_g) + o, ci + c, ky, kx)]);
              }
            }
          }
        }
      }
    }
  }
  return out.take();
}

std::vector<std::byte> conv_transpose_weights(const lower::Tensor& w, std::uint32_t groups,
                                              std::uint32_t lanes) {
  const lower::Dims& d = w.dims;  // [cin][cout_g][kh][kw]
  const std::int64_t cing = d[0] / groups;
  const std::int64_t cout_g = d[1];
  const std::int64_t blocks = (cout_g + lanes - 1) / lanes;
  Packer out(static_cast<std::size_t>(groups * blocks * d[2] * d[3] * cing * lanes), BlobType::F32);
  std::size_t pos = 0;
  for (std::int64_t g = 0; g < groups; ++g) {
    for (std::int64_t b = 0; b < blocks; ++b) {
      for (std::int64_t ky = 0; ky < d[2]; ++ky) {
        for (std::int64_t kx = 0; kx < d[3]; ++kx) {
          for (std::int64_t ci = 0; ci < cing; ++ci) {
            for (std::int64_t l = 0; l < lanes; ++l, ++pos) {
              const std::int64_t o = (b * lanes) + l;
              if (o < cout_g) out.put(pos, w.value.f[at(d, (g * cing) + ci, o, ky, kx)]);
            }
          }
        }
      }
    }
  }
  return out.take();
}

std::vector<std::byte> matrix_weights(const lower::Tensor& w, std::uint32_t cin_padded,
                                      std::uint32_t cout_padded) {
  const lower::Dims& d = w.dims;  // [cout][cin][kh][kw]
  const std::size_t rows = static_cast<std::size_t>(d[2] * d[3]) * cin_padded;
  Packer out(rows * cout_padded, BlobType::F16);
  for (std::int64_t ky = 0; ky < d[2]; ++ky) {
    for (std::int64_t kx = 0; kx < d[3]; ++kx) {
      for (std::int64_t ci = 0; ci < d[1]; ++ci) {
        const std::size_t row =
            (static_cast<std::size_t>((ky * d[3]) + kx) * cin_padded) + static_cast<std::size_t>(ci);
        for (std::int64_t co = 0; co < d[0]; ++co) {
          out.put((row * cout_padded) + static_cast<std::size_t>(co), w.value.f[at(d, co, ci, ky, kx)]);
        }
      }
    }
  }
  return out.take();
}

std::vector<std::byte> matrix_weights_tiled(const lower::Tensor& w, std::uint32_t cin_padded,
                                            std::uint32_t cout_padded) {
  const std::vector<std::byte> rows = matrix_weights(w, cin_padded, cout_padded);
  constexpr std::size_t kHalf = 2;
  const std::size_t cols = cout_padded;
  const std::size_t k_tiles = rows.size() / (kHalf * cols * 16);
  const std::size_t n_tiles = cols / 16;
  std::vector<std::byte> out(rows.size());
  std::size_t pos = 0;
  for (std::size_t kt = 0; kt < k_tiles; ++kt) {
    for (std::size_t j = 0; j < n_tiles; ++j) {
      // Une ligne de tuile : 16 demis contigus dans les deux rangements.
      for (std::size_t r = 0; r < 16; ++r, pos += 16 * kHalf) {
        const std::size_t from = ((((kt * 16) + r) * cols) + (j * 16)) * kHalf;
        std::memcpy(out.data() + pos, rows.data() + from, 16 * kHalf);
      }
    }
  }
  return out;
}

std::vector<std::byte> matrix_weights_columns(const lower::Tensor& w, std::uint32_t cin_padded,
                                              std::uint32_t cout_padded) {
  const std::vector<std::byte> rows = matrix_weights(w, cin_padded, cout_padded);
  constexpr std::size_t kHalf = 2;
  const std::size_t cols = cout_padded;
  const std::size_t k_tiles = rows.size() / (kHalf * cols * 16);
  const std::size_t n_tiles = cols / 16;
  std::vector<std::byte> out(rows.size());
  std::size_t pos = 0;
  for (std::size_t kt = 0; kt < k_tiles; ++kt) {
    for (std::size_t j = 0; j < n_tiles; ++j) {
      for (std::size_t c = 0; c < 16; ++c) {
        for (std::size_t r = 0; r < 16; ++r, pos += kHalf) {
          const std::size_t from = ((((kt * 16) + r) * cols) + (j * 16) + c) * kHalf;
          std::memcpy(out.data() + pos, rows.data() + from, kHalf);
        }
      }
    }
  }
  return out;
}

std::vector<std::byte> matrix_weights_bytes(const lower::Dims& d, const std::vector<std::uint8_t>& bytes,
                                            std::uint32_t cin_padded, std::uint32_t cout_padded) {
  const std::size_t rows = static_cast<std::size_t>(d[2] * d[3]) * cin_padded;
  std::vector<std::byte> out(rows * cout_padded, std::byte{0});
  for (std::int64_t ky = 0; ky < d[2]; ++ky) {
    for (std::int64_t kx = 0; kx < d[3]; ++kx) {
      for (std::int64_t ci = 0; ci < d[1]; ++ci) {
        const std::size_t row =
            (static_cast<std::size_t>((ky * d[3]) + kx) * cin_padded) + static_cast<std::size_t>(ci);
        for (std::int64_t co = 0; co < d[0]; ++co) {
          out[(row * cout_padded) + static_cast<std::size_t>(co)] =
              static_cast<std::byte>(bytes[at(d, co, ci, ky, kx)]);
        }
      }
    }
  }
  return out;
}

std::vector<std::byte> winograd_weights(const lower::Tensor& w, std::uint32_t lanes, BlobType type) {
  const lower::Dims& d = w.dims;  // [cout][cin][3][3]
  const std::int64_t blocks = (d[0] + lanes - 1) / lanes;
  Packer out(static_cast<std::size_t>(blocks * d[1] * 16 * lanes), type);
  for (std::int64_t co = 0; co < d[0]; ++co) {
    for (std::int64_t ci = 0; ci < d[1]; ++ci) {
      // G g, puis (G g) Gᵀ ; G = [1 0 0 ; ½ ½ ½ ; ½ -½ ½ ; 0 0 1].
      std::array<std::array<float, 3>, 4> gg{};
      for (std::size_t kx = 0; kx < 3; ++kx) {
        const auto x = static_cast<std::int64_t>(kx);
        const float g0 = w.value.f[at(d, co, ci, 0, x)];
        const float g1 = w.value.f[at(d, co, ci, 1, x)];
        const float g2 = w.value.f[at(d, co, ci, 2, x)];
        gg[0][kx] = g0;
        gg[1][kx] = 0.5F * (g0 + g1 + g2);
        gg[2][kx] = 0.5F * (g0 - g1 + g2);
        gg[3][kx] = g2;
      }
      // Position i × 4 + j de la tuile 4 × 4, lane co % lanes du bloc co / lanes.
      const auto first = static_cast<std::size_t>((((co / lanes) * d[1]) + ci) * 16 * lanes) +
                         static_cast<std::size_t>(co % lanes);
      for (std::size_t i = 0; i < 4; ++i) {
        const std::array<float, 4> u{gg[i][0], 0.5F * (gg[i][0] + gg[i][1] + gg[i][2]),
                                     0.5F * (gg[i][0] - gg[i][1] + gg[i][2]), gg[i][2]};
        for (std::size_t j = 0; j < 4; ++j) out.put(first + (((i * 4) + j) * lanes), u[j]);
      }
    }
  }
  return out.take();
}

std::vector<std::byte> winograd_weights_pairs(const lower::Tensor& w, std::uint32_t lanes) {
  const std::vector<std::byte> by_lane = winograd_weights(w, lanes, BlobType::F32);
  const std::int64_t cin = w.dims[1];
  const std::int64_t pairs = (cin + 1) / 2;
  const std::int64_t blocks = (w.dims[0] + lanes - 1) / lanes;
  Packer out(static_cast<std::size_t>(blocks * pairs * 2 * 16 * lanes), BlobType::F16);
  std::size_t pos = 0;
  for (std::int64_t b = 0; b < blocks; ++b) {
    for (std::int64_t cp = 0; cp < pairs; ++cp) {
      for (std::int64_t p = 0; p < 16; ++p) {
        for (std::int64_t l = 0; l < lanes; ++l) {
          for (std::int64_t c = 0; c < 2; ++c, ++pos) {
            const std::int64_t ci = (2 * cp) + c;
            if (ci >= cin) continue;
            float value = 0.0F;
            std::memcpy(&value, by_lane.data() + (4 * ((((b * cin + ci) * 16 + p) * lanes) + l)), 4);
            out.put(pos, value);
          }
        }
      }
    }
  }
  return out.take();
}

std::vector<std::byte> channel_floats(const lower::Tensor* values, std::uint32_t count) {
  Packer out(count, BlobType::F32);
  if (values != nullptr) {
    for (std::size_t k = 0; k < values->value.f.size() && k < count; ++k) out.put(k, values->value.f[k]);
  }
  return out.take();
}

std::vector<std::byte> constant_blob(const lower::Tensor& constant) {
  const BlobType type = constant.type == lower::DataType::F16 ? BlobType::F16 : BlobType::F32;
  Packer out(constant.value.f.size(), type);
  for (std::size_t k = 0; k < constant.value.f.size(); ++k) out.put(k, constant.value.f[k]);
  return out.take();
}

std::vector<std::byte> int8_bias_and_scales(const lower::Tensor* bias,
                                            const std::vector<float>& channel_scale, float in_scale,
                                            std::uint32_t count) {
  std::vector<float> values(static_cast<std::size_t>(count) * 2, 0.0F);
  if (bias != nullptr) {
    for (std::size_t c = 0; c < bias->value.f.size() && c < count; ++c) values[c] = bias->value.f[c];
  }
  for (std::size_t c = 0; c < channel_scale.size() && c < count; ++c) {
    values[count + c] = in_scale * channel_scale[c];
  }
  std::vector<std::byte> out(values.size() * sizeof(float));
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

}  // namespace kirari::gpu::vk::net
