// Contiguous ONNX NCHW tensors, OIHW Conv and IOHW ConvTranspose.
void convolution(int index) {
  int count = p.batch * p.output_channels * p.output_height * p.output_width;
  if (index >= count) return;
  int x = index % p.output_width;
  int y = (index / p.output_width) % p.output_height;
  int channel = (index / (p.output_width * p.output_height)) % p.output_channels;
  int batch = index / (p.output_width * p.output_height * p.output_channels);
  int ci_count = p.input_channels / p.groups;
  int co_count = p.output_channels / p.groups;
  int group = channel / co_count;
  precise float value = p.with_bias != 0 ? bias_at(channel) : 0.0;
  for (int ci = 0; ci < ci_count; ++ci) {
    int input_channel = group * ci_count + ci;
    for (int ky = 0; ky < p.kernel_height; ++ky) {
      int sy = y * p.stride_y + ky * p.dilation_y - p.pad_y;
      if (p.transposed != 0) {
        int input_y = y + p.pad_y - ky * p.dilation_y;
        if (input_y < 0 || input_y % p.stride_y != 0) continue;
        sy = input_y / p.stride_y;
      }
      if (sy < 0 || sy >= p.input_height) continue;
      for (int kx = 0; kx < p.kernel_width; ++kx) {
        int sx = x * p.stride_x + kx * p.dilation_x - p.pad_x;
        if (p.transposed != 0) {
          int input_x = x + p.pad_x - kx * p.dilation_x;
          if (input_x < 0 || input_x % p.stride_x != 0) continue;
          sx = input_x / p.stride_x;
        }
        if (sx < 0 || sx >= p.input_width) continue;
        int input_index = ((batch * p.input_channels + input_channel) * p.input_height + sy) * p.input_width + sx;
        int weight_channel = p.transposed != 0 ? input_channel * co_count + channel % co_count
                                               : channel * ci_count + ci;
        int weight_index = (weight_channel * p.kernel_height + ky) * p.kernel_width + kx;
        value += pixel_at(input_index) * weight_at(weight_index);
      }
    }
  }
  store_value(index, value);
}
