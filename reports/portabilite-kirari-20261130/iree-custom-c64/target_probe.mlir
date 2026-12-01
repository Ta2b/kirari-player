// Static compilation only; obtains this exact IREE compiler's Ada target info.
module @probe {
  func.func @entry(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xf32> {
    %c = arith.addf %a, %b : tensor<16xf32>
    return %c : tensor<16xf32>
  }
}
