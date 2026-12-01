// Static C64 HWC ABI, raw SPIR-V unchanged. Target alias prepended from exact compiler.
#vulkan_target = #hal.device.target<"vulkan", [#spirv_target]> : !hal.device

module @kirari_c64 attributes {hal.device.targets = [#vulkan_target]} {
  hal.executable.source private @halo <
    objects = #hal.executable.objects<{
      #spirv_target = [#hal.executable.object<{path = "halo.spv"}>]
    }>
  > {
    hal.executable.export public @main ordinal(0)
      layout(#hal.pipeline.layout<constants = 2, bindings = [
        #hal.pipeline.binding<storage_buffer, ReadOnly>,
        #hal.pipeline.binding<storage_buffer, ReadOnly>,
        #hal.pipeline.binding<storage_buffer, ReadOnly>,
        #hal.pipeline.binding<storage_buffer>
      ]>) count(%device: !hal.device, %w: index, %h: index) -> (index,index,index) {
      %x = affine.apply affine_map<()[s0] -> (s0 ceildiv 32)>()[%w]
      %y = affine.apply affine_map<()[s0] -> (s0 ceildiv 4)>()[%h]
      %z = arith.constant 1 : index
      hal.return %x, %y, %z : index,index,index
    }
  }

  func.func @c64(%x: tensor<540x960x64xf16>, %w: tensor<36864xf16>, %b: tensor<64xf32>) -> tensor<540x960x64xf16> {
    %wi = arith.constant 960 : index
    %hi = arith.constant 540 : index
    %wp = arith.constant 960 : i32
    %hp = arith.constant 540 : i32
    %y = flow.dispatch @halo::@main[%wi, %hi](%wp, %hp, %x, %w, %b) : (i32, i32, tensor<540x960x64xf16>, tensor<36864xf16>, tensor<64xf32>) -> tensor<540x960x64xf16>
    return %y : tensor<540x960x64xf16>
  }
}
