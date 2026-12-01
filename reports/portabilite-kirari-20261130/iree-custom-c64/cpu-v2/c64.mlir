#spirv_target = #hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "sm_89", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp64|fp32|fp16|int64|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, mma = [<NV_MMA_SYNC_F32_16x8x16_F16>, <NV_MMA_SYNC_F16_16x8x16_F16>, <NV_MMA_SYNC_F32_16x8x16_BF16>, <NV_MMA_SYNC_F32_16x8x32_F8E4M3FN>, <NV_MMA_SYNC_F32_16x8x32_F8E5M2>, <NV_WMMA_F32_16x16x16_F16>, <NV_WMMA_F16_16x16x16_F16>], subgroup_size_choices = [32], max_workgroup_sizes = [1024, 1024, 1024], max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 101376, max_workgroup_counts = [2147483647, 65535, 65535]>>}>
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
