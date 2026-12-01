!buffer0 = memref<?xf16, #spirv.storage_class<StorageBuffer>>
!buffer1 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!params = memref<1xi32, #spirv.storage_class<PushConstant>>
module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  gpu.module @rife {
    gpu.func @main(%b0: !buffer0, %b1: !buffer1, %push: !params) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} {
      %v0 = gpu.global_id x
      %v1 = arith.constant 0 : index
      %v2 = memref.load %push[%v1] : !params
      %v3 = arith.index_castui %v2 : i32 to index
      %v4 = arith.cmpi ult, %v0, %v3 : index
      scf.if %v4 {
        %v5 = memref.load %b0[%v0] : !buffer0
        %v6 = arith.extf %v5 : f16 to f32
        memref.store %v6, %b1[%v0] : !buffer1
      }
      gpu.return
    }
  }
}
