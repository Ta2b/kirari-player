// Manual MLIR representation of the authenticated CUDA TemporalFix pool_kernel.
// Fixed output H540 W960, 3 channels, input NCHW FP16 H1080 W1920. This is NOT a cgeist output.
module attributes {gpu.container_module,
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  gpu.module @pool_kernels {
    gpu.func @pool(%rgb: memref<6220800xf16, #spirv.storage_class<StorageBuffer>>,
                   %image: memref<1555200xf16, #spirv.storage_class<StorageBuffer>>) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16,16,1]>} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c16 = arith.constant 16 : index
      %c540 = arith.constant 540 : index
      %c960 = arith.constant 960 : index
      %c1920 = arith.constant 1920 : index
      %c518400 = arith.constant 518400 : index
      %c2073600 = arith.constant 2073600 : index
      %quarter = arith.constant 2.500000e-01 : f32
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %tx = gpu.thread_id x
      %ty = gpu.thread_id y
      %base_x = arith.muli %bx, %c16 : index
      %base_y = arith.muli %by, %c16 : index
      %x = arith.addi %base_x, %tx : index
      %y = arith.addi %base_y, %ty : index
      %x_ok = arith.cmpi ult, %x, %c960 : index
      %y_ok = arith.cmpi ult, %y, %c540 : index
      %ok = arith.andi %x_ok, %y_ok : i1
      scf.if %ok {
        %y2 = arith.muli %y, %c2 : index
        %x2 = arith.muli %x, %c2 : index
        %row2 = arith.muli %y2, %c1920 : index
        %px = arith.addi %row2, %x2 : index
        %qy = arith.muli %y, %c960 : index
        %q = arith.addi %qy, %x : index
        scf.for %ch = %c0 to %c3 step %c1 {
          %plane_in = arith.muli %ch, %c2073600 : index
          %i0 = arith.addi %plane_in, %px : index
          %i1 = arith.addi %i0, %c1 : index
          %i2 = arith.addi %i0, %c1920 : index
          %i3 = arith.addi %i2, %c1 : index
          %h0 = memref.load %rgb[%i0] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %h1 = memref.load %rgb[%i1] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %h2 = memref.load %rgb[%i2] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %h3 = memref.load %rgb[%i3] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %f0 = arith.extf %h0 : f16 to f32
          %f1 = arith.extf %h1 : f16 to f32
          %f2 = arith.extf %h2 : f16 to f32
          %f3 = arith.extf %h3 : f16 to f32
          %s1 = arith.addf %f0, %f1 : f32
          %s2 = arith.addf %s1, %f2 : f32
          %sum = arith.addf %s2, %f3 : f32
          %pooled = arith.mulf %sum, %quarter : f32
          %out = arith.truncf %pooled : f32 to f16
          %plane_out = arith.muli %ch, %c518400 : index
          %oi = arith.addi %plane_out, %q : index
          memref.store %out, %image[%oi] : memref<1555200xf16, #spirv.storage_class<StorageBuffer>>
        }
      }
      gpu.return
    }
  }
}
