module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  gpu.module @conv_kernel {
    gpu.func @conv(%x: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>, %w: memref<36864xf16, #spirv.storage_class<StorageBuffer>>, %b: memref<64xf16, #spirv.storage_class<StorageBuffer>>, %out: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16,8,1]>} {
      %zero = arith.constant 0 : index
      %one = arith.constant 1 : index
      %wgroup_x = arith.constant 16 : index
      %wgroup_y = arith.constant 8 : index
      %width = arith.constant 960 : index
      %height = arith.constant 540 : index
      %cout = arith.constant 64 : index
      %cin = arith.constant 64 : index
      %out_w = arith.constant 960 : index
      %out_h = arith.constant 540 : index
      %kw = arith.constant 3 : index
      %tap = arith.constant 9 : index
      %k_end = arith.constant 576 : index
      %stride_y = arith.constant 1 : index
      %stride_x = arith.constant 1 : index
      %dilation_y = arith.constant 1 : index
      %dilation_x = arith.constant 1 : index
      %pad_y = arith.constant 1 : index
      %pad_x = arith.constant 1 : index
      %cin_group = arith.constant 64 : index
      %cout_group = arith.constant 64 : index
      %fzero = arith.constant 0.0 : f32
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %z = gpu.block_id z
      %tx = gpu.thread_id x
      %ty = gpu.thread_id y
      %base_x = arith.muli %bx, %wgroup_x : index
      %base_y = arith.muli %by, %wgroup_y : index
      %x_coord = arith.addi %base_x, %tx : index
      %y = arith.addi %base_y, %ty : index
      %co = arith.remui %z, %cout : index
      %batch = arith.divui %z, %cout : index
      %group = arith.divui %co, %cout_group : index
      %co_local = arith.remui %co, %cout_group : index
      %ci_base = arith.muli %group, %cin_group : index
      %in_x = arith.cmpi ult, %x_coord, %out_w : index
      %in_y = arith.cmpi ult, %y, %out_h : index
      %in_bounds = arith.andi %in_x, %in_y : i1
      scf.if %in_bounds {
        %final = scf.for %k = %zero to %k_end step %one iter_args(%sum = %fzero) -> f32 {
          %ci_local = arith.divui %k, %tap : index
          %c = arith.addi %ci_base, %ci_local : index
          %t = arith.remui %k, %tap : index
          %ky = arith.divui %t, %kw : index
          %kx = arith.remui %t, %kw : index
          %d_y = arith.muli %ky, %dilation_y : index
          %strided_y = arith.muli %y, %stride_y : index
          %plus_y = arith.addi %strided_y, %d_y : index
          %p_y = arith.subi %plus_y, %pad_y : index
          %ok_y = arith.cmpi ult, %p_y, %height : index
          %d_x = arith.muli %kx, %dilation_x : index
          %strided_x = arith.muli %x_coord, %stride_x : index
          %plus_x = arith.addi %strided_x, %d_x : index
          %p_x = arith.subi %plus_x, %pad_x : index
          %ok_x = arith.cmpi ult, %p_x, %width : index
          %inside = arith.andi %ok_y, %ok_x : i1
          %next = scf.if %inside -> f32 {
            %nci = arith.muli %batch, %cin : index
            %nc = arith.addi %nci, %c : index
            %nch = arith.muli %nc, %height : index
            %ncy = arith.addi %nch, %p_y : index
            %ncyw = arith.muli %ncy, %width : index
            %src_index = arith.addi %ncyw, %p_x : index
            %w_major = arith.muli %co, %cin_group : index
            %w_channel = arith.addi %w_major, %ci_local : index
            %w_base = arith.muli %w_channel, %tap : index
            %w_index = arith.addi %w_base, %t : index
            %activation = memref.load %x[%src_index] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %weight = memref.load %w[%w_index] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
          %activation_f32 = arith.extf %activation : f16 to f32
          %weight_f32 = arith.extf %weight : f16 to f32
            %product = arith.mulf %activation_f32, %weight_f32 : f32
            %partial = arith.addf %sum, %product : f32
            scf.yield %partial : f32
          } else {
            scf.yield %sum : f32
          }
          scf.yield %next : f32
        }
        %bval = memref.load %b[%co] : memref<64xf16, #spirv.storage_class<StorageBuffer>>
        %bias_f32 = arith.extf %bval : f16 to f32
        %biased = arith.addf %final, %bias_f32 : f32
        %rounded = arith.truncf %biased : f32 to f16
        %out_base = arith.muli %z, %out_h : index
        %out_row = arith.addi %out_base, %y : index
        %out_row_w = arith.muli %out_row, %out_w : index
        %out_index = arith.addi %out_row_w, %x_coord : index
        memref.store %rounded, %out[%out_index] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}
