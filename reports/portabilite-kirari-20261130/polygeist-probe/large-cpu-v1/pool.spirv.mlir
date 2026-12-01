module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__pool_kernels Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @pool_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @pool_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.array<1555200 x f16, stride=2> [0])>, StorageBuffer>
    spirv.func @pool() "None" {
      %pool_arg_0_addr = spirv.mlir.addressof @pool_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>
      %pool_arg_1_addr = spirv.mlir.addressof @pool_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.array<1555200 x f16, stride=2> [0])>, StorageBuffer>
      %cst0_i32 = spirv.Constant 0 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst540_i32 = spirv.Constant 540 : i32
      %cst960_i32 = spirv.Constant 960 : i32
      %cst1920_i32 = spirv.Constant 1920 : i32
      %cst518400_i32 = spirv.Constant 518400 : i32
      %cst2073600_i32 = spirv.Constant 2073600 : i32
      %cst_f32 = spirv.Constant 2.500000e-01 : f32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_0 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_0 : vector<3xi32>
      %3 = spirv.CompositeExtract %2[1 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %4 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %5 = spirv.CompositeExtract %4[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr_1 = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %6 = spirv.Load "Input" %__builtin__LocalInvocationId___addr_1 : vector<3xi32>
      %7 = spirv.CompositeExtract %6[1 : i32] : vector<3xi32>
      %8 = spirv.IMul %1, %cst16_i32 : i32
      %9 = spirv.IMul %3, %cst16_i32 : i32
      %10 = spirv.IAdd %8, %5 : i32
      %11 = spirv.IAdd %9, %7 : i32
      %12 = spirv.ULessThan %10, %cst960_i32 : i32
      %13 = spirv.ULessThan %11, %cst540_i32 : i32
      %14 = spirv.LogicalAnd %12, %13 : i1
      spirv.mlir.selection {
        spirv.BranchConditional %14, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %15 = spirv.IMul %11, %cst2_i32 : i32
        %16 = spirv.IMul %10, %cst2_i32 : i32
        %17 = spirv.IMul %15, %cst1920_i32 : i32
        %18 = spirv.IAdd %17, %16 : i32
        %19 = spirv.IMul %11, %cst960_i32 : i32
        %20 = spirv.IAdd %19, %10 : i32
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32 : i32)
        ^bb1(%21: i32):  // 2 preds: ^bb0, ^bb2
          %22 = spirv.SLessThan %21, %cst3_i32 : i32
          spirv.BranchConditional %22, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %23 = spirv.IMul %21, %cst2073600_i32 : i32
          %24 = spirv.IAdd %23, %18 : i32
          %25 = spirv.IAdd %24, %cst1_i32 : i32
          %26 = spirv.IAdd %24, %cst1920_i32 : i32
          %27 = spirv.IAdd %26, %cst1_i32 : i32
          %cst0_i32_2 = spirv.Constant 0 : i32
          %cst0_i32_3 = spirv.Constant 0 : i32
          %cst1_i32_4 = spirv.Constant 1 : i32
          %28 = spirv.InBoundsAccessChain %pool_arg_0_addr[%cst0_i32_2, %24] : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
          %29 = spirv.Load "StorageBuffer" %28 : f16
          %cst0_i32_5 = spirv.Constant 0 : i32
          %cst0_i32_6 = spirv.Constant 0 : i32
          %cst1_i32_7 = spirv.Constant 1 : i32
          %30 = spirv.InBoundsAccessChain %pool_arg_0_addr[%cst0_i32_5, %25] : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
          %31 = spirv.Load "StorageBuffer" %30 : f16
          %cst0_i32_8 = spirv.Constant 0 : i32
          %cst0_i32_9 = spirv.Constant 0 : i32
          %cst1_i32_10 = spirv.Constant 1 : i32
          %32 = spirv.InBoundsAccessChain %pool_arg_0_addr[%cst0_i32_8, %26] : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
          %33 = spirv.Load "StorageBuffer" %32 : f16
          %cst0_i32_11 = spirv.Constant 0 : i32
          %cst0_i32_12 = spirv.Constant 0 : i32
          %cst1_i32_13 = spirv.Constant 1 : i32
          %34 = spirv.InBoundsAccessChain %pool_arg_0_addr[%cst0_i32_11, %27] : !spirv.ptr<!spirv.struct<(!spirv.array<6220800 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
          %35 = spirv.Load "StorageBuffer" %34 : f16
          %36 = spirv.FConvert %29 : f16 to f32
          %37 = spirv.FConvert %31 : f16 to f32
          %38 = spirv.FConvert %33 : f16 to f32
          %39 = spirv.FConvert %35 : f16 to f32
          %40 = spirv.FAdd %36, %37 : f32
          %41 = spirv.FAdd %40, %38 : f32
          %42 = spirv.FAdd %41, %39 : f32
          %43 = spirv.FMul %42, %cst_f32 : f32
          %44 = spirv.FConvert %43 : f32 to f16
          %45 = spirv.IMul %21, %cst518400_i32 : i32
          %46 = spirv.IAdd %45, %20 : i32
          %cst0_i32_14 = spirv.Constant 0 : i32
          %cst0_i32_15 = spirv.Constant 0 : i32
          %cst1_i32_16 = spirv.Constant 1 : i32
          %47 = spirv.InBoundsAccessChain %pool_arg_1_addr[%cst0_i32_14, %46] : !spirv.ptr<!spirv.struct<(!spirv.array<1555200 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
          spirv.Store "StorageBuffer" %47, %44 : f16
          %48 = spirv.IAdd %21, %cst1_i32 : i32
          spirv.Branch ^bb1(%48 : i32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @pool, @__builtin__WorkgroupId__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @pool "LocalSize", 16, 16, 1
  }
  gpu.module @pool_kernels {
    gpu.func @pool(%arg0: memref<6220800xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<1555200xf16, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16, 16, 1]>} {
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
      %cst = arith.constant 2.500000e-01 : f32
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %thread_id_x = gpu.thread_id x
      %thread_id_y = gpu.thread_id y
      %0 = arith.muli %block_id_x, %c16 : index
      %1 = arith.muli %block_id_y, %c16 : index
      %2 = arith.addi %0, %thread_id_x : index
      %3 = arith.addi %1, %thread_id_y : index
      %4 = arith.cmpi ult, %2, %c960 : index
      %5 = arith.cmpi ult, %3, %c540 : index
      %6 = arith.andi %4, %5 : i1
      scf.if %6 {
        %7 = arith.muli %3, %c2 : index
        %8 = arith.muli %2, %c2 : index
        %9 = arith.muli %7, %c1920 : index
        %10 = arith.addi %9, %8 : index
        %11 = arith.muli %3, %c960 : index
        %12 = arith.addi %11, %2 : index
        scf.for %arg2 = %c0 to %c3 step %c1 {
          %13 = arith.muli %arg2, %c2073600 : index
          %14 = arith.addi %13, %10 : index
          %15 = arith.addi %14, %c1 : index
          %16 = arith.addi %14, %c1920 : index
          %17 = arith.addi %16, %c1 : index
          %18 = memref.load %arg0[%14] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %19 = memref.load %arg0[%15] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %20 = memref.load %arg0[%16] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %21 = memref.load %arg0[%17] : memref<6220800xf16, #spirv.storage_class<StorageBuffer>>
          %22 = arith.extf %18 : f16 to f32
          %23 = arith.extf %19 : f16 to f32
          %24 = arith.extf %20 : f16 to f32
          %25 = arith.extf %21 : f16 to f32
          %26 = arith.addf %22, %23 : f32
          %27 = arith.addf %26, %24 : f32
          %28 = arith.addf %27, %25 : f32
          %29 = arith.mulf %28, %cst : f32
          %30 = arith.truncf %29 : f32 to f16
          %31 = arith.muli %arg2, %c518400 : index
          %32 = arith.addi %31, %12 : index
          memref.store %30, %arg1[%32] : memref<1555200xf16, #spirv.storage_class<StorageBuffer>>
        }
      }
      gpu.return
    }
  }
}

