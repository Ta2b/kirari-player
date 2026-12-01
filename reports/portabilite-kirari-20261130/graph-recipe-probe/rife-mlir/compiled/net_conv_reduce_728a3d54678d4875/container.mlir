module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %cst2040_i32 = spirv.Constant 2040 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst742560_i32 = spirv.Constant 742560 : i32
      %cst636480_i32 = spirv.Constant 636480 : i32
      %cst530400_i32 = spirv.Constant 530400 : i32
      %cst424320_i32 = spirv.Constant 424320 : i32
      %cst318240_i32 = spirv.Constant 318240 : i32
      %cst212160_i32 = spirv.Constant 212160 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %cst60_i32 = spirv.Constant 60 : i32
      %cst34_i32 = spirv.Constant 34 : i32
      %cst52_i32 = spirv.Constant 52 : i32
      %cst106080_i32 = spirv.Constant 106080 : i32
      %cst256_i32 = spirv.Constant 256 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_0 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_0 : vector<3xi32>
      %3 = spirv.CompositeExtract %2[1 : i32] : vector<3xi32>
      %__builtin__NumWorkgroups___addr = spirv.mlir.addressof @__builtin__NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>
      %4 = spirv.Load "Input" %__builtin__NumWorkgroups___addr : vector<3xi32>
      %5 = spirv.CompositeExtract %4[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %6 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %7 = spirv.CompositeExtract %6[0 : i32] : vector<3xi32>
      %8 = spirv.IMul %3, %5 : i32
      %9 = spirv.IAdd %8, %1 : i32
      %10 = spirv.IMul %9, %cst256_i32 : i32
      %11 = spirv.IAdd %10, %7 : i32
      %12 = spirv.ULessThan %11, %cst106080_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst2040_i32 : i32
        %14 = spirv.UDiv %13, %cst52_i32 : i32
        %15 = spirv.UMod %13, %cst52_i32 : i32
        %16 = spirv.UDiv %11, %cst60_i32 : i32
        %17 = spirv.UMod %16, %cst34_i32 : i32
        %18 = spirv.UMod %11, %cst60_i32 : i32
        %cst0_i32 = spirv.Constant 0 : i32
        %cst0_i32_1 = spirv.Constant 0 : i32
        %cst1_i32 = spirv.Constant 1 : i32
        %19 = spirv.AccessChain %main_arg_1_addr[%cst0_i32, %11] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %20 = spirv.Load "StorageBuffer" %19 : f32
        %21 = spirv.FAdd %20, %cst_f32 : f32
        %22 = spirv.IAdd %11, %cst106080_i32 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst1_i32_4 = spirv.Constant 1 : i32
        %23 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_2, %22] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %24 = spirv.Load "StorageBuffer" %23 : f32
        %25 = spirv.FAdd %21, %24 : f32
        %26 = spirv.IAdd %11, %cst212160_i32 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst1_i32_7 = spirv.Constant 1 : i32
        %27 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_5, %26] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %28 = spirv.Load "StorageBuffer" %27 : f32
        %29 = spirv.FAdd %25, %28 : f32
        %30 = spirv.IAdd %11, %cst318240_i32 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst0_i32_9 = spirv.Constant 0 : i32
        %cst1_i32_10 = spirv.Constant 1 : i32
        %31 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_8, %30] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %32 = spirv.Load "StorageBuffer" %31 : f32
        %33 = spirv.FAdd %29, %32 : f32
        %34 = spirv.IAdd %11, %cst424320_i32 : i32
        %cst0_i32_11 = spirv.Constant 0 : i32
        %cst0_i32_12 = spirv.Constant 0 : i32
        %cst1_i32_13 = spirv.Constant 1 : i32
        %35 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_11, %34] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %36 = spirv.Load "StorageBuffer" %35 : f32
        %37 = spirv.FAdd %33, %36 : f32
        %38 = spirv.IAdd %11, %cst530400_i32 : i32
        %cst0_i32_14 = spirv.Constant 0 : i32
        %cst0_i32_15 = spirv.Constant 0 : i32
        %cst1_i32_16 = spirv.Constant 1 : i32
        %39 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_14, %38] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %40 = spirv.Load "StorageBuffer" %39 : f32
        %41 = spirv.FAdd %37, %40 : f32
        %42 = spirv.IAdd %11, %cst636480_i32 : i32
        %cst0_i32_17 = spirv.Constant 0 : i32
        %cst0_i32_18 = spirv.Constant 0 : i32
        %cst1_i32_19 = spirv.Constant 1 : i32
        %43 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_17, %42] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %44 = spirv.Load "StorageBuffer" %43 : f32
        %45 = spirv.FAdd %41, %44 : f32
        %46 = spirv.IAdd %11, %cst742560_i32 : i32
        %cst0_i32_20 = spirv.Constant 0 : i32
        %cst0_i32_21 = spirv.Constant 0 : i32
        %cst1_i32_22 = spirv.Constant 1 : i32
        %47 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_20, %46] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %48 = spirv.Load "StorageBuffer" %47 : f32
        %49 = spirv.FAdd %45, %48 : f32
        %cst0_i32_23 = spirv.Constant 0 : i32
        %cst0_i32_24 = spirv.Constant 0 : i32
        %cst1_i32_25 = spirv.Constant 1 : i32
        %50 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_23, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %51 = spirv.Load "StorageBuffer" %50 : f32
        %52 = spirv.FAdd %49, %51 : f32
        %53 = spirv.IMul %14, %cst34_i32 : i32
        %54 = spirv.IAdd %53, %17 : i32
        %55 = spirv.IMul %54, %cst60_i32 : i32
        %56 = spirv.IAdd %55, %18 : i32
        %57 = spirv.IMul %56, %cst64_i32 : i32
        %58 = spirv.IAdd %57, %15 : i32
        %cst0_i32_26 = spirv.Constant 0 : i32
        %cst0_i32_27 = spirv.Constant 0 : i32
        %cst1_i32_28 = spirv.Constant 1 : i32
        %59 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_26, %58] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %59, %52 : f32
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 256, 1, 1
  }
  gpu.module @rife {
    gpu.func @main(%arg0: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg2: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg3: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg4: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg5: memref<?xf32, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} {
      %c2040 = arith.constant 2040 : index
      %c64 = arith.constant 64 : index
      %c742560 = arith.constant 742560 : index
      %c636480 = arith.constant 636480 : index
      %c530400 = arith.constant 530400 : index
      %c424320 = arith.constant 424320 : index
      %c318240 = arith.constant 318240 : index
      %c212160 = arith.constant 212160 : index
      %cst = arith.constant 0.000000e+00 : f32
      %c60 = arith.constant 60 : index
      %c34 = arith.constant 34 : index
      %c52 = arith.constant 52 : index
      %c106080 = arith.constant 106080 : index
      %c256 = arith.constant 256 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c256 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c106080 : index
      scf.if %4 {
        %5 = arith.divui %3, %c2040 : index
        %6 = arith.divui %5, %c52 : index
        %7 = arith.remui %5, %c52 : index
        %8 = arith.divui %3, %c60 : index
        %9 = arith.remui %8, %c34 : index
        %10 = arith.remui %3, %c60 : index
        %11 = memref.load %arg1[%3] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %12 = arith.addf %11, %cst : f32
        %13 = arith.addi %3, %c106080 : index
        %14 = memref.load %arg1[%13] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %15 = arith.addf %12, %14 : f32
        %16 = arith.addi %3, %c212160 : index
        %17 = memref.load %arg1[%16] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %18 = arith.addf %15, %17 : f32
        %19 = arith.addi %3, %c318240 : index
        %20 = memref.load %arg1[%19] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %21 = arith.addf %18, %20 : f32
        %22 = arith.addi %3, %c424320 : index
        %23 = memref.load %arg1[%22] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %24 = arith.addf %21, %23 : f32
        %25 = arith.addi %3, %c530400 : index
        %26 = memref.load %arg1[%25] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %27 = arith.addf %24, %26 : f32
        %28 = arith.addi %3, %c636480 : index
        %29 = memref.load %arg1[%28] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %30 = arith.addf %27, %29 : f32
        %31 = arith.addi %3, %c742560 : index
        %32 = memref.load %arg1[%31] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %33 = arith.addf %30, %32 : f32
        %34 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %35 = arith.addf %33, %34 : f32
        %36 = arith.muli %6, %c34 : index
        %37 = arith.addi %36, %9 : index
        %38 = arith.muli %37, %c60 : index
        %39 = arith.addi %38, %10 : index
        %40 = arith.muli %39, %c64 : index
        %41 = arith.addi %40, %7 : index
        memref.store %35, %arg5[%41] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

