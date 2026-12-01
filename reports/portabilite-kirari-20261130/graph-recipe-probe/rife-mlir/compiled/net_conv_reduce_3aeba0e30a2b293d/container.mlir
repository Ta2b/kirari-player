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
      %cst_f32 = spirv.Constant 2.000000e-01 : f32
      %cst2741760_i32 = spirv.Constant 2741760 : i32
      %cst2350080_i32 = spirv.Constant 2350080 : i32
      %cst1958400_i32 = spirv.Constant 1958400 : i32
      %cst1566720_i32 = spirv.Constant 1566720 : i32
      %cst1175040_i32 = spirv.Constant 1175040 : i32
      %cst783360_i32 = spirv.Constant 783360 : i32
      %cst_f32_0 = spirv.Constant 0.000000e+00 : f32
      %cst60_i32 = spirv.Constant 60 : i32
      %cst34_i32 = spirv.Constant 34 : i32
      %cst192_i32 = spirv.Constant 192 : i32
      %cst391680_i32 = spirv.Constant 391680 : i32
      %cst256_i32 = spirv.Constant 256 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_1 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_1 : vector<3xi32>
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
      %12 = spirv.ULessThan %11, %cst391680_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst2040_i32 : i32
        %14 = spirv.UDiv %13, %cst192_i32 : i32
        %15 = spirv.UMod %13, %cst192_i32 : i32
        %16 = spirv.UDiv %11, %cst60_i32 : i32
        %17 = spirv.UMod %16, %cst34_i32 : i32
        %18 = spirv.UMod %11, %cst60_i32 : i32
        %cst0_i32 = spirv.Constant 0 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst1_i32 = spirv.Constant 1 : i32
        %19 = spirv.AccessChain %main_arg_1_addr[%cst0_i32, %11] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %20 = spirv.Load "StorageBuffer" %19 : f32
        %21 = spirv.FAdd %20, %cst_f32_0 : f32
        %22 = spirv.IAdd %11, %cst391680_i32 : i32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst1_i32_5 = spirv.Constant 1 : i32
        %23 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_3, %22] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %24 = spirv.Load "StorageBuffer" %23 : f32
        %25 = spirv.FAdd %21, %24 : f32
        %26 = spirv.IAdd %11, %cst783360_i32 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst1_i32_8 = spirv.Constant 1 : i32
        %27 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_6, %26] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %28 = spirv.Load "StorageBuffer" %27 : f32
        %29 = spirv.FAdd %25, %28 : f32
        %30 = spirv.IAdd %11, %cst1175040_i32 : i32
        %cst0_i32_9 = spirv.Constant 0 : i32
        %cst0_i32_10 = spirv.Constant 0 : i32
        %cst1_i32_11 = spirv.Constant 1 : i32
        %31 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_9, %30] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %32 = spirv.Load "StorageBuffer" %31 : f32
        %33 = spirv.FAdd %29, %32 : f32
        %34 = spirv.IAdd %11, %cst1566720_i32 : i32
        %cst0_i32_12 = spirv.Constant 0 : i32
        %cst0_i32_13 = spirv.Constant 0 : i32
        %cst1_i32_14 = spirv.Constant 1 : i32
        %35 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_12, %34] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %36 = spirv.Load "StorageBuffer" %35 : f32
        %37 = spirv.FAdd %33, %36 : f32
        %38 = spirv.IAdd %11, %cst1958400_i32 : i32
        %cst0_i32_15 = spirv.Constant 0 : i32
        %cst0_i32_16 = spirv.Constant 0 : i32
        %cst1_i32_17 = spirv.Constant 1 : i32
        %39 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_15, %38] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %40 = spirv.Load "StorageBuffer" %39 : f32
        %41 = spirv.FAdd %37, %40 : f32
        %42 = spirv.IAdd %11, %cst2350080_i32 : i32
        %cst0_i32_18 = spirv.Constant 0 : i32
        %cst0_i32_19 = spirv.Constant 0 : i32
        %cst1_i32_20 = spirv.Constant 1 : i32
        %43 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_18, %42] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %44 = spirv.Load "StorageBuffer" %43 : f32
        %45 = spirv.FAdd %41, %44 : f32
        %46 = spirv.IAdd %11, %cst2741760_i32 : i32
        %cst0_i32_21 = spirv.Constant 0 : i32
        %cst0_i32_22 = spirv.Constant 0 : i32
        %cst1_i32_23 = spirv.Constant 1 : i32
        %47 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_21, %46] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %48 = spirv.Load "StorageBuffer" %47 : f32
        %49 = spirv.FAdd %45, %48 : f32
        %cst0_i32_24 = spirv.Constant 0 : i32
        %cst0_i32_25 = spirv.Constant 0 : i32
        %cst1_i32_26 = spirv.Constant 1 : i32
        %50 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_24, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %51 = spirv.Load "StorageBuffer" %50 : f32
        %52 = spirv.FAdd %49, %51 : f32
        %53 = spirv.IMul %14, %cst34_i32 : i32
        %54 = spirv.IAdd %53, %17 : i32
        %55 = spirv.IMul %54, %cst60_i32 : i32
        %56 = spirv.IAdd %55, %18 : i32
        %57 = spirv.IMul %56, %cst192_i32 : i32
        %58 = spirv.IAdd %57, %15 : i32
        %cst0_i32_27 = spirv.Constant 0 : i32
        %cst0_i32_28 = spirv.Constant 0 : i32
        %cst1_i32_29 = spirv.Constant 1 : i32
        %59 = spirv.AccessChain %main_arg_4_addr[%cst0_i32_27, %58] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %60 = spirv.Load "StorageBuffer" %59 : f32
        %61 = spirv.FAdd %52, %60 : f32
        %62 = spirv.FOrdLessThan %61, %cst_f32_0 : f32
        %63 = spirv.FMul %61, %cst_f32 : f32
        %64 = spirv.Select %62, %63, %61 : i1, f32
        %65 = spirv.IMul %14, %cst34_i32 : i32
        %66 = spirv.IAdd %65, %17 : i32
        %67 = spirv.IMul %66, %cst60_i32 : i32
        %68 = spirv.IAdd %67, %18 : i32
        %69 = spirv.IMul %68, %cst192_i32 : i32
        %70 = spirv.IAdd %69, %15 : i32
        %cst0_i32_30 = spirv.Constant 0 : i32
        %cst0_i32_31 = spirv.Constant 0 : i32
        %cst1_i32_32 = spirv.Constant 1 : i32
        %71 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_30, %70] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %71, %64 : f32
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
      %cst = arith.constant 2.000000e-01 : f32
      %c2741760 = arith.constant 2741760 : index
      %c2350080 = arith.constant 2350080 : index
      %c1958400 = arith.constant 1958400 : index
      %c1566720 = arith.constant 1566720 : index
      %c1175040 = arith.constant 1175040 : index
      %c783360 = arith.constant 783360 : index
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c60 = arith.constant 60 : index
      %c34 = arith.constant 34 : index
      %c192 = arith.constant 192 : index
      %c391680 = arith.constant 391680 : index
      %c256 = arith.constant 256 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c256 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c391680 : index
      scf.if %4 {
        %5 = arith.divui %3, %c2040 : index
        %6 = arith.divui %5, %c192 : index
        %7 = arith.remui %5, %c192 : index
        %8 = arith.divui %3, %c60 : index
        %9 = arith.remui %8, %c34 : index
        %10 = arith.remui %3, %c60 : index
        %11 = memref.load %arg1[%3] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %12 = arith.addf %11, %cst_0 : f32
        %13 = arith.addi %3, %c391680 : index
        %14 = memref.load %arg1[%13] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %15 = arith.addf %12, %14 : f32
        %16 = arith.addi %3, %c783360 : index
        %17 = memref.load %arg1[%16] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %18 = arith.addf %15, %17 : f32
        %19 = arith.addi %3, %c1175040 : index
        %20 = memref.load %arg1[%19] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %21 = arith.addf %18, %20 : f32
        %22 = arith.addi %3, %c1566720 : index
        %23 = memref.load %arg1[%22] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %24 = arith.addf %21, %23 : f32
        %25 = arith.addi %3, %c1958400 : index
        %26 = memref.load %arg1[%25] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %27 = arith.addf %24, %26 : f32
        %28 = arith.addi %3, %c2350080 : index
        %29 = memref.load %arg1[%28] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %30 = arith.addf %27, %29 : f32
        %31 = arith.addi %3, %c2741760 : index
        %32 = memref.load %arg1[%31] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %33 = arith.addf %30, %32 : f32
        %34 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %35 = arith.addf %33, %34 : f32
        %36 = arith.muli %6, %c34 : index
        %37 = arith.addi %36, %9 : index
        %38 = arith.muli %37, %c60 : index
        %39 = arith.addi %38, %10 : index
        %40 = arith.muli %39, %c192 : index
        %41 = arith.addi %40, %7 : index
        %42 = memref.load %arg4[%41] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %43 = arith.addf %35, %42 : f32
        %44 = arith.cmpf olt, %43, %cst_0 : f32
        %45 = arith.mulf %43, %cst : f32
        %46 = arith.select %44, %45, %43 : f32
        %47 = arith.muli %6, %c34 : index
        %48 = arith.addi %47, %9 : index
        %49 = arith.muli %48, %c60 : index
        %50 = arith.addi %49, %10 : index
        %51 = arith.muli %50, %c192 : index
        %52 = arith.addi %51, %7 : index
        memref.store %46, %arg5[%52] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

