module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst256_i32 = spirv.Constant 256 : i32
      %cst12_i32 = spirv.Constant 12 : i32
      %cst11_i32 = spirv.Constant 11 : i32
      %cst10_i32 = spirv.Constant 10 : i32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst7_i32 = spirv.Constant 7 : i32
      %cst6_i32 = spirv.Constant 6 : i32
      %cst5_i32 = spirv.Constant 5 : i32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst0_i32_1 = spirv.Constant 0 : i32
      %cst0_i32_2 = spirv.Constant 0 : i32
      %cst1_i32_3 = spirv.Constant 1 : i32
      %0 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_1, %cst1_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %1 = spirv.Load "PushConstant" %0 : i32
      %cst0_i32_4 = spirv.Constant 0 : i32
      %cst0_i32_5 = spirv.Constant 0 : i32
      %cst1_i32_6 = spirv.Constant 1 : i32
      %2 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_4, %cst2_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %3 = spirv.Load "PushConstant" %2 : i32
      %cst0_i32_7 = spirv.Constant 0 : i32
      %cst0_i32_8 = spirv.Constant 0 : i32
      %cst1_i32_9 = spirv.Constant 1 : i32
      %4 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_7, %cst3_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %5 = spirv.Load "PushConstant" %4 : i32
      %cst0_i32_10 = spirv.Constant 0 : i32
      %cst0_i32_11 = spirv.Constant 0 : i32
      %cst1_i32_12 = spirv.Constant 1 : i32
      %6 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_10, %cst4_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %7 = spirv.Load "PushConstant" %6 : i32
      %cst0_i32_13 = spirv.Constant 0 : i32
      %cst0_i32_14 = spirv.Constant 0 : i32
      %cst1_i32_15 = spirv.Constant 1 : i32
      %8 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_13, %cst5_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %9 = spirv.Load "PushConstant" %8 : i32
      %cst0_i32_16 = spirv.Constant 0 : i32
      %cst0_i32_17 = spirv.Constant 0 : i32
      %cst1_i32_18 = spirv.Constant 1 : i32
      %10 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_16, %cst6_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %11 = spirv.Load "PushConstant" %10 : i32
      %cst0_i32_19 = spirv.Constant 0 : i32
      %cst0_i32_20 = spirv.Constant 0 : i32
      %cst1_i32_21 = spirv.Constant 1 : i32
      %12 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_19, %cst7_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %13 = spirv.Load "PushConstant" %12 : i32
      %cst0_i32_22 = spirv.Constant 0 : i32
      %cst0_i32_23 = spirv.Constant 0 : i32
      %cst1_i32_24 = spirv.Constant 1 : i32
      %14 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_22, %cst8_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %15 = spirv.Load "PushConstant" %14 : i32
      %cst0_i32_25 = spirv.Constant 0 : i32
      %cst0_i32_26 = spirv.Constant 0 : i32
      %cst1_i32_27 = spirv.Constant 1 : i32
      %16 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_25, %cst9_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %17 = spirv.Load "PushConstant" %16 : i32
      %cst0_i32_28 = spirv.Constant 0 : i32
      %cst0_i32_29 = spirv.Constant 0 : i32
      %cst1_i32_30 = spirv.Constant 1 : i32
      %18 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_28, %cst10_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %19 = spirv.Load "PushConstant" %18 : i32
      %cst0_i32_31 = spirv.Constant 0 : i32
      %cst0_i32_32 = spirv.Constant 0 : i32
      %cst1_i32_33 = spirv.Constant 1 : i32
      %20 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_31, %cst11_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %21 = spirv.Load "PushConstant" %20 : i32
      %cst0_i32_34 = spirv.Constant 0 : i32
      %cst0_i32_35 = spirv.Constant 0 : i32
      %cst1_i32_36 = spirv.Constant 1 : i32
      %22 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_34, %cst12_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<13 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %23 = spirv.Load "PushConstant" %22 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %24 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %25 = spirv.CompositeExtract %24[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_37 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %26 = spirv.Load "Input" %__builtin__WorkgroupId___addr_37 : vector<3xi32>
      %27 = spirv.CompositeExtract %26[1 : i32] : vector<3xi32>
      %__builtin__NumWorkgroups___addr = spirv.mlir.addressof @__builtin__NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>
      %28 = spirv.Load "Input" %__builtin__NumWorkgroups___addr : vector<3xi32>
      %29 = spirv.CompositeExtract %28[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %30 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %31 = spirv.CompositeExtract %30[0 : i32] : vector<3xi32>
      %32 = spirv.IMul %27, %29 : i32
      %33 = spirv.IAdd %32, %25 : i32
      %34 = spirv.IMul %33, %cst256_i32 : i32
      %35 = spirv.IAdd %34, %31 : i32
      %36 = spirv.IMul %11, %13 : i32
      %37 = spirv.IMul %36, %15 : i32
      %38 = spirv.IMul %37, %17 : i32
      %39 = spirv.ULessThan %35, %38 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %39, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %40 = spirv.IMul %17, %15 : i32
        %41 = spirv.UDiv %35, %40 : i32
        %42 = spirv.UDiv %35, %13 : i32
        %43 = spirv.UDiv %41, %13 : i32
        %44 = spirv.UMod %41, %13 : i32
        %45 = spirv.UDiv %35, %17 : i32
        %46 = spirv.UMod %45, %15 : i32
        %47 = spirv.UMod %35, %17 : i32
        %48 = spirv.UDiv %42, %40 : i32
        %49 = spirv.UMod %35, %13 : i32
        %50 = spirv.UDiv %42, %17 : i32
        %51 = spirv.UMod %50, %15 : i32
        %52 = spirv.UMod %42, %17 : i32
        %53 = spirv.IEqual %19, %cst0_i32 : i32
        %54 = spirv.Select %53, %43, %48 : i1, i32
        %55 = spirv.Select %53, %44, %49 : i1, i32
        %56 = spirv.Select %53, %46, %51 : i1, i32
        %57 = spirv.Select %53, %47, %52 : i1, i32
        %58 = spirv.UMod %56, %23 : i32
        %59 = spirv.IMul %58, %23 : i32
        %60 = spirv.UMod %57, %23 : i32
        %61 = spirv.IAdd %59, %60 : i32
        %62 = spirv.IMul %61, %13 : i32
        %63 = spirv.IAdd %62, %55 : i32
        %64 = spirv.UDiv %56, %23 : i32
        %65 = spirv.UDiv %57, %23 : i32
        %66 = spirv.IMul %54, %1 : i32
        %67 = spirv.IAdd %66, %63 : i32
        %68 = spirv.IMul %67, %3 : i32
        %69 = spirv.IAdd %68, %64 : i32
        %70 = spirv.IMul %69, %5 : i32
        %71 = spirv.IAdd %70, %65 : i32
        %72 = spirv.IMul %54, %3 : i32
        %73 = spirv.IAdd %72, %64 : i32
        %74 = spirv.IMul %73, %5 : i32
        %75 = spirv.IAdd %74, %65 : i32
        %76 = spirv.IMul %75, %9 : i32
        %77 = spirv.IAdd %76, %63 : i32
        %78 = spirv.IEqual %7, %cst0_i32 : i32
        %79 = spirv.Select %78, %71, %77 : i1, i32
        %cst0_i32_38 = spirv.Constant 0 : i32
        %cst0_i32_39 = spirv.Constant 0 : i32
        %cst1_i32_40 = spirv.Constant 1 : i32
        %80 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_38, %79] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %81 = spirv.Load "StorageBuffer" %80 : f16
        %82 = spirv.FConvert %81 : f16 to f32
        %83 = spirv.IMul %54, %13 : i32
        %84 = spirv.IAdd %83, %55 : i32
        %85 = spirv.IMul %84, %15 : i32
        %86 = spirv.IAdd %85, %56 : i32
        %87 = spirv.IMul %86, %17 : i32
        %88 = spirv.IAdd %87, %57 : i32
        %89 = spirv.IMul %54, %15 : i32
        %90 = spirv.IAdd %89, %56 : i32
        %91 = spirv.IMul %90, %17 : i32
        %92 = spirv.IAdd %91, %57 : i32
        %93 = spirv.IMul %92, %21 : i32
        %94 = spirv.IAdd %93, %55 : i32
        %95 = spirv.IEqual %19, %cst0_i32 : i32
        %96 = spirv.Select %95, %88, %94 : i1, i32
        %97 = spirv.IsNan %82 : f32
        %98 = spirv.IsNan %82 : f32
        %99 = spirv.LogicalOr %97, %98 : i1
        %100 = spirv.GL.FClamp %82, %cst_f32_0, %cst_f32 : f32
        %101 = spirv.Select %99, %82, %100 : i1, f32
        %102 = spirv.FConvert %101 : f32 to f16
        %cst0_i32_41 = spirv.Constant 0 : i32
        %cst0_i32_42 = spirv.Constant 0 : i32
        %cst1_i32_43 = spirv.Constant 1 : i32
        %103 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_41, %96] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %103, %102 : f16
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
    gpu.func @main(%arg0: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<13xi32, #spirv.storage_class<PushConstant>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} {
      %cst = arith.constant 6.550400e+04 : f32
      %cst_0 = arith.constant -6.550400e+04 : f32
      %c256 = arith.constant 256 : index
      %c12 = arith.constant 12 : index
      %c11 = arith.constant 11 : index
      %c10 = arith.constant 10 : index
      %c9 = arith.constant 9 : index
      %c8 = arith.constant 8 : index
      %c7 = arith.constant 7 : index
      %c6 = arith.constant 6 : index
      %c5 = arith.constant 5 : index
      %c4 = arith.constant 4 : index
      %c3 = arith.constant 3 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %0 = memref.load %arg2[%c1] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %1 = arith.index_castui %0 : i32 to index
      %2 = memref.load %arg2[%c2] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %3 = arith.index_castui %2 : i32 to index
      %4 = memref.load %arg2[%c3] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %5 = arith.index_castui %4 : i32 to index
      %6 = memref.load %arg2[%c4] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %7 = arith.index_castui %6 : i32 to index
      %8 = memref.load %arg2[%c5] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %9 = arith.index_castui %8 : i32 to index
      %10 = memref.load %arg2[%c6] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %11 = arith.index_castui %10 : i32 to index
      %12 = memref.load %arg2[%c7] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %13 = arith.index_castui %12 : i32 to index
      %14 = memref.load %arg2[%c8] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %15 = arith.index_castui %14 : i32 to index
      %16 = memref.load %arg2[%c9] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %17 = arith.index_castui %16 : i32 to index
      %18 = memref.load %arg2[%c10] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %19 = arith.index_castui %18 : i32 to index
      %20 = memref.load %arg2[%c11] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %21 = arith.index_castui %20 : i32 to index
      %22 = memref.load %arg2[%c12] : memref<13xi32, #spirv.storage_class<PushConstant>>
      %23 = arith.index_castui %22 : i32 to index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %24 = arith.muli %block_id_y, %grid_dim_x : index
      %25 = arith.addi %24, %block_id_x : index
      %26 = arith.muli %25, %c256 : index
      %27 = arith.addi %26, %thread_id_x : index
      %28 = arith.muli %11, %13 : index
      %29 = arith.muli %28, %15 : index
      %30 = arith.muli %29, %17 : index
      %31 = arith.cmpi ult, %27, %30 : index
      scf.if %31 {
        %32 = arith.muli %17, %15 : index
        %33 = arith.divui %27, %32 : index
        %34 = arith.divui %27, %13 : index
        %35 = arith.divui %33, %13 : index
        %36 = arith.remui %33, %13 : index
        %37 = arith.divui %27, %17 : index
        %38 = arith.remui %37, %15 : index
        %39 = arith.remui %27, %17 : index
        %40 = arith.divui %34, %32 : index
        %41 = arith.remui %27, %13 : index
        %42 = arith.divui %34, %17 : index
        %43 = arith.remui %42, %15 : index
        %44 = arith.remui %34, %17 : index
        %45 = arith.cmpi eq, %19, %c0 : index
        %46 = arith.select %45, %35, %40 : index
        %47 = arith.select %45, %36, %41 : index
        %48 = arith.select %45, %38, %43 : index
        %49 = arith.select %45, %39, %44 : index
        %50 = arith.remui %48, %23 : index
        %51 = arith.muli %50, %23 : index
        %52 = arith.remui %49, %23 : index
        %53 = arith.addi %51, %52 : index
        %54 = arith.muli %53, %13 : index
        %55 = arith.addi %54, %47 : index
        %56 = arith.divui %48, %23 : index
        %57 = arith.divui %49, %23 : index
        %58 = arith.muli %46, %1 : index
        %59 = arith.addi %58, %55 : index
        %60 = arith.muli %59, %3 : index
        %61 = arith.addi %60, %56 : index
        %62 = arith.muli %61, %5 : index
        %63 = arith.addi %62, %57 : index
        %64 = arith.muli %46, %3 : index
        %65 = arith.addi %64, %56 : index
        %66 = arith.muli %65, %5 : index
        %67 = arith.addi %66, %57 : index
        %68 = arith.muli %67, %9 : index
        %69 = arith.addi %68, %55 : index
        %70 = arith.cmpi eq, %7, %c0 : index
        %71 = arith.select %70, %63, %69 : index
        %72 = memref.load %arg0[%71] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %73 = arith.extf %72 : f16 to f32
        %74 = arith.muli %46, %13 : index
        %75 = arith.addi %74, %47 : index
        %76 = arith.muli %75, %15 : index
        %77 = arith.addi %76, %48 : index
        %78 = arith.muli %77, %17 : index
        %79 = arith.addi %78, %49 : index
        %80 = arith.muli %46, %15 : index
        %81 = arith.addi %80, %48 : index
        %82 = arith.muli %81, %17 : index
        %83 = arith.addi %82, %49 : index
        %84 = arith.muli %83, %21 : index
        %85 = arith.addi %84, %47 : index
        %86 = arith.cmpi eq, %19, %c0 : index
        %87 = arith.select %86, %79, %85 : index
        %88 = arith.cmpf uno, %73, %73 : f32
        %89 = spirv.GL.FClamp %73, %cst_0, %cst : f32
        %90 = arith.select %88, %73, %89 : f32
        %91 = arith.truncf %90 : f32 to f16
        memref.store %91, %arg1[%87] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

