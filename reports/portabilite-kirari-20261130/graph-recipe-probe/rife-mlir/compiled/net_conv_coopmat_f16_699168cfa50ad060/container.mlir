module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %cst576_i32 = spirv.Constant 576 : i32
      %cst32640_i32 = spirv.Constant 32640 : i32
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst_f32_1 = spirv.Constant 2.000000e-01 : f32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst_f32_2 = spirv.Constant 0.000000e+00 : f32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst240_i32 = spirv.Constant 240 : i32
      %cst136_i32 = spirv.Constant 136 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst2088960_i32 = spirv.Constant 2088960 : i32
      %cst128_i32 = spirv.Constant 128 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_3 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_3 : vector<3xi32>
      %3 = spirv.CompositeExtract %2[1 : i32] : vector<3xi32>
      %__builtin__NumWorkgroups___addr = spirv.mlir.addressof @__builtin__NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>
      %4 = spirv.Load "Input" %__builtin__NumWorkgroups___addr : vector<3xi32>
      %5 = spirv.CompositeExtract %4[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %6 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %7 = spirv.CompositeExtract %6[0 : i32] : vector<3xi32>
      %8 = spirv.IMul %3, %5 : i32
      %9 = spirv.IAdd %8, %1 : i32
      %10 = spirv.IMul %9, %cst128_i32 : i32
      %11 = spirv.IAdd %10, %7 : i32
      %12 = spirv.ULessThan %11, %cst2088960_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst32640_i32 : i32
        %14 = spirv.UDiv %13, %cst64_i32 : i32
        %15 = spirv.UMod %13, %cst64_i32 : i32
        %16 = spirv.UDiv %11, %cst240_i32 : i32
        %17 = spirv.UMod %16, %cst136_i32 : i32
        %18 = spirv.UMod %11, %cst240_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32_2 : i32, f32)
        ^bb1(%50: i32, %51: f32):  // 2 preds: ^bb0, ^bb2
          %52 = spirv.SLessThan %50, %cst576_i32 : i32
          spirv.BranchConditional %52, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %53 = spirv.UDiv %50, %cst64_i32 : i32
          %54 = spirv.UDiv %53, %cst3_i32 : i32
          %55 = spirv.UMod %53, %cst3_i32 : i32
          %56 = spirv.UMod %50, %cst64_i32 : i32
          %57 = spirv.IAdd %17, %54 : i32
          %58 = spirv.ISub %57, %cst1_i32 : i32
          %59 = spirv.IAdd %18, %55 : i32
          %60 = spirv.ISub %59, %cst1_i32 : i32
          %61 = spirv.ULessThan %58, %cst136_i32 : i32
          %62 = spirv.ULessThan %60, %cst240_i32 : i32
          %63 = spirv.LogicalAnd %61, %62 : i1
          %64 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %63, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %67 = spirv.IMul %14, %cst136_i32 : i32
            %68 = spirv.IAdd %67, %58 : i32
            %69 = spirv.IMul %68, %cst240_i32 : i32
            %70 = spirv.IAdd %69, %60 : i32
            %71 = spirv.IMul %70, %cst64_i32 : i32
            %72 = spirv.IAdd %71, %56 : i32
            %cst0_i32_13 = spirv.Constant 0 : i32
            %cst0_i32_14 = spirv.Constant 0 : i32
            %cst1_i32_15 = spirv.Constant 1 : i32
            %73 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_13, %72] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %74 = spirv.Load "StorageBuffer" %73 : f16
            %75 = spirv.FConvert %74 : f16 to f32
            %76 = spirv.IMul %53, %cst64_i32 : i32
            %77 = spirv.IAdd %76, %56 : i32
            %78 = spirv.IMul %77, %cst64_i32 : i32
            %79 = spirv.IAdd %78, %15 : i32
            %cst0_i32_16 = spirv.Constant 0 : i32
            %cst0_i32_17 = spirv.Constant 0 : i32
            %cst1_i32_18 = spirv.Constant 1 : i32
            %80 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_16, %79] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %81 = spirv.Load "StorageBuffer" %80 : f16
            %82 = spirv.FConvert %81 : f16 to f32
            %83 = spirv.GL.Fma %75, %82, %51 : f32
            spirv.Store "Function" %64, %83 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %64, %51 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %65 = spirv.Load "Function" %64 : f32
          spirv.Store "Function" %19, %65 : f32
          %66 = spirv.IAdd %50, %cst1_i32 : i32
          spirv.Branch ^bb1(%66, %65 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %20 = spirv.Load "Function" %19 : f32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst1_i32_6 = spirv.Constant 1 : i32
        %21 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_4, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %22 = spirv.Load "StorageBuffer" %21 : f32
        %23 = spirv.FAdd %20, %22 : f32
        %24 = spirv.IMul %14, %cst136_i32 : i32
        %25 = spirv.IAdd %24, %17 : i32
        %26 = spirv.IMul %25, %cst240_i32 : i32
        %27 = spirv.IAdd %26, %18 : i32
        %28 = spirv.IMul %27, %cst64_i32 : i32
        %29 = spirv.IAdd %28, %15 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst1_i32_9 = spirv.Constant 1 : i32
        %30 = spirv.AccessChain %main_arg_4_addr[%cst0_i32_7, %29] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %31 = spirv.Load "StorageBuffer" %30 : f16
        %32 = spirv.FConvert %31 : f16 to f32
        %33 = spirv.FAdd %23, %32 : f32
        %34 = spirv.FOrdLessThan %33, %cst_f32_2 : f32
        %35 = spirv.FMul %33, %cst_f32_1 : f32
        %36 = spirv.Select %34, %35, %33 : i1, f32
        %37 = spirv.IMul %14, %cst136_i32 : i32
        %38 = spirv.IAdd %37, %17 : i32
        %39 = spirv.IMul %38, %cst240_i32 : i32
        %40 = spirv.IAdd %39, %18 : i32
        %41 = spirv.IMul %40, %cst64_i32 : i32
        %42 = spirv.IAdd %41, %15 : i32
        %43 = spirv.IsNan %36 : f32
        %44 = spirv.IsNan %36 : f32
        %45 = spirv.LogicalOr %43, %44 : i1
        %46 = spirv.GL.FClamp %36, %cst_f32_0, %cst_f32 : f32
        %47 = spirv.Select %45, %36, %46 : i1, f32
        %48 = spirv.FConvert %47 : f32 to f16
        %cst0_i32_10 = spirv.Constant 0 : i32
        %cst0_i32_11 = spirv.Constant 0 : i32
        %cst1_i32_12 = spirv.Constant 1 : i32
        %49 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_10, %42] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %49, %48 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 128, 1, 1
  }
  gpu.module @rife {
    gpu.func @main(%arg0: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg3: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg4: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg5: memref<?xf16, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [128, 1, 1]>} {
      %c576 = arith.constant 576 : index
      %c32640 = arith.constant 32640 : index
      %cst = arith.constant 6.550400e+04 : f32
      %cst_0 = arith.constant -6.550400e+04 : f32
      %cst_1 = arith.constant 2.000000e-01 : f32
      %c3 = arith.constant 3 : index
      %cst_2 = arith.constant 0.000000e+00 : f32
      %c0 = arith.constant 0 : index
      %c240 = arith.constant 240 : index
      %c136 = arith.constant 136 : index
      %c64 = arith.constant 64 : index
      %c1 = arith.constant 1 : index
      %c2088960 = arith.constant 2088960 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c2088960 : index
      scf.if %4 {
        %5 = arith.divui %3, %c32640 : index
        %6 = arith.divui %5, %c64 : index
        %7 = arith.remui %5, %c64 : index
        %8 = arith.divui %3, %c240 : index
        %9 = arith.remui %8, %c136 : index
        %10 = arith.remui %3, %c240 : index
        %11 = scf.for %arg6 = %c0 to %c576 step %c1 iter_args(%arg7 = %cst_2) -> (f32) {
          %36 = arith.divui %arg6, %c64 : index
          %37 = arith.divui %36, %c3 : index
          %38 = arith.remui %36, %c3 : index
          %39 = arith.remui %arg6, %c64 : index
          %40 = arith.addi %9, %37 : index
          %41 = arith.subi %40, %c1 : index
          %42 = arith.addi %10, %38 : index
          %43 = arith.subi %42, %c1 : index
          %44 = arith.cmpi ult, %41, %c136 : index
          %45 = arith.cmpi ult, %43, %c240 : index
          %46 = arith.andi %44, %45 : i1
          %47 = scf.if %46 -> (f32) {
            %48 = arith.muli %6, %c136 : index
            %49 = arith.addi %48, %41 : index
            %50 = arith.muli %49, %c240 : index
            %51 = arith.addi %50, %43 : index
            %52 = arith.muli %51, %c64 : index
            %53 = arith.addi %52, %39 : index
            %54 = memref.load %arg0[%53] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
            %55 = arith.extf %54 : f16 to f32
            %56 = arith.muli %36, %c64 : index
            %57 = arith.addi %56, %39 : index
            %58 = arith.muli %57, %c64 : index
            %59 = arith.addi %58, %7 : index
            %60 = memref.load %arg1[%59] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
            %61 = arith.extf %60 : f16 to f32
            %62 = spirv.GL.Fma %55, %61, %arg7 : f32
            scf.yield %62 : f32
          } else {
            scf.yield %arg7 : f32
          }
          scf.yield %47 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.muli %6, %c136 : index
        %15 = arith.addi %14, %9 : index
        %16 = arith.muli %15, %c240 : index
        %17 = arith.addi %16, %10 : index
        %18 = arith.muli %17, %c64 : index
        %19 = arith.addi %18, %7 : index
        %20 = memref.load %arg4[%19] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %21 = arith.extf %20 : f16 to f32
        %22 = arith.addf %13, %21 : f32
        %23 = arith.cmpf olt, %22, %cst_2 : f32
        %24 = arith.mulf %22, %cst_1 : f32
        %25 = arith.select %23, %24, %22 : f32
        %26 = arith.muli %6, %c136 : index
        %27 = arith.addi %26, %9 : index
        %28 = arith.muli %27, %c240 : index
        %29 = arith.addi %28, %10 : index
        %30 = arith.muli %29, %c64 : index
        %31 = arith.addi %30, %7 : index
        %32 = arith.cmpf uno, %25, %25 : f32
        %33 = spirv.GL.FClamp %25, %cst_0, %cst : f32
        %34 = arith.select %32, %25, %33 : f32
        %35 = arith.truncf %34 : f32 to f16
        memref.store %35, %arg5[%31] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

