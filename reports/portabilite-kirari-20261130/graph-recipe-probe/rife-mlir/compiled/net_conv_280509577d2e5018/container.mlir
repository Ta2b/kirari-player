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
    spirv.GlobalVariable @main_arg_6 bind(0, 6) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_6_addr = spirv.mlir.addressof @main_arg_6 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %cst864_i32 = spirv.Constant 864 : i32
      %cst8160_i32 = spirv.Constant 8160 : i32
      %cst_f32 = spirv.Constant 2.000000e-01 : f32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst_f32_0 = spirv.Constant 0.000000e+00 : f32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst120_i32 = spirv.Constant 120 : i32
      %cst68_i32 = spirv.Constant 68 : i32
      %cst96_i32 = spirv.Constant 96 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst783360_i32 = spirv.Constant 783360 : i32
      %cst128_i32 = spirv.Constant 128 : i32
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
      %10 = spirv.IMul %9, %cst128_i32 : i32
      %11 = spirv.IAdd %10, %7 : i32
      %12 = spirv.ULessThan %11, %cst783360_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst8160_i32 : i32
        %14 = spirv.UDiv %13, %cst96_i32 : i32
        %15 = spirv.UMod %13, %cst96_i32 : i32
        %16 = spirv.UDiv %11, %cst120_i32 : i32
        %17 = spirv.UMod %16, %cst68_i32 : i32
        %18 = spirv.UMod %11, %cst120_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32_0 : i32, f32)
        ^bb1(%43: i32, %44: f32):  // 2 preds: ^bb0, ^bb2
          %45 = spirv.SLessThan %43, %cst864_i32 : i32
          spirv.BranchConditional %45, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %46 = spirv.UDiv %43, %cst96_i32 : i32
          %47 = spirv.UDiv %46, %cst3_i32 : i32
          %48 = spirv.UMod %46, %cst3_i32 : i32
          %49 = spirv.UMod %43, %cst96_i32 : i32
          %50 = spirv.IAdd %17, %47 : i32
          %51 = spirv.ISub %50, %cst1_i32 : i32
          %52 = spirv.IAdd %18, %48 : i32
          %53 = spirv.ISub %52, %cst1_i32 : i32
          %54 = spirv.ULessThan %51, %cst68_i32 : i32
          %55 = spirv.ULessThan %53, %cst120_i32 : i32
          %56 = spirv.LogicalAnd %54, %55 : i1
          %57 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %56, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %60 = spirv.IMul %14, %cst68_i32 : i32
            %61 = spirv.IAdd %60, %51 : i32
            %62 = spirv.IMul %61, %cst120_i32 : i32
            %63 = spirv.IAdd %62, %53 : i32
            %64 = spirv.IMul %63, %cst96_i32 : i32
            %65 = spirv.IAdd %64, %49 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst0_i32_12 = spirv.Constant 0 : i32
            %cst1_i32_13 = spirv.Constant 1 : i32
            %66 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_11, %65] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %67 = spirv.Load "StorageBuffer" %66 : f32
            %68 = spirv.UDiv %15, %cst16_i32 : i32
            %69 = spirv.UMod %15, %cst16_i32 : i32
            %70 = spirv.IMul %68, %cst9_i32 : i32
            %71 = spirv.IAdd %70, %46 : i32
            %72 = spirv.IMul %71, %cst96_i32 : i32
            %73 = spirv.IAdd %72, %49 : i32
            %74 = spirv.IMul %73, %cst16_i32 : i32
            %75 = spirv.IAdd %74, %69 : i32
            %cst0_i32_14 = spirv.Constant 0 : i32
            %cst0_i32_15 = spirv.Constant 0 : i32
            %cst1_i32_16 = spirv.Constant 1 : i32
            %76 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_14, %75] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %77 = spirv.Load "StorageBuffer" %76 : f32
            %78 = spirv.GL.Fma %67, %77, %44 : f32
            spirv.Store "Function" %57, %78 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %57, %44 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %58 = spirv.Load "Function" %57 : f32
          spirv.Store "Function" %19, %58 : f32
          %59 = spirv.IAdd %43, %cst1_i32 : i32
          spirv.Branch ^bb1(%59, %58 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %20 = spirv.Load "Function" %19 : f32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst1_i32_4 = spirv.Constant 1 : i32
        %21 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_2, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %22 = spirv.Load "StorageBuffer" %21 : f32
        %23 = spirv.FAdd %20, %22 : f32
        %24 = spirv.IMul %14, %cst68_i32 : i32
        %25 = spirv.IAdd %24, %17 : i32
        %26 = spirv.IMul %25, %cst120_i32 : i32
        %27 = spirv.IAdd %26, %18 : i32
        %28 = spirv.IMul %27, %cst96_i32 : i32
        %29 = spirv.IAdd %28, %15 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst1_i32_7 = spirv.Constant 1 : i32
        %30 = spirv.AccessChain %main_arg_4_addr[%cst0_i32_5, %29] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %31 = spirv.Load "StorageBuffer" %30 : f32
        %32 = spirv.FAdd %23, %31 : f32
        %33 = spirv.FOrdLessThan %32, %cst_f32_0 : f32
        %34 = spirv.FMul %32, %cst_f32 : f32
        %35 = spirv.Select %33, %34, %32 : i1, f32
        %36 = spirv.IMul %14, %cst68_i32 : i32
        %37 = spirv.IAdd %36, %17 : i32
        %38 = spirv.IMul %37, %cst120_i32 : i32
        %39 = spirv.IAdd %38, %18 : i32
        %40 = spirv.IMul %39, %cst96_i32 : i32
        %41 = spirv.IAdd %40, %15 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst0_i32_9 = spirv.Constant 0 : i32
        %cst1_i32_10 = spirv.Constant 1 : i32
        %42 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_8, %41] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %42, %35 : f32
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
    gpu.func @main(%arg0: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg2: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg3: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg4: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg5: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg6: memref<?xf32, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [128, 1, 1]>} {
      %c864 = arith.constant 864 : index
      %c8160 = arith.constant 8160 : index
      %cst = arith.constant 2.000000e-01 : f32
      %c16 = arith.constant 16 : index
      %c3 = arith.constant 3 : index
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c9 = arith.constant 9 : index
      %c0 = arith.constant 0 : index
      %c120 = arith.constant 120 : index
      %c68 = arith.constant 68 : index
      %c96 = arith.constant 96 : index
      %c1 = arith.constant 1 : index
      %c783360 = arith.constant 783360 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c783360 : index
      scf.if %4 {
        %5 = arith.divui %3, %c8160 : index
        %6 = arith.divui %5, %c96 : index
        %7 = arith.remui %5, %c96 : index
        %8 = arith.divui %3, %c120 : index
        %9 = arith.remui %8, %c68 : index
        %10 = arith.remui %3, %c120 : index
        %11 = scf.for %arg7 = %c0 to %c864 step %c1 iter_args(%arg8 = %cst_0) -> (f32) {
          %31 = arith.divui %arg7, %c96 : index
          %32 = arith.divui %31, %c3 : index
          %33 = arith.remui %31, %c3 : index
          %34 = arith.remui %arg7, %c96 : index
          %35 = arith.addi %9, %32 : index
          %36 = arith.subi %35, %c1 : index
          %37 = arith.addi %10, %33 : index
          %38 = arith.subi %37, %c1 : index
          %39 = arith.cmpi ult, %36, %c68 : index
          %40 = arith.cmpi ult, %38, %c120 : index
          %41 = arith.andi %39, %40 : i1
          %42 = scf.if %41 -> (f32) {
            %43 = arith.muli %6, %c68 : index
            %44 = arith.addi %43, %36 : index
            %45 = arith.muli %44, %c120 : index
            %46 = arith.addi %45, %38 : index
            %47 = arith.muli %46, %c96 : index
            %48 = arith.addi %47, %34 : index
            %49 = memref.load %arg0[%48] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %50 = arith.divui %7, %c16 : index
            %51 = arith.remui %7, %c16 : index
            %52 = arith.muli %50, %c9 : index
            %53 = arith.addi %52, %31 : index
            %54 = arith.muli %53, %c96 : index
            %55 = arith.addi %54, %34 : index
            %56 = arith.muli %55, %c16 : index
            %57 = arith.addi %56, %51 : index
            %58 = memref.load %arg1[%57] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %59 = spirv.GL.Fma %49, %58, %arg8 : f32
            scf.yield %59 : f32
          } else {
            scf.yield %arg8 : f32
          }
          scf.yield %42 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.muli %6, %c68 : index
        %15 = arith.addi %14, %9 : index
        %16 = arith.muli %15, %c120 : index
        %17 = arith.addi %16, %10 : index
        %18 = arith.muli %17, %c96 : index
        %19 = arith.addi %18, %7 : index
        %20 = memref.load %arg4[%19] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %21 = arith.addf %13, %20 : f32
        %22 = arith.cmpf olt, %21, %cst_0 : f32
        %23 = arith.mulf %21, %cst : f32
        %24 = arith.select %22, %23, %21 : f32
        %25 = arith.muli %6, %c68 : index
        %26 = arith.addi %25, %9 : index
        %27 = arith.muli %26, %c120 : index
        %28 = arith.addi %27, %10 : index
        %29 = arith.muli %28, %c96 : index
        %30 = arith.addi %29, %7 : index
        memref.store %24, %arg5[%30] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

