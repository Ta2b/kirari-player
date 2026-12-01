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
      %cst252_i32 = spirv.Constant 252 : i32
      %cst32640_i32 = spirv.Constant 32640 : i32
      %cst_f32 = spirv.Constant 2.000000e-01 : f32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst480_i32 = spirv.Constant 480 : i32
      %cst272_i32 = spirv.Constant 272 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst_f32_0 = spirv.Constant 0.000000e+00 : f32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst28_i32 = spirv.Constant 28 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst240_i32 = spirv.Constant 240 : i32
      %cst136_i32 = spirv.Constant 136 : i32
      %cst48_i32 = spirv.Constant 48 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst1566720_i32 = spirv.Constant 1566720 : i32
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
      %12 = spirv.ULessThan %11, %cst1566720_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst32640_i32 : i32
        %14 = spirv.UDiv %13, %cst48_i32 : i32
        %15 = spirv.UMod %13, %cst48_i32 : i32
        %16 = spirv.UDiv %11, %cst240_i32 : i32
        %17 = spirv.UMod %16, %cst136_i32 : i32
        %18 = spirv.UMod %11, %cst240_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32_0 : i32, f32)
        ^bb1(%34: i32, %35: f32):  // 2 preds: ^bb0, ^bb2
          %36 = spirv.SLessThan %34, %cst252_i32 : i32
          spirv.BranchConditional %36, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %37 = spirv.UDiv %34, %cst28_i32 : i32
          %38 = spirv.UDiv %37, %cst3_i32 : i32
          %39 = spirv.UMod %37, %cst3_i32 : i32
          %40 = spirv.UMod %34, %cst28_i32 : i32
          %41 = spirv.IMul %17, %cst2_i32 : i32
          %42 = spirv.IAdd %41, %38 : i32
          %43 = spirv.ISub %42, %cst1_i32 : i32
          %44 = spirv.IMul %18, %cst2_i32 : i32
          %45 = spirv.IAdd %44, %39 : i32
          %46 = spirv.ISub %45, %cst1_i32 : i32
          %47 = spirv.ULessThan %43, %cst272_i32 : i32
          %48 = spirv.ULessThan %46, %cst480_i32 : i32
          %49 = spirv.LogicalAnd %47, %48 : i1
          %50 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %49, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %53 = spirv.IMul %14, %cst28_i32 : i32
            %54 = spirv.IAdd %53, %40 : i32
            %55 = spirv.IMul %54, %cst272_i32 : i32
            %56 = spirv.IAdd %55, %43 : i32
            %57 = spirv.IMul %56, %cst480_i32 : i32
            %58 = spirv.IAdd %57, %46 : i32
            %cst0_i32_8 = spirv.Constant 0 : i32
            %cst0_i32_9 = spirv.Constant 0 : i32
            %cst1_i32_10 = spirv.Constant 1 : i32
            %59 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_8, %58] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %60 = spirv.Load "StorageBuffer" %59 : f32
            %61 = spirv.UDiv %15, %cst16_i32 : i32
            %62 = spirv.UMod %15, %cst16_i32 : i32
            %63 = spirv.IMul %61, %cst9_i32 : i32
            %64 = spirv.IAdd %63, %37 : i32
            %65 = spirv.IMul %64, %cst28_i32 : i32
            %66 = spirv.IAdd %65, %40 : i32
            %67 = spirv.IMul %66, %cst16_i32 : i32
            %68 = spirv.IAdd %67, %62 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst0_i32_12 = spirv.Constant 0 : i32
            %cst1_i32_13 = spirv.Constant 1 : i32
            %69 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_11, %68] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %70 = spirv.Load "StorageBuffer" %69 : f32
            %71 = spirv.GL.Fma %60, %70, %35 : f32
            spirv.Store "Function" %50, %71 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %50, %35 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %51 = spirv.Load "Function" %50 : f32
          spirv.Store "Function" %19, %51 : f32
          %52 = spirv.IAdd %34, %cst1_i32 : i32
          spirv.Branch ^bb1(%52, %51 : i32, f32)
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
        %24 = spirv.FOrdLessThan %23, %cst_f32_0 : f32
        %25 = spirv.FMul %23, %cst_f32 : f32
        %26 = spirv.Select %24, %25, %23 : i1, f32
        %27 = spirv.IMul %14, %cst136_i32 : i32
        %28 = spirv.IAdd %27, %17 : i32
        %29 = spirv.IMul %28, %cst240_i32 : i32
        %30 = spirv.IAdd %29, %18 : i32
        %31 = spirv.IMul %30, %cst48_i32 : i32
        %32 = spirv.IAdd %31, %15 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst1_i32_7 = spirv.Constant 1 : i32
        %33 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_5, %32] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %33, %26 : f32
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
      %c252 = arith.constant 252 : index
      %c32640 = arith.constant 32640 : index
      %cst = arith.constant 2.000000e-01 : f32
      %c16 = arith.constant 16 : index
      %c480 = arith.constant 480 : index
      %c272 = arith.constant 272 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %cst_0 = arith.constant 0.000000e+00 : f32
      %c9 = arith.constant 9 : index
      %c28 = arith.constant 28 : index
      %c0 = arith.constant 0 : index
      %c240 = arith.constant 240 : index
      %c136 = arith.constant 136 : index
      %c48 = arith.constant 48 : index
      %c1 = arith.constant 1 : index
      %c1566720 = arith.constant 1566720 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c1566720 : index
      scf.if %4 {
        %5 = arith.divui %3, %c32640 : index
        %6 = arith.divui %5, %c48 : index
        %7 = arith.remui %5, %c48 : index
        %8 = arith.divui %3, %c240 : index
        %9 = arith.remui %8, %c136 : index
        %10 = arith.remui %3, %c240 : index
        %11 = scf.for %arg7 = %c0 to %c252 step %c1 iter_args(%arg8 = %cst_0) -> (f32) {
          %23 = arith.divui %arg7, %c28 : index
          %24 = arith.divui %23, %c3 : index
          %25 = arith.remui %23, %c3 : index
          %26 = arith.remui %arg7, %c28 : index
          %27 = arith.muli %9, %c2 : index
          %28 = arith.addi %27, %24 : index
          %29 = arith.subi %28, %c1 : index
          %30 = arith.muli %10, %c2 : index
          %31 = arith.addi %30, %25 : index
          %32 = arith.subi %31, %c1 : index
          %33 = arith.cmpi ult, %29, %c272 : index
          %34 = arith.cmpi ult, %32, %c480 : index
          %35 = arith.andi %33, %34 : i1
          %36 = scf.if %35 -> (f32) {
            %37 = arith.muli %6, %c28 : index
            %38 = arith.addi %37, %26 : index
            %39 = arith.muli %38, %c272 : index
            %40 = arith.addi %39, %29 : index
            %41 = arith.muli %40, %c480 : index
            %42 = arith.addi %41, %32 : index
            %43 = memref.load %arg0[%42] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %44 = arith.divui %7, %c16 : index
            %45 = arith.remui %7, %c16 : index
            %46 = arith.muli %44, %c9 : index
            %47 = arith.addi %46, %23 : index
            %48 = arith.muli %47, %c28 : index
            %49 = arith.addi %48, %26 : index
            %50 = arith.muli %49, %c16 : index
            %51 = arith.addi %50, %45 : index
            %52 = memref.load %arg1[%51] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %53 = spirv.GL.Fma %43, %52, %arg8 : f32
            scf.yield %53 : f32
          } else {
            scf.yield %arg8 : f32
          }
          scf.yield %36 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.cmpf olt, %13, %cst_0 : f32
        %15 = arith.mulf %13, %cst : f32
        %16 = arith.select %14, %15, %13 : f32
        %17 = arith.muli %6, %c136 : index
        %18 = arith.addi %17, %9 : index
        %19 = arith.muli %18, %c240 : index
        %20 = arith.addi %19, %10 : index
        %21 = arith.muli %20, %c48 : index
        %22 = arith.addi %21, %7 : index
        memref.store %16, %arg5[%22] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

