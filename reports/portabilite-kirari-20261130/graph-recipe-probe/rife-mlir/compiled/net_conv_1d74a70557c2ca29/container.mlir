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
      %cst2040_i32 = spirv.Constant 2040 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst48_i32 = spirv.Constant 48 : i32
      %cst192_i32 = spirv.Constant 192 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst60_i32 = spirv.Constant 60 : i32
      %cst34_i32 = spirv.Constant 34 : i32
      %cst52_i32 = spirv.Constant 52 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst106080_i32 = spirv.Constant 106080 : i32
      %cst424320_i32 = spirv.Constant 424320 : i32
      %cst128_i32 = spirv.Constant 128 : i32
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
      %10 = spirv.IMul %9, %cst128_i32 : i32
      %11 = spirv.IAdd %10, %7 : i32
      %12 = spirv.ULessThan %11, %cst424320_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UMod %11, %cst106080_i32 : i32
        %14 = spirv.UDiv %11, %cst106080_i32 : i32
        %15 = spirv.UDiv %13, %cst2040_i32 : i32
        %16 = spirv.UDiv %15, %cst52_i32 : i32
        %17 = spirv.UMod %15, %cst52_i32 : i32
        %18 = spirv.UDiv %13, %cst60_i32 : i32
        %19 = spirv.UMod %18, %cst34_i32 : i32
        %20 = spirv.UMod %13, %cst60_i32 : i32
        %21 = spirv.IMul %14, %cst48_i32 : i32
        %22 = spirv.IAdd %21, %cst48_i32 : i32
        %23 = spirv.GL.UMin %21, %cst192_i32 : i32
        %24 = spirv.GL.UMin %22, %cst192_i32 : i32
        %25 = spirv.ISub %24, %23 : i32
        %26 = spirv.IMul %25, %cst4_i32 : i32
        %27 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32 : i32, f32)
        ^bb1(%30: i32, %31: f32):  // 2 preds: ^bb0, ^bb2
          %32 = spirv.SLessThan %30, %26 : i32
          spirv.BranchConditional %32, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %33 = spirv.UDiv %30, %25 : i32
          %34 = spirv.UDiv %33, %cst2_i32 : i32
          %35 = spirv.UMod %33, %cst2_i32 : i32
          %36 = spirv.UMod %30, %25 : i32
          %37 = spirv.IAdd %23, %36 : i32
          %38 = spirv.IAdd %19, %34 : i32
          %39 = spirv.ISub %38, %cst1_i32 : i32
          %40 = spirv.IAdd %20, %35 : i32
          %41 = spirv.ISub %40, %cst1_i32 : i32
          %42 = spirv.ULessThan %39, %cst34_i32 : i32
          %43 = spirv.ULessThan %41, %cst60_i32 : i32
          %44 = spirv.LogicalAnd %42, %43 : i1
          %45 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %44, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %48 = spirv.IMul %16, %cst34_i32 : i32
            %49 = spirv.IAdd %48, %39 : i32
            %50 = spirv.IMul %49, %cst60_i32 : i32
            %51 = spirv.IAdd %50, %41 : i32
            %52 = spirv.IMul %51, %cst192_i32 : i32
            %53 = spirv.IAdd %52, %37 : i32
            %cst0_i32_4 = spirv.Constant 0 : i32
            %cst0_i32_5 = spirv.Constant 0 : i32
            %cst1_i32_6 = spirv.Constant 1 : i32
            %54 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_4, %53] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %55 = spirv.Load "StorageBuffer" %54 : f32
            %56 = spirv.UDiv %17, %cst16_i32 : i32
            %57 = spirv.UMod %17, %cst16_i32 : i32
            %58 = spirv.IMul %56, %cst4_i32 : i32
            %59 = spirv.IAdd %58, %33 : i32
            %60 = spirv.IMul %59, %cst192_i32 : i32
            %61 = spirv.IAdd %60, %37 : i32
            %62 = spirv.IMul %61, %cst16_i32 : i32
            %63 = spirv.IAdd %62, %57 : i32
            %cst0_i32_7 = spirv.Constant 0 : i32
            %cst0_i32_8 = spirv.Constant 0 : i32
            %cst1_i32_9 = spirv.Constant 1 : i32
            %64 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_7, %63] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %65 = spirv.Load "StorageBuffer" %64 : f32
            %66 = spirv.GL.Fma %55, %65, %31 : f32
            spirv.Store "Function" %45, %66 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %45, %31 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %46 = spirv.Load "Function" %45 : f32
          spirv.Store "Function" %27, %46 : f32
          %47 = spirv.IAdd %30, %cst1_i32 : i32
          spirv.Branch ^bb1(%47, %46 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %28 = spirv.Load "Function" %27 : f32
        %cst0_i32_1 = spirv.Constant 0 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst1_i32_3 = spirv.Constant 1 : i32
        %29 = spirv.AccessChain %main_arg_6_addr[%cst0_i32_1, %11] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %29, %28 : f32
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
      %c2040 = arith.constant 2040 : index
      %c16 = arith.constant 16 : index
      %c2 = arith.constant 2 : index
      %cst = arith.constant 0.000000e+00 : f32
      %c4 = arith.constant 4 : index
      %c48 = arith.constant 48 : index
      %c192 = arith.constant 192 : index
      %c0 = arith.constant 0 : index
      %c60 = arith.constant 60 : index
      %c34 = arith.constant 34 : index
      %c52 = arith.constant 52 : index
      %c1 = arith.constant 1 : index
      %c106080 = arith.constant 106080 : index
      %c424320 = arith.constant 424320 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c424320 : index
      scf.if %4 {
        %5 = arith.remui %3, %c106080 : index
        %6 = arith.divui %3, %c106080 : index
        %7 = arith.divui %5, %c2040 : index
        %8 = arith.divui %7, %c52 : index
        %9 = arith.remui %7, %c52 : index
        %10 = arith.divui %5, %c60 : index
        %11 = arith.remui %10, %c34 : index
        %12 = arith.remui %5, %c60 : index
        %13 = arith.muli %6, %c48 : index
        %14 = arith.addi %13, %c48 : index
        %15 = arith.minui %13, %c192 : index
        %16 = arith.minui %14, %c192 : index
        %17 = arith.subi %16, %15 : index
        %18 = arith.muli %17, %c4 : index
        %19 = scf.for %arg7 = %c0 to %18 step %c1 iter_args(%arg8 = %cst) -> (f32) {
          %20 = arith.divui %arg7, %17 : index
          %21 = arith.divui %20, %c2 : index
          %22 = arith.remui %20, %c2 : index
          %23 = arith.remui %arg7, %17 : index
          %24 = arith.addi %15, %23 : index
          %25 = arith.addi %11, %21 : index
          %26 = arith.subi %25, %c1 : index
          %27 = arith.addi %12, %22 : index
          %28 = arith.subi %27, %c1 : index
          %29 = arith.cmpi ult, %26, %c34 : index
          %30 = arith.cmpi ult, %28, %c60 : index
          %31 = arith.andi %29, %30 : i1
          %32 = scf.if %31 -> (f32) {
            %33 = arith.muli %8, %c34 : index
            %34 = arith.addi %33, %26 : index
            %35 = arith.muli %34, %c60 : index
            %36 = arith.addi %35, %28 : index
            %37 = arith.muli %36, %c192 : index
            %38 = arith.addi %37, %24 : index
            %39 = memref.load %arg0[%38] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %40 = arith.divui %9, %c16 : index
            %41 = arith.remui %9, %c16 : index
            %42 = arith.muli %40, %c4 : index
            %43 = arith.addi %42, %20 : index
            %44 = arith.muli %43, %c192 : index
            %45 = arith.addi %44, %24 : index
            %46 = arith.muli %45, %c16 : index
            %47 = arith.addi %46, %41 : index
            %48 = memref.load %arg1[%47] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %49 = spirv.GL.Fma %39, %48, %arg8 : f32
            scf.yield %49 : f32
          } else {
            scf.yield %arg8 : f32
          }
          scf.yield %32 : f32
        }
        memref.store %19, %arg6[%3] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

