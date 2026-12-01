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
      %cst384_i32 = spirv.Constant 384 : i32
      %cst8160_i32 = spirv.Constant 8160 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst96_i32 = spirv.Constant 96 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst120_i32 = spirv.Constant 120 : i32
      %cst68_i32 = spirv.Constant 68 : i32
      %cst52_i32 = spirv.Constant 52 : i32
      %cst1_i32 = spirv.Constant 1 : i32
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
        %13 = spirv.UDiv %11, %cst8160_i32 : i32
        %14 = spirv.UDiv %13, %cst52_i32 : i32
        %15 = spirv.UMod %13, %cst52_i32 : i32
        %16 = spirv.UDiv %11, %cst120_i32 : i32
        %17 = spirv.UMod %16, %cst68_i32 : i32
        %18 = spirv.UMod %11, %cst120_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32 : i32, f32)
        ^bb1(%31: i32, %32: f32):  // 2 preds: ^bb0, ^bb2
          %33 = spirv.SLessThan %31, %cst384_i32 : i32
          spirv.BranchConditional %33, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %34 = spirv.UDiv %31, %cst96_i32 : i32
          %35 = spirv.UDiv %34, %cst2_i32 : i32
          %36 = spirv.UMod %34, %cst2_i32 : i32
          %37 = spirv.UMod %31, %cst96_i32 : i32
          %38 = spirv.IAdd %17, %35 : i32
          %39 = spirv.ISub %38, %cst1_i32 : i32
          %40 = spirv.IAdd %18, %36 : i32
          %41 = spirv.ISub %40, %cst1_i32 : i32
          %42 = spirv.ULessThan %39, %cst68_i32 : i32
          %43 = spirv.ULessThan %41, %cst120_i32 : i32
          %44 = spirv.LogicalAnd %42, %43 : i1
          %45 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %44, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %48 = spirv.IMul %14, %cst68_i32 : i32
            %49 = spirv.IAdd %48, %39 : i32
            %50 = spirv.IMul %49, %cst120_i32 : i32
            %51 = spirv.IAdd %50, %41 : i32
            %52 = spirv.IMul %51, %cst96_i32 : i32
            %53 = spirv.IAdd %52, %37 : i32
            %cst0_i32_7 = spirv.Constant 0 : i32
            %cst0_i32_8 = spirv.Constant 0 : i32
            %cst1_i32_9 = spirv.Constant 1 : i32
            %54 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_7, %53] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %55 = spirv.Load "StorageBuffer" %54 : f32
            %56 = spirv.UDiv %15, %cst16_i32 : i32
            %57 = spirv.UMod %15, %cst16_i32 : i32
            %58 = spirv.IMul %56, %cst4_i32 : i32
            %59 = spirv.IAdd %58, %34 : i32
            %60 = spirv.IMul %59, %cst96_i32 : i32
            %61 = spirv.IAdd %60, %37 : i32
            %62 = spirv.IMul %61, %cst16_i32 : i32
            %63 = spirv.IAdd %62, %57 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst1_i32_12 = spirv.Constant 1 : i32
            %64 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_10, %63] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %65 = spirv.Load "StorageBuffer" %64 : f32
            %66 = spirv.GL.Fma %55, %65, %32 : f32
            spirv.Store "Function" %45, %66 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %45, %32 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %46 = spirv.Load "Function" %45 : f32
          spirv.Store "Function" %19, %46 : f32
          %47 = spirv.IAdd %31, %cst1_i32 : i32
          spirv.Branch ^bb1(%47, %46 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %20 = spirv.Load "Function" %19 : f32
        %cst0_i32_1 = spirv.Constant 0 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst1_i32_3 = spirv.Constant 1 : i32
        %21 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_1, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %22 = spirv.Load "StorageBuffer" %21 : f32
        %23 = spirv.FAdd %20, %22 : f32
        %24 = spirv.IMul %14, %cst68_i32 : i32
        %25 = spirv.IAdd %24, %17 : i32
        %26 = spirv.IMul %25, %cst120_i32 : i32
        %27 = spirv.IAdd %26, %18 : i32
        %28 = spirv.IMul %27, %cst64_i32 : i32
        %29 = spirv.IAdd %28, %15 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst1_i32_6 = spirv.Constant 1 : i32
        %30 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_4, %29] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %30, %23 : f32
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
      %c384 = arith.constant 384 : index
      %c8160 = arith.constant 8160 : index
      %c64 = arith.constant 64 : index
      %c16 = arith.constant 16 : index
      %c2 = arith.constant 2 : index
      %cst = arith.constant 0.000000e+00 : f32
      %c4 = arith.constant 4 : index
      %c96 = arith.constant 96 : index
      %c0 = arith.constant 0 : index
      %c120 = arith.constant 120 : index
      %c68 = arith.constant 68 : index
      %c52 = arith.constant 52 : index
      %c1 = arith.constant 1 : index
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
        %5 = arith.divui %3, %c8160 : index
        %6 = arith.divui %5, %c52 : index
        %7 = arith.remui %5, %c52 : index
        %8 = arith.divui %3, %c120 : index
        %9 = arith.remui %8, %c68 : index
        %10 = arith.remui %3, %c120 : index
        %11 = scf.for %arg7 = %c0 to %c384 step %c1 iter_args(%arg8 = %cst) -> (f32) {
          %20 = arith.divui %arg7, %c96 : index
          %21 = arith.divui %20, %c2 : index
          %22 = arith.remui %20, %c2 : index
          %23 = arith.remui %arg7, %c96 : index
          %24 = arith.addi %9, %21 : index
          %25 = arith.subi %24, %c1 : index
          %26 = arith.addi %10, %22 : index
          %27 = arith.subi %26, %c1 : index
          %28 = arith.cmpi ult, %25, %c68 : index
          %29 = arith.cmpi ult, %27, %c120 : index
          %30 = arith.andi %28, %29 : i1
          %31 = scf.if %30 -> (f32) {
            %32 = arith.muli %6, %c68 : index
            %33 = arith.addi %32, %25 : index
            %34 = arith.muli %33, %c120 : index
            %35 = arith.addi %34, %27 : index
            %36 = arith.muli %35, %c96 : index
            %37 = arith.addi %36, %23 : index
            %38 = memref.load %arg0[%37] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %39 = arith.divui %7, %c16 : index
            %40 = arith.remui %7, %c16 : index
            %41 = arith.muli %39, %c4 : index
            %42 = arith.addi %41, %20 : index
            %43 = arith.muli %42, %c96 : index
            %44 = arith.addi %43, %23 : index
            %45 = arith.muli %44, %c16 : index
            %46 = arith.addi %45, %40 : index
            %47 = memref.load %arg1[%46] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %48 = spirv.GL.Fma %38, %47, %arg8 : f32
            scf.yield %48 : f32
          } else {
            scf.yield %arg8 : f32
          }
          scf.yield %31 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.muli %6, %c68 : index
        %15 = arith.addi %14, %9 : index
        %16 = arith.muli %15, %c120 : index
        %17 = arith.addi %16, %10 : index
        %18 = arith.muli %17, %c64 : index
        %19 = arith.addi %18, %7 : index
        memref.store %13, %arg5[%19] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

