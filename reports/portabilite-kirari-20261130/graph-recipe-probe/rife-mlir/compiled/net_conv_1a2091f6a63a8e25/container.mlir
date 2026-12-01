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
      %cst144_i32 = spirv.Constant 144 : i32
      %cst522240_i32 = spirv.Constant 522240 : i32
      %cst1920_i32 = spirv.Constant 1920 : i32
      %cst1088_i32 = spirv.Constant 1088 : i32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst960_i32 = spirv.Constant 960 : i32
      %cst544_i32 = spirv.Constant 544 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst8355840_i32 = spirv.Constant 8355840 : i32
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
      %12 = spirv.ULessThan %11, %cst8355840_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst522240_i32 : i32
        %14 = spirv.UDiv %13, %cst16_i32 : i32
        %15 = spirv.UMod %13, %cst16_i32 : i32
        %16 = spirv.UDiv %11, %cst960_i32 : i32
        %17 = spirv.UMod %16, %cst544_i32 : i32
        %18 = spirv.UMod %11, %cst960_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32 : i32, f32)
        ^bb1(%39: i32, %40: f32):  // 2 preds: ^bb0, ^bb2
          %41 = spirv.SLessThan %39, %cst144_i32 : i32
          spirv.BranchConditional %41, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %42 = spirv.UDiv %39, %cst16_i32 : i32
          %43 = spirv.UDiv %42, %cst3_i32 : i32
          %44 = spirv.UMod %42, %cst3_i32 : i32
          %45 = spirv.UMod %39, %cst16_i32 : i32
          %46 = spirv.IAdd %17, %43 : i32
          %47 = spirv.ISub %46, %cst1_i32 : i32
          %48 = spirv.IAdd %18, %44 : i32
          %49 = spirv.ISub %48, %cst1_i32 : i32
          %50 = spirv.ULessThan %47, %cst544_i32 : i32
          %51 = spirv.ULessThan %49, %cst960_i32 : i32
          %52 = spirv.LogicalAnd %50, %51 : i1
          %53 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %52, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %56 = spirv.IMul %14, %cst544_i32 : i32
            %57 = spirv.IAdd %56, %47 : i32
            %58 = spirv.IMul %57, %cst960_i32 : i32
            %59 = spirv.IAdd %58, %49 : i32
            %60 = spirv.IMul %59, %cst16_i32 : i32
            %61 = spirv.IAdd %60, %45 : i32
            %cst0_i32_7 = spirv.Constant 0 : i32
            %cst0_i32_8 = spirv.Constant 0 : i32
            %cst1_i32_9 = spirv.Constant 1 : i32
            %62 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_7, %61] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %63 = spirv.Load "StorageBuffer" %62 : f32
            %64 = spirv.UDiv %15, %cst16_i32 : i32
            %65 = spirv.UMod %15, %cst16_i32 : i32
            %66 = spirv.IMul %64, %cst9_i32 : i32
            %67 = spirv.IAdd %66, %42 : i32
            %68 = spirv.IMul %67, %cst16_i32 : i32
            %69 = spirv.IAdd %68, %45 : i32
            %70 = spirv.IMul %69, %cst16_i32 : i32
            %71 = spirv.IAdd %70, %65 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst1_i32_12 = spirv.Constant 1 : i32
            %72 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_10, %71] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %73 = spirv.Load "StorageBuffer" %72 : f32
            %74 = spirv.GL.Fma %63, %73, %40 : f32
            spirv.Store "Function" %53, %74 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %53, %40 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %54 = spirv.Load "Function" %53 : f32
          spirv.Store "Function" %19, %54 : f32
          %55 = spirv.IAdd %39, %cst1_i32 : i32
          spirv.Branch ^bb1(%55, %54 : i32, f32)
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
        %24 = spirv.UDiv %15, %cst4_i32 : i32
        %25 = spirv.UMod %15, %cst4_i32 : i32
        %26 = spirv.IMul %17, %cst2_i32 : i32
        %27 = spirv.UDiv %24, %cst2_i32 : i32
        %28 = spirv.IAdd %26, %27 : i32
        %29 = spirv.IMul %18, %cst2_i32 : i32
        %30 = spirv.UMod %24, %cst2_i32 : i32
        %31 = spirv.IAdd %29, %30 : i32
        %32 = spirv.IMul %14, %cst4_i32 : i32
        %33 = spirv.IAdd %32, %25 : i32
        %34 = spirv.IMul %33, %cst1088_i32 : i32
        %35 = spirv.IAdd %34, %28 : i32
        %36 = spirv.IMul %35, %cst1920_i32 : i32
        %37 = spirv.IAdd %36, %31 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst1_i32_6 = spirv.Constant 1 : i32
        %38 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_4, %37] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %38, %23 : f32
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
      %c144 = arith.constant 144 : index
      %c522240 = arith.constant 522240 : index
      %c1920 = arith.constant 1920 : index
      %c1088 = arith.constant 1088 : index
      %c4 = arith.constant 4 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %cst = arith.constant 0.000000e+00 : f32
      %c9 = arith.constant 9 : index
      %c0 = arith.constant 0 : index
      %c960 = arith.constant 960 : index
      %c544 = arith.constant 544 : index
      %c16 = arith.constant 16 : index
      %c1 = arith.constant 1 : index
      %c8355840 = arith.constant 8355840 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c8355840 : index
      scf.if %4 {
        %5 = arith.divui %3, %c522240 : index
        %6 = arith.divui %5, %c16 : index
        %7 = arith.remui %5, %c16 : index
        %8 = arith.divui %3, %c960 : index
        %9 = arith.remui %8, %c544 : index
        %10 = arith.remui %3, %c960 : index
        %11 = scf.for %arg7 = %c0 to %c144 step %c1 iter_args(%arg8 = %cst) -> (f32) {
          %28 = arith.divui %arg7, %c16 : index
          %29 = arith.divui %28, %c3 : index
          %30 = arith.remui %28, %c3 : index
          %31 = arith.remui %arg7, %c16 : index
          %32 = arith.addi %9, %29 : index
          %33 = arith.subi %32, %c1 : index
          %34 = arith.addi %10, %30 : index
          %35 = arith.subi %34, %c1 : index
          %36 = arith.cmpi ult, %33, %c544 : index
          %37 = arith.cmpi ult, %35, %c960 : index
          %38 = arith.andi %36, %37 : i1
          %39 = scf.if %38 -> (f32) {
            %40 = arith.muli %6, %c544 : index
            %41 = arith.addi %40, %33 : index
            %42 = arith.muli %41, %c960 : index
            %43 = arith.addi %42, %35 : index
            %44 = arith.muli %43, %c16 : index
            %45 = arith.addi %44, %31 : index
            %46 = memref.load %arg0[%45] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %47 = arith.divui %7, %c16 : index
            %48 = arith.remui %7, %c16 : index
            %49 = arith.muli %47, %c9 : index
            %50 = arith.addi %49, %28 : index
            %51 = arith.muli %50, %c16 : index
            %52 = arith.addi %51, %31 : index
            %53 = arith.muli %52, %c16 : index
            %54 = arith.addi %53, %48 : index
            %55 = memref.load %arg1[%54] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
            %56 = spirv.GL.Fma %46, %55, %arg8 : f32
            scf.yield %56 : f32
          } else {
            scf.yield %arg8 : f32
          }
          scf.yield %39 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.divui %7, %c4 : index
        %15 = arith.remui %7, %c4 : index
        %16 = arith.muli %9, %c2 : index
        %17 = arith.divui %14, %c2 : index
        %18 = arith.addi %16, %17 : index
        %19 = arith.muli %10, %c2 : index
        %20 = arith.remui %14, %c2 : index
        %21 = arith.addi %19, %20 : index
        %22 = arith.muli %6, %c4 : index
        %23 = arith.addi %22, %15 : index
        %24 = arith.muli %23, %c1088 : index
        %25 = arith.addi %24, %18 : index
        %26 = arith.muli %25, %c1920 : index
        %27 = arith.addi %26, %21 : index
        memref.store %13, %arg5[%27] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

