module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %cst130560_i32 = spirv.Constant 130560 : i32
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst_f32_1 = spirv.Constant 0.000000e+00 : f32
      %cst32_i32 = spirv.Constant 32 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst480_i32 = spirv.Constant 480 : i32
      %cst272_i32 = spirv.Constant 272 : i32
      %cst52_i32 = spirv.Constant 52 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst6789120_i32 = spirv.Constant 6789120 : i32
      %cst128_i32 = spirv.Constant 128 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_2 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_2 : vector<3xi32>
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
      %12 = spirv.ULessThan %11, %cst6789120_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst130560_i32 : i32
        %14 = spirv.UDiv %13, %cst52_i32 : i32
        %15 = spirv.UMod %13, %cst52_i32 : i32
        %16 = spirv.UDiv %11, %cst480_i32 : i32
        %17 = spirv.UMod %16, %cst272_i32 : i32
        %18 = spirv.UMod %11, %cst480_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32_1 : i32, f32)
        ^bb1(%37: i32, %38: f32):  // 2 preds: ^bb0, ^bb2
          %39 = spirv.SLessThan %37, %cst128_i32 : i32
          spirv.BranchConditional %39, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %40 = spirv.UDiv %37, %cst32_i32 : i32
          %41 = spirv.UDiv %40, %cst2_i32 : i32
          %42 = spirv.UMod %40, %cst2_i32 : i32
          %43 = spirv.UMod %37, %cst32_i32 : i32
          %44 = spirv.IAdd %17, %41 : i32
          %45 = spirv.ISub %44, %cst1_i32 : i32
          %46 = spirv.IAdd %18, %42 : i32
          %47 = spirv.ISub %46, %cst1_i32 : i32
          %48 = spirv.ULessThan %45, %cst272_i32 : i32
          %49 = spirv.ULessThan %47, %cst480_i32 : i32
          %50 = spirv.LogicalAnd %48, %49 : i1
          %51 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %50, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %54 = spirv.IMul %14, %cst272_i32 : i32
            %55 = spirv.IAdd %54, %45 : i32
            %56 = spirv.IMul %55, %cst480_i32 : i32
            %57 = spirv.IAdd %56, %47 : i32
            %58 = spirv.IMul %57, %cst32_i32 : i32
            %59 = spirv.IAdd %58, %43 : i32
            %cst0_i32_9 = spirv.Constant 0 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst1_i32_11 = spirv.Constant 1 : i32
            %60 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_9, %59] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %61 = spirv.Load "StorageBuffer" %60 : f16
            %62 = spirv.FConvert %61 : f16 to f32
            %63 = spirv.IMul %40, %cst32_i32 : i32
            %64 = spirv.IAdd %63, %43 : i32
            %65 = spirv.IMul %64, %cst64_i32 : i32
            %66 = spirv.IAdd %65, %15 : i32
            %cst0_i32_12 = spirv.Constant 0 : i32
            %cst0_i32_13 = spirv.Constant 0 : i32
            %cst1_i32_14 = spirv.Constant 1 : i32
            %67 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_12, %66] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %68 = spirv.Load "StorageBuffer" %67 : f16
            %69 = spirv.FConvert %68 : f16 to f32
            %70 = spirv.GL.Fma %62, %69, %38 : f32
            spirv.Store "Function" %51, %70 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %51, %38 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %52 = spirv.Load "Function" %51 : f32
          spirv.Store "Function" %19, %52 : f32
          %53 = spirv.IAdd %37, %cst1_i32 : i32
          spirv.Branch ^bb1(%53, %52 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %20 = spirv.Load "Function" %19 : f32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst1_i32_5 = spirv.Constant 1 : i32
        %21 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_3, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %22 = spirv.Load "StorageBuffer" %21 : f32
        %23 = spirv.FAdd %20, %22 : f32
        %24 = spirv.IMul %14, %cst272_i32 : i32
        %25 = spirv.IAdd %24, %17 : i32
        %26 = spirv.IMul %25, %cst480_i32 : i32
        %27 = spirv.IAdd %26, %18 : i32
        %28 = spirv.IMul %27, %cst64_i32 : i32
        %29 = spirv.IAdd %28, %15 : i32
        %30 = spirv.IsNan %23 : f32
        %31 = spirv.IsNan %23 : f32
        %32 = spirv.LogicalOr %30, %31 : i1
        %33 = spirv.GL.FClamp %23, %cst_f32_0, %cst_f32 : f32
        %34 = spirv.Select %32, %23, %33 : i1, f32
        %35 = spirv.FConvert %34 : f32 to f16
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst1_i32_8 = spirv.Constant 1 : i32
        %36 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_6, %29] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %36, %35 : f16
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
    gpu.func @main(%arg0: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg3: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg4: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg5: memref<?xf16, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [128, 1, 1]>} {
      %c130560 = arith.constant 130560 : index
      %cst = arith.constant 6.550400e+04 : f32
      %cst_0 = arith.constant -6.550400e+04 : f32
      %c64 = arith.constant 64 : index
      %c2 = arith.constant 2 : index
      %cst_1 = arith.constant 0.000000e+00 : f32
      %c32 = arith.constant 32 : index
      %c0 = arith.constant 0 : index
      %c480 = arith.constant 480 : index
      %c272 = arith.constant 272 : index
      %c52 = arith.constant 52 : index
      %c1 = arith.constant 1 : index
      %c6789120 = arith.constant 6789120 : index
      %c128 = arith.constant 128 : index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %0 = arith.muli %block_id_y, %grid_dim_x : index
      %1 = arith.addi %0, %block_id_x : index
      %2 = arith.muli %1, %c128 : index
      %3 = arith.addi %2, %thread_id_x : index
      %4 = arith.cmpi ult, %3, %c6789120 : index
      scf.if %4 {
        %5 = arith.divui %3, %c130560 : index
        %6 = arith.divui %5, %c52 : index
        %7 = arith.remui %5, %c52 : index
        %8 = arith.divui %3, %c480 : index
        %9 = arith.remui %8, %c272 : index
        %10 = arith.remui %3, %c480 : index
        %11 = scf.for %arg6 = %c0 to %c128 step %c1 iter_args(%arg7 = %cst_1) -> (f32) {
          %24 = arith.divui %arg6, %c32 : index
          %25 = arith.divui %24, %c2 : index
          %26 = arith.remui %24, %c2 : index
          %27 = arith.remui %arg6, %c32 : index
          %28 = arith.addi %9, %25 : index
          %29 = arith.subi %28, %c1 : index
          %30 = arith.addi %10, %26 : index
          %31 = arith.subi %30, %c1 : index
          %32 = arith.cmpi ult, %29, %c272 : index
          %33 = arith.cmpi ult, %31, %c480 : index
          %34 = arith.andi %32, %33 : i1
          %35 = scf.if %34 -> (f32) {
            %36 = arith.muli %6, %c272 : index
            %37 = arith.addi %36, %29 : index
            %38 = arith.muli %37, %c480 : index
            %39 = arith.addi %38, %31 : index
            %40 = arith.muli %39, %c32 : index
            %41 = arith.addi %40, %27 : index
            %42 = memref.load %arg0[%41] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
            %43 = arith.extf %42 : f16 to f32
            %44 = arith.muli %24, %c32 : index
            %45 = arith.addi %44, %27 : index
            %46 = arith.muli %45, %c64 : index
            %47 = arith.addi %46, %7 : index
            %48 = memref.load %arg1[%47] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
            %49 = arith.extf %48 : f16 to f32
            %50 = spirv.GL.Fma %43, %49, %arg7 : f32
            scf.yield %50 : f32
          } else {
            scf.yield %arg7 : f32
          }
          scf.yield %35 : f32
        }
        %12 = memref.load %arg2[%7] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %13 = arith.addf %11, %12 : f32
        %14 = arith.muli %6, %c272 : index
        %15 = arith.addi %14, %9 : index
        %16 = arith.muli %15, %c480 : index
        %17 = arith.addi %16, %10 : index
        %18 = arith.muli %17, %c64 : index
        %19 = arith.addi %18, %7 : index
        %20 = arith.cmpf uno, %13, %13 : f32
        %21 = spirv.GL.FClamp %13, %cst_0, %cst : f32
        %22 = arith.select %20, %13, %21 : f32
        %23 = arith.truncf %22 : f32 to f16
        memref.store %23, %arg5[%19] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

