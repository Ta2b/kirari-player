module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__conv_kernel Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @conv_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
    spirv.func @conv() "None" attributes {kernel} {
      %conv_arg_0_addr = spirv.mlir.addressof @conv_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_1_addr = spirv.mlir.addressof @conv_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_2_addr = spirv.mlir.addressof @conv_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_3_addr = spirv.mlir.addressof @conv_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
      %cst0_i32 = spirv.Constant 0 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst960_i32 = spirv.Constant 960 : i32
      %cst540_i32 = spirv.Constant 540 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst576_i32 = spirv.Constant 576 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_0 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__WorkgroupId___addr_0 : vector<3xi32>
      %3 = spirv.CompositeExtract %2[1 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_1 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %4 = spirv.Load "Input" %__builtin__WorkgroupId___addr_1 : vector<3xi32>
      %5 = spirv.CompositeExtract %4[2 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %6 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %7 = spirv.CompositeExtract %6[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr_2 = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %8 = spirv.Load "Input" %__builtin__LocalInvocationId___addr_2 : vector<3xi32>
      %9 = spirv.CompositeExtract %8[1 : i32] : vector<3xi32>
      %10 = spirv.IMul %1, %cst16_i32 : i32
      %11 = spirv.IMul %3, %cst8_i32 : i32
      %12 = spirv.IAdd %10, %7 : i32
      %13 = spirv.IAdd %11, %9 : i32
      %14 = spirv.UMod %5, %cst64_i32 : i32
      %15 = spirv.UDiv %5, %cst64_i32 : i32
      %16 = spirv.UDiv %14, %cst64_i32 : i32
      %17 = spirv.IMul %16, %cst64_i32 : i32
      %18 = spirv.ULessThan %12, %cst960_i32 : i32
      %19 = spirv.ULessThan %13, %cst540_i32 : i32
      %20 = spirv.LogicalAnd %18, %19 : i1
      spirv.mlir.selection {
        spirv.BranchConditional %20, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %21 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32 : i32, f32)
        ^bb1(%33: i32, %34: f32):  // 2 preds: ^bb0, ^bb2
          %35 = spirv.SLessThan %33, %cst576_i32 : i32
          spirv.BranchConditional %35, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %36 = spirv.UDiv %33, %cst9_i32 : i32
          %37 = spirv.IAdd %17, %36 : i32
          %38 = spirv.UMod %33, %cst9_i32 : i32
          %39 = spirv.UDiv %38, %cst3_i32 : i32
          %40 = spirv.UMod %38, %cst3_i32 : i32
          %41 = spirv.IAdd %13, %39 : i32
          %42 = spirv.ISub %41, %cst1_i32 : i32
          %43 = spirv.ULessThan %42, %cst540_i32 : i32
          %44 = spirv.IAdd %12, %40 : i32
          %45 = spirv.ISub %44, %cst1_i32 : i32
          %46 = spirv.ULessThan %45, %cst960_i32 : i32
          %47 = spirv.LogicalAnd %43, %46 : i1
          %48 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %47, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %51 = spirv.IMul %15, %cst64_i32 : i32
            %52 = spirv.IAdd %51, %37 : i32
            %53 = spirv.IMul %52, %cst540_i32 : i32
            %54 = spirv.IAdd %53, %42 : i32
            %55 = spirv.IMul %54, %cst960_i32 : i32
            %56 = spirv.IAdd %55, %45 : i32
            %57 = spirv.IMul %14, %cst64_i32 : i32
            %58 = spirv.IAdd %57, %36 : i32
            %59 = spirv.IMul %58, %cst9_i32 : i32
            %60 = spirv.IAdd %59, %38 : i32
            %cst0_i32_9 = spirv.Constant 0 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst1_i32_11 = spirv.Constant 1 : i32
            %61 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_9, %56] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %62 = spirv.Load "StorageBuffer" %61 : f16
            %cst0_i32_12 = spirv.Constant 0 : i32
            %cst0_i32_13 = spirv.Constant 0 : i32
            %cst1_i32_14 = spirv.Constant 1 : i32
            %63 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_12, %60] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %64 = spirv.Load "StorageBuffer" %63 : f16
            %65 = spirv.FConvert %62 : f16 to f32
            %66 = spirv.FConvert %64 : f16 to f32
            %67 = spirv.FMul %65, %66 : f32
            %68 = spirv.FAdd %34, %67 : f32
            spirv.Store "Function" %48, %68 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %48, %34 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %49 = spirv.Load "Function" %48 : f32
          spirv.Store "Function" %21, %49 : f32
          %50 = spirv.IAdd %33, %cst1_i32 : i32
          spirv.Branch ^bb1(%50, %49 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %22 = spirv.Load "Function" %21 : f32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst1_i32_5 = spirv.Constant 1 : i32
        %23 = spirv.AccessChain %conv_arg_2_addr[%cst0_i32_3, %14] : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %24 = spirv.Load "StorageBuffer" %23 : f16
        %25 = spirv.FConvert %24 : f16 to f32
        %26 = spirv.FAdd %22, %25 : f32
        %27 = spirv.FConvert %26 : f32 to f16
        %28 = spirv.IMul %5, %cst540_i32 : i32
        %29 = spirv.IAdd %28, %13 : i32
        %30 = spirv.IMul %29, %cst960_i32 : i32
        %31 = spirv.IAdd %30, %12 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst1_i32_8 = spirv.Constant 1 : i32
        %32 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_6, %31] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %32, %27 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @conv, @__builtin__WorkgroupId__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @conv "LocalSize", 16, 8, 1
  }
  gpu.module @conv_kernel {
    gpu.func @conv(%arg0: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<36864xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<64xf16, #spirv.storage_class<StorageBuffer>>, %arg3: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16, 8, 1]>} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16 = arith.constant 16 : index
      %c8 = arith.constant 8 : index
      %c960 = arith.constant 960 : index
      %c540 = arith.constant 540 : index
      %c64 = arith.constant 64 : index
      %c3 = arith.constant 3 : index
      %c9 = arith.constant 9 : index
      %c576 = arith.constant 576 : index
      %cst = arith.constant 0.000000e+00 : f32
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %block_id_z = gpu.block_id z
      %thread_id_x = gpu.thread_id x
      %thread_id_y = gpu.thread_id y
      %0 = arith.muli %block_id_x, %c16 : index
      %1 = arith.muli %block_id_y, %c8 : index
      %2 = arith.addi %0, %thread_id_x : index
      %3 = arith.addi %1, %thread_id_y : index
      %4 = arith.remui %block_id_z, %c64 : index
      %5 = arith.divui %block_id_z, %c64 : index
      %6 = arith.divui %4, %c64 : index
      %7 = arith.muli %6, %c64 : index
      %8 = arith.cmpi ult, %2, %c960 : index
      %9 = arith.cmpi ult, %3, %c540 : index
      %10 = arith.andi %8, %9 : i1
      scf.if %10 {
        %11 = scf.for %arg4 = %c0 to %c576 step %c1 iter_args(%arg5 = %cst) -> (f32) {
          %20 = arith.divui %arg4, %c9 : index
          %21 = arith.addi %7, %20 : index
          %22 = arith.remui %arg4, %c9 : index
          %23 = arith.divui %22, %c3 : index
          %24 = arith.remui %22, %c3 : index
          %25 = arith.addi %3, %23 : index
          %26 = arith.subi %25, %c1 : index
          %27 = arith.cmpi ult, %26, %c540 : index
          %28 = arith.addi %2, %24 : index
          %29 = arith.subi %28, %c1 : index
          %30 = arith.cmpi ult, %29, %c960 : index
          %31 = arith.andi %27, %30 : i1
          %32 = scf.if %31 -> (f32) {
            %33 = arith.muli %5, %c64 : index
            %34 = arith.addi %33, %21 : index
            %35 = arith.muli %34, %c540 : index
            %36 = arith.addi %35, %26 : index
            %37 = arith.muli %36, %c960 : index
            %38 = arith.addi %37, %29 : index
            %39 = arith.muli %4, %c64 : index
            %40 = arith.addi %39, %20 : index
            %41 = arith.muli %40, %c9 : index
            %42 = arith.addi %41, %22 : index
            %43 = memref.load %arg0[%38] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %44 = memref.load %arg1[%42] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %45 = arith.extf %43 : f16 to f32
            %46 = arith.extf %44 : f16 to f32
            %47 = arith.mulf %45, %46 : f32
            %48 = arith.addf %arg5, %47 : f32
            scf.yield %48 : f32
          } else {
            scf.yield %arg5 : f32
          }
          scf.yield %32 : f32
        }
        %12 = memref.load %arg2[%4] : memref<64xf16, #spirv.storage_class<StorageBuffer>>
        %13 = arith.extf %12 : f16 to f32
        %14 = arith.addf %11, %13 : f32
        %15 = arith.truncf %14 : f32 to f16
        %16 = arith.muli %block_id_z, %c540 : index
        %17 = arith.addi %16, %3 : index
        %18 = arith.muli %17, %c960 : index
        %19 = arith.addi %18, %2 : index
        memref.store %15, %arg3[%19] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

