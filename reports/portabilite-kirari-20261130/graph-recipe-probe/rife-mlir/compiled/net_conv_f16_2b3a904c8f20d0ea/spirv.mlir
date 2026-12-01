spirv.module @__spv__rife Logical GLSL450 requires #spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]> {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_6 bind(0, 6) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_6_addr = spirv.mlir.addressof @main_arg_6 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %cst252_i32 = spirv.Constant 252 : i32
      %cst130560_i32 = spirv.Constant 130560 : i32
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst_f32_1 = spirv.Constant 2.000000e-01 : f32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst960_i32 = spirv.Constant 960 : i32
      %cst544_i32 = spirv.Constant 544 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst_f32_2 = spirv.Constant 0.000000e+00 : f32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst28_i32 = spirv.Constant 28 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst480_i32 = spirv.Constant 480 : i32
      %cst272_i32 = spirv.Constant 272 : i32
      %cst32_i32 = spirv.Constant 32 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst4177920_i32 = spirv.Constant 4177920 : i32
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
      %12 = spirv.ULessThan %11, %cst4177920_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst130560_i32 : i32
        %14 = spirv.UDiv %13, %cst32_i32 : i32
        %15 = spirv.UMod %13, %cst32_i32 : i32
        %16 = spirv.UDiv %11, %cst480_i32 : i32
        %17 = spirv.UMod %16, %cst272_i32 : i32
        %18 = spirv.UMod %11, %cst480_i32 : i32
        %19 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %cst_f32_2 : i32, f32)
        ^bb1(%40: i32, %41: f32):  // 2 preds: ^bb0, ^bb2
          %42 = spirv.SLessThan %40, %cst252_i32 : i32
          spirv.BranchConditional %42, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %43 = spirv.UDiv %40, %cst28_i32 : i32
          %44 = spirv.UDiv %43, %cst3_i32 : i32
          %45 = spirv.UMod %43, %cst3_i32 : i32
          %46 = spirv.UMod %40, %cst28_i32 : i32
          %47 = spirv.IMul %17, %cst2_i32 : i32
          %48 = spirv.IAdd %47, %44 : i32
          %49 = spirv.ISub %48, %cst1_i32 : i32
          %50 = spirv.IMul %18, %cst2_i32 : i32
          %51 = spirv.IAdd %50, %45 : i32
          %52 = spirv.ISub %51, %cst1_i32 : i32
          %53 = spirv.ULessThan %49, %cst544_i32 : i32
          %54 = spirv.ULessThan %52, %cst960_i32 : i32
          %55 = spirv.LogicalAnd %53, %54 : i1
          %56 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %55, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %59 = spirv.IMul %14, %cst28_i32 : i32
            %60 = spirv.IAdd %59, %46 : i32
            %61 = spirv.IMul %60, %cst544_i32 : i32
            %62 = spirv.IAdd %61, %49 : i32
            %63 = spirv.IMul %62, %cst960_i32 : i32
            %64 = spirv.IAdd %63, %52 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst1_i32_12 = spirv.Constant 1 : i32
            %65 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_10, %64] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %66 = spirv.Load "StorageBuffer" %65 : f16
            %67 = spirv.FConvert %66 : f16 to f32
            %68 = spirv.UDiv %15, %cst16_i32 : i32
            %69 = spirv.UMod %15, %cst16_i32 : i32
            %70 = spirv.IMul %68, %cst9_i32 : i32
            %71 = spirv.IAdd %70, %43 : i32
            %72 = spirv.IMul %71, %cst28_i32 : i32
            %73 = spirv.IAdd %72, %46 : i32
            %74 = spirv.IMul %73, %cst16_i32 : i32
            %75 = spirv.IAdd %74, %69 : i32
            %cst0_i32_13 = spirv.Constant 0 : i32
            %cst0_i32_14 = spirv.Constant 0 : i32
            %cst1_i32_15 = spirv.Constant 1 : i32
            %76 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_13, %75] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %77 = spirv.Load "StorageBuffer" %76 : f32
            %78 = spirv.GL.Fma %67, %77, %41 : f32
            spirv.Store "Function" %56, %78 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %56, %41 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %57 = spirv.Load "Function" %56 : f32
          spirv.Store "Function" %19, %57 : f32
          %58 = spirv.IAdd %40, %cst1_i32 : i32
          spirv.Branch ^bb1(%58, %57 : i32, f32)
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
        %24 = spirv.FOrdLessThan %23, %cst_f32_2 : f32
        %25 = spirv.FMul %23, %cst_f32_1 : f32
        %26 = spirv.Select %24, %25, %23 : i1, f32
        %27 = spirv.IMul %14, %cst272_i32 : i32
        %28 = spirv.IAdd %27, %17 : i32
        %29 = spirv.IMul %28, %cst480_i32 : i32
        %30 = spirv.IAdd %29, %18 : i32
        %31 = spirv.IMul %30, %cst32_i32 : i32
        %32 = spirv.IAdd %31, %15 : i32
        %33 = spirv.IsNan %26 : f32
        %34 = spirv.IsNan %26 : f32
        %35 = spirv.LogicalOr %33, %34 : i1
        %36 = spirv.GL.FClamp %26, %cst_f32_0, %cst_f32 : f32
        %37 = spirv.Select %35, %26, %36 : i1, f32
        %38 = spirv.FConvert %37 : f32 to f16
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst1_i32_9 = spirv.Constant 1 : i32
        %39 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_7, %32] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %39, %38 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 128, 1, 1
  }
