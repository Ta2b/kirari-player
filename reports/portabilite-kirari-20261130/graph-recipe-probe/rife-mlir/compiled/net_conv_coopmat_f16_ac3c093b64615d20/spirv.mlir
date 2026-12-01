spirv.module @__spv__rife Logical GLSL450 requires #spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]> {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %cst288_i32 = spirv.Constant 288 : i32
      %cst130560_i32 = spirv.Constant 130560 : i32
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst_f32_1 = spirv.Constant 2.000000e-01 : f32
      %cst_f32_2 = spirv.Constant 0.000000e+00 : f32
      %cst3_i32 = spirv.Constant 3 : i32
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
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst1_i32_6 = spirv.Constant 1 : i32
        %19 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_4, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %20 = spirv.Load "StorageBuffer" %19 : f32
        %21 = spirv.Variable : !spirv.ptr<f32, Function>
        spirv.mlir.loop {
          spirv.Branch ^bb1(%cst0_i32, %20 : i32, f32)
        ^bb1(%49: i32, %50: f32):  // 2 preds: ^bb0, ^bb2
          %51 = spirv.SLessThan %49, %cst288_i32 : i32
          spirv.BranchConditional %51, ^bb2, ^bb3
        ^bb2:  // pred: ^bb1
          %52 = spirv.UDiv %49, %cst32_i32 : i32
          %53 = spirv.UDiv %52, %cst3_i32 : i32
          %54 = spirv.UMod %52, %cst3_i32 : i32
          %55 = spirv.UMod %49, %cst32_i32 : i32
          %56 = spirv.IAdd %17, %53 : i32
          %57 = spirv.ISub %56, %cst1_i32 : i32
          %58 = spirv.IAdd %18, %54 : i32
          %59 = spirv.ISub %58, %cst1_i32 : i32
          %60 = spirv.ULessThan %57, %cst272_i32 : i32
          %61 = spirv.ULessThan %59, %cst480_i32 : i32
          %62 = spirv.LogicalAnd %60, %61 : i1
          %63 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %62, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %66 = spirv.IMul %14, %cst272_i32 : i32
            %67 = spirv.IAdd %66, %57 : i32
            %68 = spirv.IMul %67, %cst480_i32 : i32
            %69 = spirv.IAdd %68, %59 : i32
            %70 = spirv.IMul %69, %cst32_i32 : i32
            %71 = spirv.IAdd %70, %55 : i32
            %cst0_i32_13 = spirv.Constant 0 : i32
            %cst0_i32_14 = spirv.Constant 0 : i32
            %cst1_i32_15 = spirv.Constant 1 : i32
            %72 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_13, %71] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %73 = spirv.Load "StorageBuffer" %72 : f16
            %74 = spirv.FConvert %73 : f16 to f32
            %75 = spirv.IMul %52, %cst32_i32 : i32
            %76 = spirv.IAdd %75, %55 : i32
            %77 = spirv.IMul %76, %cst32_i32 : i32
            %78 = spirv.IAdd %77, %15 : i32
            %cst0_i32_16 = spirv.Constant 0 : i32
            %cst0_i32_17 = spirv.Constant 0 : i32
            %cst1_i32_18 = spirv.Constant 1 : i32
            %79 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_16, %78] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %80 = spirv.Load "StorageBuffer" %79 : f16
            %81 = spirv.FConvert %80 : f16 to f32
            %82 = spirv.GL.Fma %74, %81, %50 : f32
            spirv.Store "Function" %63, %82 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %63, %50 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %64 = spirv.Load "Function" %63 : f32
          spirv.Store "Function" %21, %64 : f32
          %65 = spirv.IAdd %49, %cst1_i32 : i32
          spirv.Branch ^bb1(%65, %64 : i32, f32)
        ^bb3:  // pred: ^bb1
          spirv.mlir.merge
        }
        %22 = spirv.Load "Function" %21 : f32
        %23 = spirv.IMul %14, %cst272_i32 : i32
        %24 = spirv.IAdd %23, %17 : i32
        %25 = spirv.IMul %24, %cst480_i32 : i32
        %26 = spirv.IAdd %25, %18 : i32
        %27 = spirv.IMul %26, %cst32_i32 : i32
        %28 = spirv.IAdd %27, %15 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst1_i32_9 = spirv.Constant 1 : i32
        %29 = spirv.AccessChain %main_arg_4_addr[%cst0_i32_7, %28] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %30 = spirv.Load "StorageBuffer" %29 : f16
        %31 = spirv.FConvert %30 : f16 to f32
        %32 = spirv.FAdd %22, %31 : f32
        %33 = spirv.FOrdLessThan %32, %cst_f32_2 : f32
        %34 = spirv.FMul %32, %cst_f32_1 : f32
        %35 = spirv.Select %33, %34, %32 : i1, f32
        %36 = spirv.IMul %14, %cst272_i32 : i32
        %37 = spirv.IAdd %36, %17 : i32
        %38 = spirv.IMul %37, %cst480_i32 : i32
        %39 = spirv.IAdd %38, %18 : i32
        %40 = spirv.IMul %39, %cst32_i32 : i32
        %41 = spirv.IAdd %40, %15 : i32
        %42 = spirv.IsNan %35 : f32
        %43 = spirv.IsNan %35 : f32
        %44 = spirv.LogicalOr %42, %43 : i1
        %45 = spirv.GL.FClamp %35, %cst_f32_0, %cst_f32 : f32
        %46 = spirv.Select %44, %35, %45 : i1, f32
        %47 = spirv.FConvert %46 : f32 to f16
        %cst0_i32_10 = spirv.Constant 0 : i32
        %cst0_i32_11 = spirv.Constant 0 : i32
        %cst1_i32_12 = spirv.Constant 1 : i32
        %48 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_10, %41] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %48, %47 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 128, 1, 1
  }
