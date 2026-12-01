spirv.module @__spv__rife Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_6 bind(0, 6) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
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
