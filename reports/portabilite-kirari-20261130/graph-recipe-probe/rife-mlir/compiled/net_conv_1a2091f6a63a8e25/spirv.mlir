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
