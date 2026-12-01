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
          %41 = spirv.ULessThan %39, %cst68_i32 : i32
          %42 = spirv.ULessThan %40, %cst120_i32 : i32
          %43 = spirv.LogicalAnd %41, %42 : i1
          %44 = spirv.Variable : !spirv.ptr<f32, Function>
          spirv.mlir.selection {
            spirv.BranchConditional %43, ^bb1, ^bb2
          ^bb1:  // pred: ^bb0
            %47 = spirv.IMul %14, %cst68_i32 : i32
            %48 = spirv.IAdd %47, %39 : i32
            %49 = spirv.IMul %48, %cst120_i32 : i32
            %50 = spirv.IAdd %49, %40 : i32
            %51 = spirv.IMul %50, %cst96_i32 : i32
            %52 = spirv.IAdd %51, %37 : i32
            %cst0_i32_7 = spirv.Constant 0 : i32
            %cst0_i32_8 = spirv.Constant 0 : i32
            %cst1_i32_9 = spirv.Constant 1 : i32
            %53 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_7, %52] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %54 = spirv.Load "StorageBuffer" %53 : f32
            %55 = spirv.UDiv %15, %cst16_i32 : i32
            %56 = spirv.UMod %15, %cst16_i32 : i32
            %57 = spirv.IMul %55, %cst4_i32 : i32
            %58 = spirv.IAdd %57, %34 : i32
            %59 = spirv.IMul %58, %cst96_i32 : i32
            %60 = spirv.IAdd %59, %37 : i32
            %61 = spirv.IMul %60, %cst16_i32 : i32
            %62 = spirv.IAdd %61, %56 : i32
            %cst0_i32_10 = spirv.Constant 0 : i32
            %cst0_i32_11 = spirv.Constant 0 : i32
            %cst1_i32_12 = spirv.Constant 1 : i32
            %63 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_10, %62] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
            %64 = spirv.Load "StorageBuffer" %63 : f32
            %65 = spirv.GL.Fma %54, %64, %32 : f32
            spirv.Store "Function" %44, %65 : f32
            spirv.Branch ^bb3
          ^bb2:  // pred: ^bb0
            spirv.Store "Function" %44, %32 : f32
            spirv.Branch ^bb3
          ^bb3:  // 2 preds: ^bb1, ^bb2
            spirv.mlir.merge
          }
          %45 = spirv.Load "Function" %44 : f32
          spirv.Store "Function" %19, %45 : f32
          %46 = spirv.IAdd %31, %cst1_i32 : i32
          spirv.Branch ^bb1(%46, %45 : i32, f32)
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
