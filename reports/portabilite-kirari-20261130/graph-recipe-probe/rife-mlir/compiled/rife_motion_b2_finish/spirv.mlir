spirv.module @__spv__rife Logical GLSL450 requires #spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]> {
    spirv.GlobalVariable @__builtin__GlobalInvocationId__ built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) {non_writable} : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_4 bind(0, 4) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>
      %cst16_i32 = spirv.Constant 16 : i32
      %cst12_i32 = spirv.Constant 12 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst_f32 = spirv.Constant 1.000000e+00 : f32
      %cst27_i32 = spirv.Constant 27 : i32
      %cst26_i32 = spirv.Constant 26 : i32
      %cst25_i32 = spirv.Constant 25 : i32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst24_i32 = spirv.Constant 24 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst0_i32_0 = spirv.Constant 0 : i32
      %cst0_i32_1 = spirv.Constant 0 : i32
      %cst1_i32_2 = spirv.Constant 1 : i32
      %0 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_0, %cst0_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %1 = spirv.Load "PushConstant" %0 : i32
      %cst0_i32_3 = spirv.Constant 0 : i32
      %cst0_i32_4 = spirv.Constant 0 : i32
      %cst1_i32_5 = spirv.Constant 1 : i32
      %2 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_3, %cst1_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %3 = spirv.Load "PushConstant" %2 : i32
      %cst0_i32_6 = spirv.Constant 0 : i32
      %cst0_i32_7 = spirv.Constant 0 : i32
      %cst1_i32_8 = spirv.Constant 1 : i32
      %4 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_6, %cst2_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %5 = spirv.Load "PushConstant" %4 : i32
      %cst0_i32_9 = spirv.Constant 0 : i32
      %cst0_i32_10 = spirv.Constant 0 : i32
      %cst1_i32_11 = spirv.Constant 1 : i32
      %6 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_9, %cst3_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<4 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %7 = spirv.Load "PushConstant" %6 : i32
      %__builtin__GlobalInvocationId___addr = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %8 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr : vector<3xi32>
      %9 = spirv.CompositeExtract %8[0 : i32] : vector<3xi32>
      %__builtin__GlobalInvocationId___addr_12 = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %10 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr_12 : vector<3xi32>
      %11 = spirv.CompositeExtract %10[1 : i32] : vector<3xi32>
      %12 = spirv.ULessThan %9, %3 : i32
      %13 = spirv.ULessThan %11, %1 : i32
      %14 = spirv.LogicalAnd %12, %13 : i1
      spirv.mlir.selection {
        spirv.BranchConditional %14, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %15 = spirv.IMul %1, %cst24_i32 : i32
        %16 = spirv.IAdd %15, %11 : i32
        %17 = spirv.IMul %16, %3 : i32
        %18 = spirv.IAdd %17, %9 : i32
        %cst0_i32_13 = spirv.Constant 0 : i32
        %cst0_i32_14 = spirv.Constant 0 : i32
        %cst1_i32_15 = spirv.Constant 1 : i32
        %19 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_13, %18] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %20 = spirv.Load "StorageBuffer" %19 : f16
        %21 = spirv.FConvert %20 : f16 to f32
        %22 = spirv.UMod %11, %cst2_i32 : i32
        %23 = spirv.IMul %22, %cst2_i32 : i32
        %24 = spirv.UMod %9, %cst2_i32 : i32
        %25 = spirv.IAdd %23, %24 : i32
        %26 = spirv.UDiv %11, %cst2_i32 : i32
        %27 = spirv.UDiv %9, %cst2_i32 : i32
        %28 = spirv.IMul %25, %5 : i32
        %29 = spirv.IAdd %28, %26 : i32
        %30 = spirv.IMul %29, %7 : i32
        %31 = spirv.IAdd %30, %27 : i32
        %cst0_i32_16 = spirv.Constant 0 : i32
        %cst0_i32_17 = spirv.Constant 0 : i32
        %cst1_i32_18 = spirv.Constant 1 : i32
        %32 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_16, %31] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %33 = spirv.Load "StorageBuffer" %32 : f16
        %34 = spirv.FConvert %33 : f16 to f32
        %35 = spirv.FAdd %21, %34 {no_contraction}  : f32
        %36 = spirv.IMul %11, %3 : i32
        %37 = spirv.IAdd %36, %9 : i32
        %38 = spirv.CompositeConstruct %35, %35 : (f32, f32) -> vector<2xf32>
        %39 = spirv.GL.PackHalf2x16 %38 : vector<2xf32> -> i32
        %40 = spirv.GL.UnpackHalf2x16 %39 : i32 -> vector<2xf32>
        %41 = spirv.CompositeExtract %40[0 : i32] : vector<2xf32>
        %42 = spirv.FConvert %41 : f32 to f16
        %cst0_i32_19 = spirv.Constant 0 : i32
        %cst0_i32_20 = spirv.Constant 0 : i32
        %cst1_i32_21 = spirv.Constant 1 : i32
        %43 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_19, %37] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %43, %42 : f16
        %44 = spirv.IMul %1, %cst25_i32 : i32
        %45 = spirv.IAdd %44, %11 : i32
        %46 = spirv.IMul %45, %3 : i32
        %47 = spirv.IAdd %46, %9 : i32
        %cst0_i32_22 = spirv.Constant 0 : i32
        %cst0_i32_23 = spirv.Constant 0 : i32
        %cst1_i32_24 = spirv.Constant 1 : i32
        %48 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_22, %47] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %49 = spirv.Load "StorageBuffer" %48 : f16
        %50 = spirv.FConvert %49 : f16 to f32
        %51 = spirv.UMod %11, %cst2_i32 : i32
        %52 = spirv.IMul %51, %cst2_i32 : i32
        %53 = spirv.UMod %9, %cst2_i32 : i32
        %54 = spirv.IAdd %52, %cst4_i32 : i32
        %55 = spirv.IAdd %54, %53 : i32
        %56 = spirv.UDiv %11, %cst2_i32 : i32
        %57 = spirv.UDiv %9, %cst2_i32 : i32
        %58 = spirv.IMul %55, %5 : i32
        %59 = spirv.IAdd %58, %56 : i32
        %60 = spirv.IMul %59, %7 : i32
        %61 = spirv.IAdd %60, %57 : i32
        %cst0_i32_25 = spirv.Constant 0 : i32
        %cst0_i32_26 = spirv.Constant 0 : i32
        %cst1_i32_27 = spirv.Constant 1 : i32
        %62 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_25, %61] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %63 = spirv.Load "StorageBuffer" %62 : f16
        %64 = spirv.FConvert %63 : f16 to f32
        %65 = spirv.FAdd %50, %64 {no_contraction}  : f32
        %66 = spirv.IAdd %1, %11 : i32
        %67 = spirv.IMul %66, %3 : i32
        %68 = spirv.IAdd %67, %9 : i32
        %69 = spirv.CompositeConstruct %65, %65 : (f32, f32) -> vector<2xf32>
        %70 = spirv.GL.PackHalf2x16 %69 : vector<2xf32> -> i32
        %71 = spirv.GL.UnpackHalf2x16 %70 : i32 -> vector<2xf32>
        %72 = spirv.CompositeExtract %71[0 : i32] : vector<2xf32>
        %73 = spirv.FConvert %72 : f32 to f16
        %cst0_i32_28 = spirv.Constant 0 : i32
        %cst0_i32_29 = spirv.Constant 0 : i32
        %cst1_i32_30 = spirv.Constant 1 : i32
        %74 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_28, %68] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %74, %73 : f16
        %75 = spirv.IMul %1, %cst26_i32 : i32
        %76 = spirv.IAdd %75, %11 : i32
        %77 = spirv.IMul %76, %3 : i32
        %78 = spirv.IAdd %77, %9 : i32
        %cst0_i32_31 = spirv.Constant 0 : i32
        %cst0_i32_32 = spirv.Constant 0 : i32
        %cst1_i32_33 = spirv.Constant 1 : i32
        %79 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_31, %78] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %80 = spirv.Load "StorageBuffer" %79 : f16
        %81 = spirv.FConvert %80 : f16 to f32
        %82 = spirv.UMod %11, %cst2_i32 : i32
        %83 = spirv.IMul %82, %cst2_i32 : i32
        %84 = spirv.UMod %9, %cst2_i32 : i32
        %85 = spirv.IAdd %83, %cst8_i32 : i32
        %86 = spirv.IAdd %85, %84 : i32
        %87 = spirv.UDiv %11, %cst2_i32 : i32
        %88 = spirv.UDiv %9, %cst2_i32 : i32
        %89 = spirv.IMul %86, %5 : i32
        %90 = spirv.IAdd %89, %87 : i32
        %91 = spirv.IMul %90, %7 : i32
        %92 = spirv.IAdd %91, %88 : i32
        %cst0_i32_34 = spirv.Constant 0 : i32
        %cst0_i32_35 = spirv.Constant 0 : i32
        %cst1_i32_36 = spirv.Constant 1 : i32
        %93 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_34, %92] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %94 = spirv.Load "StorageBuffer" %93 : f16
        %95 = spirv.FConvert %94 : f16 to f32
        %96 = spirv.FAdd %81, %95 {no_contraction}  : f32
        %97 = spirv.IMul %1, %cst2_i32 : i32
        %98 = spirv.IAdd %97, %11 : i32
        %99 = spirv.IMul %98, %3 : i32
        %100 = spirv.IAdd %99, %9 : i32
        %101 = spirv.CompositeConstruct %96, %96 : (f32, f32) -> vector<2xf32>
        %102 = spirv.GL.PackHalf2x16 %101 : vector<2xf32> -> i32
        %103 = spirv.GL.UnpackHalf2x16 %102 : i32 -> vector<2xf32>
        %104 = spirv.CompositeExtract %103[0 : i32] : vector<2xf32>
        %105 = spirv.FConvert %104 : f32 to f16
        %cst0_i32_37 = spirv.Constant 0 : i32
        %cst0_i32_38 = spirv.Constant 0 : i32
        %cst1_i32_39 = spirv.Constant 1 : i32
        %106 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_37, %100] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %106, %105 : f16
        %107 = spirv.IMul %1, %cst27_i32 : i32
        %108 = spirv.IAdd %107, %11 : i32
        %109 = spirv.IMul %108, %3 : i32
        %110 = spirv.IAdd %109, %9 : i32
        %cst0_i32_40 = spirv.Constant 0 : i32
        %cst0_i32_41 = spirv.Constant 0 : i32
        %cst1_i32_42 = spirv.Constant 1 : i32
        %111 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_40, %110] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %112 = spirv.Load "StorageBuffer" %111 : f16
        %113 = spirv.FConvert %112 : f16 to f32
        %114 = spirv.UMod %11, %cst2_i32 : i32
        %115 = spirv.IMul %114, %cst2_i32 : i32
        %116 = spirv.UMod %9, %cst2_i32 : i32
        %117 = spirv.IAdd %115, %cst12_i32 : i32
        %118 = spirv.IAdd %117, %116 : i32
        %119 = spirv.UDiv %11, %cst2_i32 : i32
        %120 = spirv.UDiv %9, %cst2_i32 : i32
        %121 = spirv.IMul %118, %5 : i32
        %122 = spirv.IAdd %121, %119 : i32
        %123 = spirv.IMul %122, %7 : i32
        %124 = spirv.IAdd %123, %120 : i32
        %cst0_i32_43 = spirv.Constant 0 : i32
        %cst0_i32_44 = spirv.Constant 0 : i32
        %cst1_i32_45 = spirv.Constant 1 : i32
        %125 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_43, %124] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %126 = spirv.Load "StorageBuffer" %125 : f16
        %127 = spirv.FConvert %126 : f16 to f32
        %128 = spirv.FAdd %113, %127 {no_contraction}  : f32
        %129 = spirv.IMul %1, %cst3_i32 : i32
        %130 = spirv.IAdd %129, %11 : i32
        %131 = spirv.IMul %130, %3 : i32
        %132 = spirv.IAdd %131, %9 : i32
        %133 = spirv.CompositeConstruct %128, %128 : (f32, f32) -> vector<2xf32>
        %134 = spirv.GL.PackHalf2x16 %133 : vector<2xf32> -> i32
        %135 = spirv.GL.UnpackHalf2x16 %134 : i32 -> vector<2xf32>
        %136 = spirv.CompositeExtract %135[0 : i32] : vector<2xf32>
        %137 = spirv.FConvert %136 : f32 to f16
        %cst0_i32_46 = spirv.Constant 0 : i32
        %cst0_i32_47 = spirv.Constant 0 : i32
        %cst1_i32_48 = spirv.Constant 1 : i32
        %138 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_46, %132] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %138, %137 : f16
        %139 = spirv.UMod %11, %cst2_i32 : i32
        %140 = spirv.IMul %139, %cst2_i32 : i32
        %141 = spirv.UMod %9, %cst2_i32 : i32
        %142 = spirv.IAdd %140, %cst16_i32 : i32
        %143 = spirv.IAdd %142, %141 : i32
        %144 = spirv.UDiv %11, %cst2_i32 : i32
        %145 = spirv.UDiv %9, %cst2_i32 : i32
        %146 = spirv.IMul %143, %5 : i32
        %147 = spirv.IAdd %146, %144 : i32
        %148 = spirv.IMul %147, %7 : i32
        %149 = spirv.IAdd %148, %145 : i32
        %cst0_i32_49 = spirv.Constant 0 : i32
        %cst0_i32_50 = spirv.Constant 0 : i32
        %cst1_i32_51 = spirv.Constant 1 : i32
        %150 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_49, %149] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %151 = spirv.Load "StorageBuffer" %150 : f16
        %152 = spirv.FConvert %151 : f16 to f32
        %153 = spirv.FNegate %152 : f32
        %154 = spirv.GL.Exp %153 : f32
        %155 = spirv.FAdd %154, %cst_f32 {no_contraction}  : f32
        %156 = spirv.FDiv %cst_f32, %155 : f32
        %157 = spirv.IMul %11, %3 : i32
        %158 = spirv.IAdd %157, %9 : i32
        %159 = spirv.CompositeConstruct %156, %156 : (f32, f32) -> vector<2xf32>
        %160 = spirv.GL.PackHalf2x16 %159 : vector<2xf32> -> i32
        %161 = spirv.GL.UnpackHalf2x16 %160 : i32 -> vector<2xf32>
        %162 = spirv.CompositeExtract %161[0 : i32] : vector<2xf32>
        %163 = spirv.FConvert %162 : f32 to f16
        %cst0_i32_52 = spirv.Constant 0 : i32
        %cst0_i32_53 = spirv.Constant 0 : i32
        %cst1_i32_54 = spirv.Constant 1 : i32
        %164 = spirv.AccessChain %main_arg_4_addr[%cst0_i32_52, %158] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %164, %163 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__GlobalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 16, 16, 1
  }
