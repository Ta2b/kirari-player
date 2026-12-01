module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__GlobalInvocationId__ built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>
      %cst14_i32 = spirv.Constant 14 : i32
      %cst13_i32 = spirv.Constant 13 : i32
      %cst12_i32 = spirv.Constant 12 : i32
      %cst11_i32 = spirv.Constant 11 : i32
      %cst10_i32 = spirv.Constant 10 : i32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst7_i32 = spirv.Constant 7 : i32
      %cst6_i32 = spirv.Constant 6 : i32
      %cst5_i32 = spirv.Constant 5 : i32
      %cst_f32 = spirv.Constant 2.500000e-01 : f32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst0_i32_0 = spirv.Constant 0 : i32
      %cst0_i32_1 = spirv.Constant 0 : i32
      %cst1_i32_2 = spirv.Constant 1 : i32
      %0 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_0, %cst0_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %1 = spirv.Load "PushConstant" %0 : i32
      %cst0_i32_3 = spirv.Constant 0 : i32
      %cst0_i32_4 = spirv.Constant 0 : i32
      %cst1_i32_5 = spirv.Constant 1 : i32
      %2 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_3, %cst1_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %3 = spirv.Load "PushConstant" %2 : i32
      %cst0_i32_6 = spirv.Constant 0 : i32
      %cst0_i32_7 = spirv.Constant 0 : i32
      %cst1_i32_8 = spirv.Constant 1 : i32
      %4 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_6, %cst2_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %5 = spirv.Load "PushConstant" %4 : i32
      %cst0_i32_9 = spirv.Constant 0 : i32
      %cst0_i32_10 = spirv.Constant 0 : i32
      %cst1_i32_11 = spirv.Constant 1 : i32
      %6 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_9, %cst3_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %7 = spirv.Load "PushConstant" %6 : i32
      %cst0_i32_12 = spirv.Constant 0 : i32
      %cst0_i32_13 = spirv.Constant 0 : i32
      %cst1_i32_14 = spirv.Constant 1 : i32
      %8 = spirv.AccessChain %main_arg_3_addr[%cst0_i32_12, %cst4_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<5 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %9 = spirv.Load "PushConstant" %8 : i32
      %__builtin__GlobalInvocationId___addr = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %10 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr : vector<3xi32>
      %11 = spirv.CompositeExtract %10[0 : i32] : vector<3xi32>
      %__builtin__GlobalInvocationId___addr_15 = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %12 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr_15 : vector<3xi32>
      %13 = spirv.CompositeExtract %12[1 : i32] : vector<3xi32>
      %14 = spirv.ULessThan %11, %9 : i32
      %15 = spirv.ULessThan %13, %7 : i32
      %16 = spirv.LogicalAnd %14, %15 : i1
      spirv.mlir.selection {
        spirv.BranchConditional %16, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %17 = spirv.UDiv %5, %cst2_i32 : i32
        %18 = spirv.ISub %17, %cst1_i32 : i32
        %19 = spirv.IMul %5, %13 : i32
        %20 = spirv.IAdd %19, %18 : i32
        %21 = spirv.IMul %5, %11 : i32
        %22 = spirv.IAdd %21, %18 : i32
        %23 = spirv.IAdd %22, %cst1_i32 : i32
        %24 = spirv.IAdd %20, %cst1_i32 : i32
        %25 = spirv.IAdd %20, %cst1_i32 : i32
        %26 = spirv.IAdd %22, %cst1_i32 : i32
        %27 = spirv.IMul %20, %3 : i32
        %28 = spirv.IAdd %27, %22 : i32
        %cst0_i32_16 = spirv.Constant 0 : i32
        %cst0_i32_17 = spirv.Constant 0 : i32
        %cst1_i32_18 = spirv.Constant 1 : i32
        %29 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_16, %28] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %30 = spirv.Load "StorageBuffer" %29 : f16
        %31 = spirv.FConvert %30 : f16 to f32
        %32 = spirv.IMul %20, %3 : i32
        %33 = spirv.IAdd %32, %23 : i32
        %cst0_i32_19 = spirv.Constant 0 : i32
        %cst0_i32_20 = spirv.Constant 0 : i32
        %cst1_i32_21 = spirv.Constant 1 : i32
        %34 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_19, %33] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %35 = spirv.Load "StorageBuffer" %34 : f16
        %36 = spirv.FConvert %35 : f16 to f32
        %37 = spirv.IMul %24, %3 : i32
        %38 = spirv.IAdd %37, %22 : i32
        %cst0_i32_22 = spirv.Constant 0 : i32
        %cst0_i32_23 = spirv.Constant 0 : i32
        %cst1_i32_24 = spirv.Constant 1 : i32
        %39 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_22, %38] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %40 = spirv.Load "StorageBuffer" %39 : f16
        %41 = spirv.FConvert %40 : f16 to f32
        %42 = spirv.IMul %25, %3 : i32
        %43 = spirv.IAdd %42, %26 : i32
        %cst0_i32_25 = spirv.Constant 0 : i32
        %cst0_i32_26 = spirv.Constant 0 : i32
        %cst1_i32_27 = spirv.Constant 1 : i32
        %44 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_25, %43] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %45 = spirv.Load "StorageBuffer" %44 : f16
        %46 = spirv.FConvert %45 : f16 to f32
        %47 = spirv.FAdd %31, %36 : f32
        %48 = spirv.FAdd %47, %41 : f32
        %49 = spirv.FAdd %48, %46 : f32
        %50 = spirv.IMul %13, %9 : i32
        %51 = spirv.IAdd %50, %11 : i32
        %52 = spirv.FMul %49, %cst_f32 : f32
        %cst0_i32_28 = spirv.Constant 0 : i32
        %cst0_i32_29 = spirv.Constant 0 : i32
        %cst1_i32_30 = spirv.Constant 1 : i32
        %53 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_28, %51] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %53, %52 : f32
        %54 = spirv.IAdd %1, %20 : i32
        %55 = spirv.IMul %54, %3 : i32
        %56 = spirv.IAdd %55, %22 : i32
        %cst0_i32_31 = spirv.Constant 0 : i32
        %cst0_i32_32 = spirv.Constant 0 : i32
        %cst1_i32_33 = spirv.Constant 1 : i32
        %57 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_31, %56] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %58 = spirv.Load "StorageBuffer" %57 : f16
        %59 = spirv.FConvert %58 : f16 to f32
        %60 = spirv.IAdd %1, %20 : i32
        %61 = spirv.IMul %60, %3 : i32
        %62 = spirv.IAdd %61, %23 : i32
        %cst0_i32_34 = spirv.Constant 0 : i32
        %cst0_i32_35 = spirv.Constant 0 : i32
        %cst1_i32_36 = spirv.Constant 1 : i32
        %63 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_34, %62] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %64 = spirv.Load "StorageBuffer" %63 : f16
        %65 = spirv.FConvert %64 : f16 to f32
        %66 = spirv.IAdd %1, %24 : i32
        %67 = spirv.IMul %66, %3 : i32
        %68 = spirv.IAdd %67, %22 : i32
        %cst0_i32_37 = spirv.Constant 0 : i32
        %cst0_i32_38 = spirv.Constant 0 : i32
        %cst1_i32_39 = spirv.Constant 1 : i32
        %69 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_37, %68] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %70 = spirv.Load "StorageBuffer" %69 : f16
        %71 = spirv.FConvert %70 : f16 to f32
        %72 = spirv.IAdd %1, %25 : i32
        %73 = spirv.IMul %72, %3 : i32
        %74 = spirv.IAdd %73, %26 : i32
        %cst0_i32_40 = spirv.Constant 0 : i32
        %cst0_i32_41 = spirv.Constant 0 : i32
        %cst1_i32_42 = spirv.Constant 1 : i32
        %75 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_40, %74] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %76 = spirv.Load "StorageBuffer" %75 : f16
        %77 = spirv.FConvert %76 : f16 to f32
        %78 = spirv.FAdd %59, %65 : f32
        %79 = spirv.FAdd %78, %71 : f32
        %80 = spirv.FAdd %79, %77 : f32
        %81 = spirv.IAdd %7, %13 : i32
        %82 = spirv.IMul %81, %9 : i32
        %83 = spirv.IAdd %82, %11 : i32
        %84 = spirv.FMul %80, %cst_f32 : f32
        %cst0_i32_43 = spirv.Constant 0 : i32
        %cst0_i32_44 = spirv.Constant 0 : i32
        %cst1_i32_45 = spirv.Constant 1 : i32
        %85 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_43, %83] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %85, %84 : f32
        %86 = spirv.IMul %1, %cst2_i32 : i32
        %87 = spirv.IAdd %86, %20 : i32
        %88 = spirv.IMul %87, %3 : i32
        %89 = spirv.IAdd %88, %22 : i32
        %cst0_i32_46 = spirv.Constant 0 : i32
        %cst0_i32_47 = spirv.Constant 0 : i32
        %cst1_i32_48 = spirv.Constant 1 : i32
        %90 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_46, %89] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %91 = spirv.Load "StorageBuffer" %90 : f16
        %92 = spirv.FConvert %91 : f16 to f32
        %93 = spirv.IMul %1, %cst2_i32 : i32
        %94 = spirv.IAdd %93, %20 : i32
        %95 = spirv.IMul %94, %3 : i32
        %96 = spirv.IAdd %95, %23 : i32
        %cst0_i32_49 = spirv.Constant 0 : i32
        %cst0_i32_50 = spirv.Constant 0 : i32
        %cst1_i32_51 = spirv.Constant 1 : i32
        %97 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_49, %96] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %98 = spirv.Load "StorageBuffer" %97 : f16
        %99 = spirv.FConvert %98 : f16 to f32
        %100 = spirv.IMul %1, %cst2_i32 : i32
        %101 = spirv.IAdd %100, %24 : i32
        %102 = spirv.IMul %101, %3 : i32
        %103 = spirv.IAdd %102, %22 : i32
        %cst0_i32_52 = spirv.Constant 0 : i32
        %cst0_i32_53 = spirv.Constant 0 : i32
        %cst1_i32_54 = spirv.Constant 1 : i32
        %104 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_52, %103] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %105 = spirv.Load "StorageBuffer" %104 : f16
        %106 = spirv.FConvert %105 : f16 to f32
        %107 = spirv.IMul %1, %cst2_i32 : i32
        %108 = spirv.IAdd %107, %25 : i32
        %109 = spirv.IMul %108, %3 : i32
        %110 = spirv.IAdd %109, %26 : i32
        %cst0_i32_55 = spirv.Constant 0 : i32
        %cst0_i32_56 = spirv.Constant 0 : i32
        %cst1_i32_57 = spirv.Constant 1 : i32
        %111 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_55, %110] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %112 = spirv.Load "StorageBuffer" %111 : f16
        %113 = spirv.FConvert %112 : f16 to f32
        %114 = spirv.FAdd %92, %99 : f32
        %115 = spirv.FAdd %114, %106 : f32
        %116 = spirv.FAdd %115, %113 : f32
        %117 = spirv.IMul %7, %cst2_i32 : i32
        %118 = spirv.IAdd %117, %13 : i32
        %119 = spirv.IMul %118, %9 : i32
        %120 = spirv.IAdd %119, %11 : i32
        %121 = spirv.FMul %116, %cst_f32 : f32
        %cst0_i32_58 = spirv.Constant 0 : i32
        %cst0_i32_59 = spirv.Constant 0 : i32
        %cst1_i32_60 = spirv.Constant 1 : i32
        %122 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_58, %120] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %122, %121 : f32
        %123 = spirv.IMul %1, %cst3_i32 : i32
        %124 = spirv.IAdd %123, %20 : i32
        %125 = spirv.IMul %124, %3 : i32
        %126 = spirv.IAdd %125, %22 : i32
        %cst0_i32_61 = spirv.Constant 0 : i32
        %cst0_i32_62 = spirv.Constant 0 : i32
        %cst1_i32_63 = spirv.Constant 1 : i32
        %127 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_61, %126] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %128 = spirv.Load "StorageBuffer" %127 : f16
        %129 = spirv.FConvert %128 : f16 to f32
        %130 = spirv.IMul %1, %cst3_i32 : i32
        %131 = spirv.IAdd %130, %20 : i32
        %132 = spirv.IMul %131, %3 : i32
        %133 = spirv.IAdd %132, %23 : i32
        %cst0_i32_64 = spirv.Constant 0 : i32
        %cst0_i32_65 = spirv.Constant 0 : i32
        %cst1_i32_66 = spirv.Constant 1 : i32
        %134 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_64, %133] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %135 = spirv.Load "StorageBuffer" %134 : f16
        %136 = spirv.FConvert %135 : f16 to f32
        %137 = spirv.IMul %1, %cst3_i32 : i32
        %138 = spirv.IAdd %137, %24 : i32
        %139 = spirv.IMul %138, %3 : i32
        %140 = spirv.IAdd %139, %22 : i32
        %cst0_i32_67 = spirv.Constant 0 : i32
        %cst0_i32_68 = spirv.Constant 0 : i32
        %cst1_i32_69 = spirv.Constant 1 : i32
        %141 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_67, %140] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %142 = spirv.Load "StorageBuffer" %141 : f16
        %143 = spirv.FConvert %142 : f16 to f32
        %144 = spirv.IMul %1, %cst3_i32 : i32
        %145 = spirv.IAdd %144, %25 : i32
        %146 = spirv.IMul %145, %3 : i32
        %147 = spirv.IAdd %146, %26 : i32
        %cst0_i32_70 = spirv.Constant 0 : i32
        %cst0_i32_71 = spirv.Constant 0 : i32
        %cst1_i32_72 = spirv.Constant 1 : i32
        %148 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_70, %147] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %149 = spirv.Load "StorageBuffer" %148 : f16
        %150 = spirv.FConvert %149 : f16 to f32
        %151 = spirv.FAdd %129, %136 : f32
        %152 = spirv.FAdd %151, %143 : f32
        %153 = spirv.FAdd %152, %150 : f32
        %154 = spirv.IMul %7, %cst3_i32 : i32
        %155 = spirv.IAdd %154, %13 : i32
        %156 = spirv.IMul %155, %9 : i32
        %157 = spirv.IAdd %156, %11 : i32
        %158 = spirv.FMul %153, %cst_f32 : f32
        %cst0_i32_73 = spirv.Constant 0 : i32
        %cst0_i32_74 = spirv.Constant 0 : i32
        %cst1_i32_75 = spirv.Constant 1 : i32
        %159 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_73, %157] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %159, %158 : f32
        %160 = spirv.IMul %1, %cst4_i32 : i32
        %161 = spirv.IAdd %160, %20 : i32
        %162 = spirv.IMul %161, %3 : i32
        %163 = spirv.IAdd %162, %22 : i32
        %cst0_i32_76 = spirv.Constant 0 : i32
        %cst0_i32_77 = spirv.Constant 0 : i32
        %cst1_i32_78 = spirv.Constant 1 : i32
        %164 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_76, %163] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %165 = spirv.Load "StorageBuffer" %164 : f16
        %166 = spirv.FConvert %165 : f16 to f32
        %167 = spirv.IMul %1, %cst4_i32 : i32
        %168 = spirv.IAdd %167, %20 : i32
        %169 = spirv.IMul %168, %3 : i32
        %170 = spirv.IAdd %169, %23 : i32
        %cst0_i32_79 = spirv.Constant 0 : i32
        %cst0_i32_80 = spirv.Constant 0 : i32
        %cst1_i32_81 = spirv.Constant 1 : i32
        %171 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_79, %170] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %172 = spirv.Load "StorageBuffer" %171 : f16
        %173 = spirv.FConvert %172 : f16 to f32
        %174 = spirv.IMul %1, %cst4_i32 : i32
        %175 = spirv.IAdd %174, %24 : i32
        %176 = spirv.IMul %175, %3 : i32
        %177 = spirv.IAdd %176, %22 : i32
        %cst0_i32_82 = spirv.Constant 0 : i32
        %cst0_i32_83 = spirv.Constant 0 : i32
        %cst1_i32_84 = spirv.Constant 1 : i32
        %178 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_82, %177] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %179 = spirv.Load "StorageBuffer" %178 : f16
        %180 = spirv.FConvert %179 : f16 to f32
        %181 = spirv.IMul %1, %cst4_i32 : i32
        %182 = spirv.IAdd %181, %25 : i32
        %183 = spirv.IMul %182, %3 : i32
        %184 = spirv.IAdd %183, %26 : i32
        %cst0_i32_85 = spirv.Constant 0 : i32
        %cst0_i32_86 = spirv.Constant 0 : i32
        %cst1_i32_87 = spirv.Constant 1 : i32
        %185 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_85, %184] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %186 = spirv.Load "StorageBuffer" %185 : f16
        %187 = spirv.FConvert %186 : f16 to f32
        %188 = spirv.FAdd %166, %173 : f32
        %189 = spirv.FAdd %188, %180 : f32
        %190 = spirv.FAdd %189, %187 : f32
        %191 = spirv.IMul %7, %cst4_i32 : i32
        %192 = spirv.IAdd %191, %13 : i32
        %193 = spirv.IMul %192, %9 : i32
        %194 = spirv.IAdd %193, %11 : i32
        %195 = spirv.FMul %190, %cst_f32 : f32
        %cst0_i32_88 = spirv.Constant 0 : i32
        %cst0_i32_89 = spirv.Constant 0 : i32
        %cst1_i32_90 = spirv.Constant 1 : i32
        %196 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_88, %194] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %196, %195 : f32
        %197 = spirv.IMul %1, %cst5_i32 : i32
        %198 = spirv.IAdd %197, %20 : i32
        %199 = spirv.IMul %198, %3 : i32
        %200 = spirv.IAdd %199, %22 : i32
        %cst0_i32_91 = spirv.Constant 0 : i32
        %cst0_i32_92 = spirv.Constant 0 : i32
        %cst1_i32_93 = spirv.Constant 1 : i32
        %201 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_91, %200] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %202 = spirv.Load "StorageBuffer" %201 : f16
        %203 = spirv.FConvert %202 : f16 to f32
        %204 = spirv.IMul %1, %cst5_i32 : i32
        %205 = spirv.IAdd %204, %20 : i32
        %206 = spirv.IMul %205, %3 : i32
        %207 = spirv.IAdd %206, %23 : i32
        %cst0_i32_94 = spirv.Constant 0 : i32
        %cst0_i32_95 = spirv.Constant 0 : i32
        %cst1_i32_96 = spirv.Constant 1 : i32
        %208 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_94, %207] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %209 = spirv.Load "StorageBuffer" %208 : f16
        %210 = spirv.FConvert %209 : f16 to f32
        %211 = spirv.IMul %1, %cst5_i32 : i32
        %212 = spirv.IAdd %211, %24 : i32
        %213 = spirv.IMul %212, %3 : i32
        %214 = spirv.IAdd %213, %22 : i32
        %cst0_i32_97 = spirv.Constant 0 : i32
        %cst0_i32_98 = spirv.Constant 0 : i32
        %cst1_i32_99 = spirv.Constant 1 : i32
        %215 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_97, %214] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %216 = spirv.Load "StorageBuffer" %215 : f16
        %217 = spirv.FConvert %216 : f16 to f32
        %218 = spirv.IMul %1, %cst5_i32 : i32
        %219 = spirv.IAdd %218, %25 : i32
        %220 = spirv.IMul %219, %3 : i32
        %221 = spirv.IAdd %220, %26 : i32
        %cst0_i32_100 = spirv.Constant 0 : i32
        %cst0_i32_101 = spirv.Constant 0 : i32
        %cst1_i32_102 = spirv.Constant 1 : i32
        %222 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_100, %221] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %223 = spirv.Load "StorageBuffer" %222 : f16
        %224 = spirv.FConvert %223 : f16 to f32
        %225 = spirv.FAdd %203, %210 : f32
        %226 = spirv.FAdd %225, %217 : f32
        %227 = spirv.FAdd %226, %224 : f32
        %228 = spirv.IMul %7, %cst5_i32 : i32
        %229 = spirv.IAdd %228, %13 : i32
        %230 = spirv.IMul %229, %9 : i32
        %231 = spirv.IAdd %230, %11 : i32
        %232 = spirv.FMul %227, %cst_f32 : f32
        %cst0_i32_103 = spirv.Constant 0 : i32
        %cst0_i32_104 = spirv.Constant 0 : i32
        %cst1_i32_105 = spirv.Constant 1 : i32
        %233 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_103, %231] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %233, %232 : f32
        %234 = spirv.IMul %20, %3 : i32
        %235 = spirv.IAdd %234, %22 : i32
        %cst0_i32_106 = spirv.Constant 0 : i32
        %cst0_i32_107 = spirv.Constant 0 : i32
        %cst1_i32_108 = spirv.Constant 1 : i32
        %236 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_106, %235] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %237 = spirv.Load "StorageBuffer" %236 : f32
        %238 = spirv.IMul %20, %3 : i32
        %239 = spirv.IAdd %238, %23 : i32
        %cst0_i32_109 = spirv.Constant 0 : i32
        %cst0_i32_110 = spirv.Constant 0 : i32
        %cst1_i32_111 = spirv.Constant 1 : i32
        %240 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_109, %239] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %241 = spirv.Load "StorageBuffer" %240 : f32
        %242 = spirv.IMul %24, %3 : i32
        %243 = spirv.IAdd %242, %22 : i32
        %cst0_i32_112 = spirv.Constant 0 : i32
        %cst0_i32_113 = spirv.Constant 0 : i32
        %cst1_i32_114 = spirv.Constant 1 : i32
        %244 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_112, %243] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %245 = spirv.Load "StorageBuffer" %244 : f32
        %246 = spirv.IMul %25, %3 : i32
        %247 = spirv.IAdd %246, %26 : i32
        %cst0_i32_115 = spirv.Constant 0 : i32
        %cst0_i32_116 = spirv.Constant 0 : i32
        %cst1_i32_117 = spirv.Constant 1 : i32
        %248 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_115, %247] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %249 = spirv.Load "StorageBuffer" %248 : f32
        %250 = spirv.FAdd %237, %241 : f32
        %251 = spirv.FAdd %250, %245 : f32
        %252 = spirv.FAdd %251, %249 : f32
        %253 = spirv.IMul %7, %cst6_i32 : i32
        %254 = spirv.IAdd %253, %13 : i32
        %255 = spirv.IMul %254, %9 : i32
        %256 = spirv.IAdd %255, %11 : i32
        %257 = spirv.FMul %252, %cst_f32 : f32
        %cst0_i32_118 = spirv.Constant 0 : i32
        %cst0_i32_119 = spirv.Constant 0 : i32
        %cst1_i32_120 = spirv.Constant 1 : i32
        %258 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_118, %256] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %258, %257 : f32
        %259 = spirv.IAdd %1, %20 : i32
        %260 = spirv.IMul %259, %3 : i32
        %261 = spirv.IAdd %260, %22 : i32
        %cst0_i32_121 = spirv.Constant 0 : i32
        %cst0_i32_122 = spirv.Constant 0 : i32
        %cst1_i32_123 = spirv.Constant 1 : i32
        %262 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_121, %261] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %263 = spirv.Load "StorageBuffer" %262 : f32
        %264 = spirv.IAdd %1, %20 : i32
        %265 = spirv.IMul %264, %3 : i32
        %266 = spirv.IAdd %265, %23 : i32
        %cst0_i32_124 = spirv.Constant 0 : i32
        %cst0_i32_125 = spirv.Constant 0 : i32
        %cst1_i32_126 = spirv.Constant 1 : i32
        %267 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_124, %266] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %268 = spirv.Load "StorageBuffer" %267 : f32
        %269 = spirv.IAdd %1, %24 : i32
        %270 = spirv.IMul %269, %3 : i32
        %271 = spirv.IAdd %270, %22 : i32
        %cst0_i32_127 = spirv.Constant 0 : i32
        %cst0_i32_128 = spirv.Constant 0 : i32
        %cst1_i32_129 = spirv.Constant 1 : i32
        %272 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_127, %271] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %273 = spirv.Load "StorageBuffer" %272 : f32
        %274 = spirv.IAdd %1, %25 : i32
        %275 = spirv.IMul %274, %3 : i32
        %276 = spirv.IAdd %275, %26 : i32
        %cst0_i32_130 = spirv.Constant 0 : i32
        %cst0_i32_131 = spirv.Constant 0 : i32
        %cst1_i32_132 = spirv.Constant 1 : i32
        %277 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_130, %276] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %278 = spirv.Load "StorageBuffer" %277 : f32
        %279 = spirv.FAdd %263, %268 : f32
        %280 = spirv.FAdd %279, %273 : f32
        %281 = spirv.FAdd %280, %278 : f32
        %282 = spirv.IMul %7, %cst7_i32 : i32
        %283 = spirv.IAdd %282, %13 : i32
        %284 = spirv.IMul %283, %9 : i32
        %285 = spirv.IAdd %284, %11 : i32
        %286 = spirv.FMul %281, %cst_f32 : f32
        %cst0_i32_133 = spirv.Constant 0 : i32
        %cst0_i32_134 = spirv.Constant 0 : i32
        %cst1_i32_135 = spirv.Constant 1 : i32
        %287 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_133, %285] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %287, %286 : f32
        %288 = spirv.IMul %1, %cst2_i32 : i32
        %289 = spirv.IAdd %288, %20 : i32
        %290 = spirv.IMul %289, %3 : i32
        %291 = spirv.IAdd %290, %22 : i32
        %cst0_i32_136 = spirv.Constant 0 : i32
        %cst0_i32_137 = spirv.Constant 0 : i32
        %cst1_i32_138 = spirv.Constant 1 : i32
        %292 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_136, %291] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %293 = spirv.Load "StorageBuffer" %292 : f32
        %294 = spirv.IMul %1, %cst2_i32 : i32
        %295 = spirv.IAdd %294, %20 : i32
        %296 = spirv.IMul %295, %3 : i32
        %297 = spirv.IAdd %296, %23 : i32
        %cst0_i32_139 = spirv.Constant 0 : i32
        %cst0_i32_140 = spirv.Constant 0 : i32
        %cst1_i32_141 = spirv.Constant 1 : i32
        %298 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_139, %297] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %299 = spirv.Load "StorageBuffer" %298 : f32
        %300 = spirv.IMul %1, %cst2_i32 : i32
        %301 = spirv.IAdd %300, %24 : i32
        %302 = spirv.IMul %301, %3 : i32
        %303 = spirv.IAdd %302, %22 : i32
        %cst0_i32_142 = spirv.Constant 0 : i32
        %cst0_i32_143 = spirv.Constant 0 : i32
        %cst1_i32_144 = spirv.Constant 1 : i32
        %304 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_142, %303] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %305 = spirv.Load "StorageBuffer" %304 : f32
        %306 = spirv.IMul %1, %cst2_i32 : i32
        %307 = spirv.IAdd %306, %25 : i32
        %308 = spirv.IMul %307, %3 : i32
        %309 = spirv.IAdd %308, %26 : i32
        %cst0_i32_145 = spirv.Constant 0 : i32
        %cst0_i32_146 = spirv.Constant 0 : i32
        %cst1_i32_147 = spirv.Constant 1 : i32
        %310 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_145, %309] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %311 = spirv.Load "StorageBuffer" %310 : f32
        %312 = spirv.FAdd %293, %299 : f32
        %313 = spirv.FAdd %312, %305 : f32
        %314 = spirv.FAdd %313, %311 : f32
        %315 = spirv.IMul %7, %cst8_i32 : i32
        %316 = spirv.IAdd %315, %13 : i32
        %317 = spirv.IMul %316, %9 : i32
        %318 = spirv.IAdd %317, %11 : i32
        %319 = spirv.FMul %314, %cst_f32 : f32
        %cst0_i32_148 = spirv.Constant 0 : i32
        %cst0_i32_149 = spirv.Constant 0 : i32
        %cst1_i32_150 = spirv.Constant 1 : i32
        %320 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_148, %318] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %320, %319 : f32
        %321 = spirv.IMul %1, %cst3_i32 : i32
        %322 = spirv.IAdd %321, %20 : i32
        %323 = spirv.IMul %322, %3 : i32
        %324 = spirv.IAdd %323, %22 : i32
        %cst0_i32_151 = spirv.Constant 0 : i32
        %cst0_i32_152 = spirv.Constant 0 : i32
        %cst1_i32_153 = spirv.Constant 1 : i32
        %325 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_151, %324] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %326 = spirv.Load "StorageBuffer" %325 : f32
        %327 = spirv.IMul %1, %cst3_i32 : i32
        %328 = spirv.IAdd %327, %20 : i32
        %329 = spirv.IMul %328, %3 : i32
        %330 = spirv.IAdd %329, %23 : i32
        %cst0_i32_154 = spirv.Constant 0 : i32
        %cst0_i32_155 = spirv.Constant 0 : i32
        %cst1_i32_156 = spirv.Constant 1 : i32
        %331 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_154, %330] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %332 = spirv.Load "StorageBuffer" %331 : f32
        %333 = spirv.IMul %1, %cst3_i32 : i32
        %334 = spirv.IAdd %333, %24 : i32
        %335 = spirv.IMul %334, %3 : i32
        %336 = spirv.IAdd %335, %22 : i32
        %cst0_i32_157 = spirv.Constant 0 : i32
        %cst0_i32_158 = spirv.Constant 0 : i32
        %cst1_i32_159 = spirv.Constant 1 : i32
        %337 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_157, %336] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %338 = spirv.Load "StorageBuffer" %337 : f32
        %339 = spirv.IMul %1, %cst3_i32 : i32
        %340 = spirv.IAdd %339, %25 : i32
        %341 = spirv.IMul %340, %3 : i32
        %342 = spirv.IAdd %341, %26 : i32
        %cst0_i32_160 = spirv.Constant 0 : i32
        %cst0_i32_161 = spirv.Constant 0 : i32
        %cst1_i32_162 = spirv.Constant 1 : i32
        %343 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_160, %342] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %344 = spirv.Load "StorageBuffer" %343 : f32
        %345 = spirv.FAdd %326, %332 : f32
        %346 = spirv.FAdd %345, %338 : f32
        %347 = spirv.FAdd %346, %344 : f32
        %348 = spirv.IMul %7, %cst9_i32 : i32
        %349 = spirv.IAdd %348, %13 : i32
        %350 = spirv.IMul %349, %9 : i32
        %351 = spirv.IAdd %350, %11 : i32
        %352 = spirv.FMul %347, %cst_f32 : f32
        %cst0_i32_163 = spirv.Constant 0 : i32
        %cst0_i32_164 = spirv.Constant 0 : i32
        %cst1_i32_165 = spirv.Constant 1 : i32
        %353 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_163, %351] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %353, %352 : f32
        %354 = spirv.IMul %1, %cst4_i32 : i32
        %355 = spirv.IAdd %354, %20 : i32
        %356 = spirv.IMul %355, %3 : i32
        %357 = spirv.IAdd %356, %22 : i32
        %cst0_i32_166 = spirv.Constant 0 : i32
        %cst0_i32_167 = spirv.Constant 0 : i32
        %cst1_i32_168 = spirv.Constant 1 : i32
        %358 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_166, %357] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %359 = spirv.Load "StorageBuffer" %358 : f32
        %360 = spirv.IMul %1, %cst4_i32 : i32
        %361 = spirv.IAdd %360, %20 : i32
        %362 = spirv.IMul %361, %3 : i32
        %363 = spirv.IAdd %362, %23 : i32
        %cst0_i32_169 = spirv.Constant 0 : i32
        %cst0_i32_170 = spirv.Constant 0 : i32
        %cst1_i32_171 = spirv.Constant 1 : i32
        %364 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_169, %363] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %365 = spirv.Load "StorageBuffer" %364 : f32
        %366 = spirv.IMul %1, %cst4_i32 : i32
        %367 = spirv.IAdd %366, %24 : i32
        %368 = spirv.IMul %367, %3 : i32
        %369 = spirv.IAdd %368, %22 : i32
        %cst0_i32_172 = spirv.Constant 0 : i32
        %cst0_i32_173 = spirv.Constant 0 : i32
        %cst1_i32_174 = spirv.Constant 1 : i32
        %370 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_172, %369] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %371 = spirv.Load "StorageBuffer" %370 : f32
        %372 = spirv.IMul %1, %cst4_i32 : i32
        %373 = spirv.IAdd %372, %25 : i32
        %374 = spirv.IMul %373, %3 : i32
        %375 = spirv.IAdd %374, %26 : i32
        %cst0_i32_175 = spirv.Constant 0 : i32
        %cst0_i32_176 = spirv.Constant 0 : i32
        %cst1_i32_177 = spirv.Constant 1 : i32
        %376 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_175, %375] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %377 = spirv.Load "StorageBuffer" %376 : f32
        %378 = spirv.FAdd %359, %365 : f32
        %379 = spirv.FAdd %378, %371 : f32
        %380 = spirv.FAdd %379, %377 : f32
        %381 = spirv.IMul %7, %cst10_i32 : i32
        %382 = spirv.IAdd %381, %13 : i32
        %383 = spirv.IMul %382, %9 : i32
        %384 = spirv.IAdd %383, %11 : i32
        %385 = spirv.FMul %380, %cst_f32 : f32
        %cst0_i32_178 = spirv.Constant 0 : i32
        %cst0_i32_179 = spirv.Constant 0 : i32
        %cst1_i32_180 = spirv.Constant 1 : i32
        %386 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_178, %384] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %386, %385 : f32
        %387 = spirv.IMul %1, %cst5_i32 : i32
        %388 = spirv.IAdd %387, %20 : i32
        %389 = spirv.IMul %388, %3 : i32
        %390 = spirv.IAdd %389, %22 : i32
        %cst0_i32_181 = spirv.Constant 0 : i32
        %cst0_i32_182 = spirv.Constant 0 : i32
        %cst1_i32_183 = spirv.Constant 1 : i32
        %391 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_181, %390] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %392 = spirv.Load "StorageBuffer" %391 : f32
        %393 = spirv.IMul %1, %cst5_i32 : i32
        %394 = spirv.IAdd %393, %20 : i32
        %395 = spirv.IMul %394, %3 : i32
        %396 = spirv.IAdd %395, %23 : i32
        %cst0_i32_184 = spirv.Constant 0 : i32
        %cst0_i32_185 = spirv.Constant 0 : i32
        %cst1_i32_186 = spirv.Constant 1 : i32
        %397 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_184, %396] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %398 = spirv.Load "StorageBuffer" %397 : f32
        %399 = spirv.IMul %1, %cst5_i32 : i32
        %400 = spirv.IAdd %399, %24 : i32
        %401 = spirv.IMul %400, %3 : i32
        %402 = spirv.IAdd %401, %22 : i32
        %cst0_i32_187 = spirv.Constant 0 : i32
        %cst0_i32_188 = spirv.Constant 0 : i32
        %cst1_i32_189 = spirv.Constant 1 : i32
        %403 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_187, %402] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %404 = spirv.Load "StorageBuffer" %403 : f32
        %405 = spirv.IMul %1, %cst5_i32 : i32
        %406 = spirv.IAdd %405, %25 : i32
        %407 = spirv.IMul %406, %3 : i32
        %408 = spirv.IAdd %407, %26 : i32
        %cst0_i32_190 = spirv.Constant 0 : i32
        %cst0_i32_191 = spirv.Constant 0 : i32
        %cst1_i32_192 = spirv.Constant 1 : i32
        %409 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_190, %408] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %410 = spirv.Load "StorageBuffer" %409 : f32
        %411 = spirv.FAdd %392, %398 : f32
        %412 = spirv.FAdd %411, %404 : f32
        %413 = spirv.FAdd %412, %410 : f32
        %414 = spirv.IMul %7, %cst11_i32 : i32
        %415 = spirv.IAdd %414, %13 : i32
        %416 = spirv.IMul %415, %9 : i32
        %417 = spirv.IAdd %416, %11 : i32
        %418 = spirv.FMul %413, %cst_f32 : f32
        %cst0_i32_193 = spirv.Constant 0 : i32
        %cst0_i32_194 = spirv.Constant 0 : i32
        %cst1_i32_195 = spirv.Constant 1 : i32
        %419 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_193, %417] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %419, %418 : f32
        %420 = spirv.IMul %1, %cst6_i32 : i32
        %421 = spirv.IAdd %420, %20 : i32
        %422 = spirv.IMul %421, %3 : i32
        %423 = spirv.IAdd %422, %22 : i32
        %cst0_i32_196 = spirv.Constant 0 : i32
        %cst0_i32_197 = spirv.Constant 0 : i32
        %cst1_i32_198 = spirv.Constant 1 : i32
        %424 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_196, %423] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %425 = spirv.Load "StorageBuffer" %424 : f32
        %426 = spirv.IMul %1, %cst6_i32 : i32
        %427 = spirv.IAdd %426, %20 : i32
        %428 = spirv.IMul %427, %3 : i32
        %429 = spirv.IAdd %428, %23 : i32
        %cst0_i32_199 = spirv.Constant 0 : i32
        %cst0_i32_200 = spirv.Constant 0 : i32
        %cst1_i32_201 = spirv.Constant 1 : i32
        %430 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_199, %429] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %431 = spirv.Load "StorageBuffer" %430 : f32
        %432 = spirv.IMul %1, %cst6_i32 : i32
        %433 = spirv.IAdd %432, %24 : i32
        %434 = spirv.IMul %433, %3 : i32
        %435 = spirv.IAdd %434, %22 : i32
        %cst0_i32_202 = spirv.Constant 0 : i32
        %cst0_i32_203 = spirv.Constant 0 : i32
        %cst1_i32_204 = spirv.Constant 1 : i32
        %436 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_202, %435] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %437 = spirv.Load "StorageBuffer" %436 : f32
        %438 = spirv.IMul %1, %cst6_i32 : i32
        %439 = spirv.IAdd %438, %25 : i32
        %440 = spirv.IMul %439, %3 : i32
        %441 = spirv.IAdd %440, %26 : i32
        %cst0_i32_205 = spirv.Constant 0 : i32
        %cst0_i32_206 = spirv.Constant 0 : i32
        %cst1_i32_207 = spirv.Constant 1 : i32
        %442 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_205, %441] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %443 = spirv.Load "StorageBuffer" %442 : f32
        %444 = spirv.FAdd %425, %431 : f32
        %445 = spirv.FAdd %444, %437 : f32
        %446 = spirv.FAdd %445, %443 : f32
        %447 = spirv.IMul %7, %cst12_i32 : i32
        %448 = spirv.IAdd %447, %13 : i32
        %449 = spirv.IMul %448, %9 : i32
        %450 = spirv.IAdd %449, %11 : i32
        %451 = spirv.FMul %446, %cst_f32 : f32
        %cst0_i32_208 = spirv.Constant 0 : i32
        %cst0_i32_209 = spirv.Constant 0 : i32
        %cst1_i32_210 = spirv.Constant 1 : i32
        %452 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_208, %450] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %452, %451 : f32
        %453 = spirv.IMul %1, %cst7_i32 : i32
        %454 = spirv.IAdd %453, %20 : i32
        %455 = spirv.IMul %454, %3 : i32
        %456 = spirv.IAdd %455, %22 : i32
        %cst0_i32_211 = spirv.Constant 0 : i32
        %cst0_i32_212 = spirv.Constant 0 : i32
        %cst1_i32_213 = spirv.Constant 1 : i32
        %457 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_211, %456] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %458 = spirv.Load "StorageBuffer" %457 : f32
        %459 = spirv.IMul %1, %cst7_i32 : i32
        %460 = spirv.IAdd %459, %20 : i32
        %461 = spirv.IMul %460, %3 : i32
        %462 = spirv.IAdd %461, %23 : i32
        %cst0_i32_214 = spirv.Constant 0 : i32
        %cst0_i32_215 = spirv.Constant 0 : i32
        %cst1_i32_216 = spirv.Constant 1 : i32
        %463 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_214, %462] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %464 = spirv.Load "StorageBuffer" %463 : f32
        %465 = spirv.IMul %1, %cst7_i32 : i32
        %466 = spirv.IAdd %465, %24 : i32
        %467 = spirv.IMul %466, %3 : i32
        %468 = spirv.IAdd %467, %22 : i32
        %cst0_i32_217 = spirv.Constant 0 : i32
        %cst0_i32_218 = spirv.Constant 0 : i32
        %cst1_i32_219 = spirv.Constant 1 : i32
        %469 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_217, %468] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %470 = spirv.Load "StorageBuffer" %469 : f32
        %471 = spirv.IMul %1, %cst7_i32 : i32
        %472 = spirv.IAdd %471, %25 : i32
        %473 = spirv.IMul %472, %3 : i32
        %474 = spirv.IAdd %473, %26 : i32
        %cst0_i32_220 = spirv.Constant 0 : i32
        %cst0_i32_221 = spirv.Constant 0 : i32
        %cst1_i32_222 = spirv.Constant 1 : i32
        %475 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_220, %474] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %476 = spirv.Load "StorageBuffer" %475 : f32
        %477 = spirv.FAdd %458, %464 : f32
        %478 = spirv.FAdd %477, %470 : f32
        %479 = spirv.FAdd %478, %476 : f32
        %480 = spirv.IMul %7, %cst13_i32 : i32
        %481 = spirv.IAdd %480, %13 : i32
        %482 = spirv.IMul %481, %9 : i32
        %483 = spirv.IAdd %482, %11 : i32
        %484 = spirv.FMul %479, %cst_f32 : f32
        %cst0_i32_223 = spirv.Constant 0 : i32
        %cst0_i32_224 = spirv.Constant 0 : i32
        %cst1_i32_225 = spirv.Constant 1 : i32
        %485 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_223, %483] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %485, %484 : f32
        %486 = spirv.IMul %1, %cst6_i32 : i32
        %487 = spirv.IAdd %486, %20 : i32
        %488 = spirv.IMul %487, %3 : i32
        %489 = spirv.IAdd %488, %22 : i32
        %cst0_i32_226 = spirv.Constant 0 : i32
        %cst0_i32_227 = spirv.Constant 0 : i32
        %cst1_i32_228 = spirv.Constant 1 : i32
        %490 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_226, %489] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %491 = spirv.Load "StorageBuffer" %490 : f16
        %492 = spirv.FConvert %491 : f16 to f32
        %493 = spirv.IMul %1, %cst6_i32 : i32
        %494 = spirv.IAdd %493, %20 : i32
        %495 = spirv.IMul %494, %3 : i32
        %496 = spirv.IAdd %495, %23 : i32
        %cst0_i32_229 = spirv.Constant 0 : i32
        %cst0_i32_230 = spirv.Constant 0 : i32
        %cst1_i32_231 = spirv.Constant 1 : i32
        %497 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_229, %496] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %498 = spirv.Load "StorageBuffer" %497 : f16
        %499 = spirv.FConvert %498 : f16 to f32
        %500 = spirv.IMul %1, %cst6_i32 : i32
        %501 = spirv.IAdd %500, %24 : i32
        %502 = spirv.IMul %501, %3 : i32
        %503 = spirv.IAdd %502, %22 : i32
        %cst0_i32_232 = spirv.Constant 0 : i32
        %cst0_i32_233 = spirv.Constant 0 : i32
        %cst1_i32_234 = spirv.Constant 1 : i32
        %504 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_232, %503] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %505 = spirv.Load "StorageBuffer" %504 : f16
        %506 = spirv.FConvert %505 : f16 to f32
        %507 = spirv.IMul %1, %cst6_i32 : i32
        %508 = spirv.IAdd %507, %25 : i32
        %509 = spirv.IMul %508, %3 : i32
        %510 = spirv.IAdd %509, %26 : i32
        %cst0_i32_235 = spirv.Constant 0 : i32
        %cst0_i32_236 = spirv.Constant 0 : i32
        %cst1_i32_237 = spirv.Constant 1 : i32
        %511 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_235, %510] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %512 = spirv.Load "StorageBuffer" %511 : f16
        %513 = spirv.FConvert %512 : f16 to f32
        %514 = spirv.FAdd %492, %499 : f32
        %515 = spirv.FAdd %514, %506 : f32
        %516 = spirv.FAdd %515, %513 : f32
        %517 = spirv.IMul %7, %cst14_i32 : i32
        %518 = spirv.IAdd %517, %13 : i32
        %519 = spirv.IMul %518, %9 : i32
        %520 = spirv.IAdd %519, %11 : i32
        %521 = spirv.FMul %516, %cst_f32 : f32
        %cst0_i32_238 = spirv.Constant 0 : i32
        %cst0_i32_239 = spirv.Constant 0 : i32
        %cst1_i32_240 = spirv.Constant 1 : i32
        %522 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_238, %520] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %522, %521 : f32
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__GlobalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 16, 16, 1
  }
  gpu.module @rife {
    gpu.func @main(%arg0: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg2: memref<?xf32, #spirv.storage_class<StorageBuffer>>, %arg3: memref<5xi32, #spirv.storage_class<PushConstant>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16, 16, 1]>} {
      %c14 = arith.constant 14 : index
      %c13 = arith.constant 13 : index
      %c12 = arith.constant 12 : index
      %c11 = arith.constant 11 : index
      %c10 = arith.constant 10 : index
      %c9 = arith.constant 9 : index
      %c8 = arith.constant 8 : index
      %c7 = arith.constant 7 : index
      %c6 = arith.constant 6 : index
      %c5 = arith.constant 5 : index
      %cst = arith.constant 2.500000e-01 : f32
      %c4 = arith.constant 4 : index
      %c3 = arith.constant 3 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %0 = memref.load %arg3[%c0] : memref<5xi32, #spirv.storage_class<PushConstant>>
      %1 = arith.index_castui %0 : i32 to index
      %2 = memref.load %arg3[%c1] : memref<5xi32, #spirv.storage_class<PushConstant>>
      %3 = arith.index_castui %2 : i32 to index
      %4 = memref.load %arg3[%c2] : memref<5xi32, #spirv.storage_class<PushConstant>>
      %5 = arith.index_castui %4 : i32 to index
      %6 = memref.load %arg3[%c3] : memref<5xi32, #spirv.storage_class<PushConstant>>
      %7 = arith.index_castui %6 : i32 to index
      %8 = memref.load %arg3[%c4] : memref<5xi32, #spirv.storage_class<PushConstant>>
      %9 = arith.index_castui %8 : i32 to index
      %global_id_x = gpu.global_id x
      %global_id_y = gpu.global_id y
      %10 = arith.cmpi ult, %global_id_x, %9 : index
      %11 = arith.cmpi ult, %global_id_y, %7 : index
      %12 = arith.andi %10, %11 : i1
      scf.if %12 {
        %13 = arith.divui %5, %c2 : index
        %14 = arith.subi %13, %c1 : index
        %15 = arith.muli %5, %global_id_y : index
        %16 = arith.addi %15, %14 : index
        %17 = arith.muli %5, %global_id_x : index
        %18 = arith.addi %17, %14 : index
        %19 = arith.addi %18, %c1 : index
        %20 = arith.addi %16, %c1 : index
        %21 = arith.addi %16, %c1 : index
        %22 = arith.addi %18, %c1 : index
        %23 = arith.muli %16, %3 : index
        %24 = arith.addi %23, %18 : index
        %25 = memref.load %arg0[%24] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %26 = arith.extf %25 : f16 to f32
        %27 = arith.muli %16, %3 : index
        %28 = arith.addi %27, %19 : index
        %29 = memref.load %arg0[%28] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %30 = arith.extf %29 : f16 to f32
        %31 = arith.muli %20, %3 : index
        %32 = arith.addi %31, %18 : index
        %33 = memref.load %arg0[%32] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %34 = arith.extf %33 : f16 to f32
        %35 = arith.muli %21, %3 : index
        %36 = arith.addi %35, %22 : index
        %37 = memref.load %arg0[%36] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %38 = arith.extf %37 : f16 to f32
        %39 = arith.addf %26, %30 : f32
        %40 = arith.addf %39, %34 : f32
        %41 = arith.addf %40, %38 : f32
        %42 = arith.muli %global_id_y, %9 : index
        %43 = arith.addi %42, %global_id_x : index
        %44 = arith.mulf %41, %cst : f32
        memref.store %44, %arg2[%43] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %45 = arith.addi %1, %16 : index
        %46 = arith.muli %45, %3 : index
        %47 = arith.addi %46, %18 : index
        %48 = memref.load %arg0[%47] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %49 = arith.extf %48 : f16 to f32
        %50 = arith.addi %1, %16 : index
        %51 = arith.muli %50, %3 : index
        %52 = arith.addi %51, %19 : index
        %53 = memref.load %arg0[%52] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %54 = arith.extf %53 : f16 to f32
        %55 = arith.addi %1, %20 : index
        %56 = arith.muli %55, %3 : index
        %57 = arith.addi %56, %18 : index
        %58 = memref.load %arg0[%57] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %59 = arith.extf %58 : f16 to f32
        %60 = arith.addi %1, %21 : index
        %61 = arith.muli %60, %3 : index
        %62 = arith.addi %61, %22 : index
        %63 = memref.load %arg0[%62] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %64 = arith.extf %63 : f16 to f32
        %65 = arith.addf %49, %54 : f32
        %66 = arith.addf %65, %59 : f32
        %67 = arith.addf %66, %64 : f32
        %68 = arith.addi %7, %global_id_y : index
        %69 = arith.muli %68, %9 : index
        %70 = arith.addi %69, %global_id_x : index
        %71 = arith.mulf %67, %cst : f32
        memref.store %71, %arg2[%70] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %72 = arith.muli %1, %c2 : index
        %73 = arith.addi %72, %16 : index
        %74 = arith.muli %73, %3 : index
        %75 = arith.addi %74, %18 : index
        %76 = memref.load %arg0[%75] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %77 = arith.extf %76 : f16 to f32
        %78 = arith.muli %1, %c2 : index
        %79 = arith.addi %78, %16 : index
        %80 = arith.muli %79, %3 : index
        %81 = arith.addi %80, %19 : index
        %82 = memref.load %arg0[%81] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %83 = arith.extf %82 : f16 to f32
        %84 = arith.muli %1, %c2 : index
        %85 = arith.addi %84, %20 : index
        %86 = arith.muli %85, %3 : index
        %87 = arith.addi %86, %18 : index
        %88 = memref.load %arg0[%87] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %89 = arith.extf %88 : f16 to f32
        %90 = arith.muli %1, %c2 : index
        %91 = arith.addi %90, %21 : index
        %92 = arith.muli %91, %3 : index
        %93 = arith.addi %92, %22 : index
        %94 = memref.load %arg0[%93] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %95 = arith.extf %94 : f16 to f32
        %96 = arith.addf %77, %83 : f32
        %97 = arith.addf %96, %89 : f32
        %98 = arith.addf %97, %95 : f32
        %99 = arith.muli %7, %c2 : index
        %100 = arith.addi %99, %global_id_y : index
        %101 = arith.muli %100, %9 : index
        %102 = arith.addi %101, %global_id_x : index
        %103 = arith.mulf %98, %cst : f32
        memref.store %103, %arg2[%102] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %104 = arith.muli %1, %c3 : index
        %105 = arith.addi %104, %16 : index
        %106 = arith.muli %105, %3 : index
        %107 = arith.addi %106, %18 : index
        %108 = memref.load %arg0[%107] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %109 = arith.extf %108 : f16 to f32
        %110 = arith.muli %1, %c3 : index
        %111 = arith.addi %110, %16 : index
        %112 = arith.muli %111, %3 : index
        %113 = arith.addi %112, %19 : index
        %114 = memref.load %arg0[%113] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %115 = arith.extf %114 : f16 to f32
        %116 = arith.muli %1, %c3 : index
        %117 = arith.addi %116, %20 : index
        %118 = arith.muli %117, %3 : index
        %119 = arith.addi %118, %18 : index
        %120 = memref.load %arg0[%119] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %121 = arith.extf %120 : f16 to f32
        %122 = arith.muli %1, %c3 : index
        %123 = arith.addi %122, %21 : index
        %124 = arith.muli %123, %3 : index
        %125 = arith.addi %124, %22 : index
        %126 = memref.load %arg0[%125] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %127 = arith.extf %126 : f16 to f32
        %128 = arith.addf %109, %115 : f32
        %129 = arith.addf %128, %121 : f32
        %130 = arith.addf %129, %127 : f32
        %131 = arith.muli %7, %c3 : index
        %132 = arith.addi %131, %global_id_y : index
        %133 = arith.muli %132, %9 : index
        %134 = arith.addi %133, %global_id_x : index
        %135 = arith.mulf %130, %cst : f32
        memref.store %135, %arg2[%134] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %136 = arith.muli %1, %c4 : index
        %137 = arith.addi %136, %16 : index
        %138 = arith.muli %137, %3 : index
        %139 = arith.addi %138, %18 : index
        %140 = memref.load %arg0[%139] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %141 = arith.extf %140 : f16 to f32
        %142 = arith.muli %1, %c4 : index
        %143 = arith.addi %142, %16 : index
        %144 = arith.muli %143, %3 : index
        %145 = arith.addi %144, %19 : index
        %146 = memref.load %arg0[%145] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %147 = arith.extf %146 : f16 to f32
        %148 = arith.muli %1, %c4 : index
        %149 = arith.addi %148, %20 : index
        %150 = arith.muli %149, %3 : index
        %151 = arith.addi %150, %18 : index
        %152 = memref.load %arg0[%151] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %153 = arith.extf %152 : f16 to f32
        %154 = arith.muli %1, %c4 : index
        %155 = arith.addi %154, %21 : index
        %156 = arith.muli %155, %3 : index
        %157 = arith.addi %156, %22 : index
        %158 = memref.load %arg0[%157] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %159 = arith.extf %158 : f16 to f32
        %160 = arith.addf %141, %147 : f32
        %161 = arith.addf %160, %153 : f32
        %162 = arith.addf %161, %159 : f32
        %163 = arith.muli %7, %c4 : index
        %164 = arith.addi %163, %global_id_y : index
        %165 = arith.muli %164, %9 : index
        %166 = arith.addi %165, %global_id_x : index
        %167 = arith.mulf %162, %cst : f32
        memref.store %167, %arg2[%166] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %168 = arith.muli %1, %c5 : index
        %169 = arith.addi %168, %16 : index
        %170 = arith.muli %169, %3 : index
        %171 = arith.addi %170, %18 : index
        %172 = memref.load %arg0[%171] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %173 = arith.extf %172 : f16 to f32
        %174 = arith.muli %1, %c5 : index
        %175 = arith.addi %174, %16 : index
        %176 = arith.muli %175, %3 : index
        %177 = arith.addi %176, %19 : index
        %178 = memref.load %arg0[%177] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %179 = arith.extf %178 : f16 to f32
        %180 = arith.muli %1, %c5 : index
        %181 = arith.addi %180, %20 : index
        %182 = arith.muli %181, %3 : index
        %183 = arith.addi %182, %18 : index
        %184 = memref.load %arg0[%183] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %185 = arith.extf %184 : f16 to f32
        %186 = arith.muli %1, %c5 : index
        %187 = arith.addi %186, %21 : index
        %188 = arith.muli %187, %3 : index
        %189 = arith.addi %188, %22 : index
        %190 = memref.load %arg0[%189] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %191 = arith.extf %190 : f16 to f32
        %192 = arith.addf %173, %179 : f32
        %193 = arith.addf %192, %185 : f32
        %194 = arith.addf %193, %191 : f32
        %195 = arith.muli %7, %c5 : index
        %196 = arith.addi %195, %global_id_y : index
        %197 = arith.muli %196, %9 : index
        %198 = arith.addi %197, %global_id_x : index
        %199 = arith.mulf %194, %cst : f32
        memref.store %199, %arg2[%198] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %200 = arith.muli %16, %3 : index
        %201 = arith.addi %200, %18 : index
        %202 = memref.load %arg1[%201] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %203 = arith.muli %16, %3 : index
        %204 = arith.addi %203, %19 : index
        %205 = memref.load %arg1[%204] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %206 = arith.muli %20, %3 : index
        %207 = arith.addi %206, %18 : index
        %208 = memref.load %arg1[%207] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %209 = arith.muli %21, %3 : index
        %210 = arith.addi %209, %22 : index
        %211 = memref.load %arg1[%210] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %212 = arith.addf %202, %205 : f32
        %213 = arith.addf %212, %208 : f32
        %214 = arith.addf %213, %211 : f32
        %215 = arith.muli %7, %c6 : index
        %216 = arith.addi %215, %global_id_y : index
        %217 = arith.muli %216, %9 : index
        %218 = arith.addi %217, %global_id_x : index
        %219 = arith.mulf %214, %cst : f32
        memref.store %219, %arg2[%218] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %220 = arith.addi %1, %16 : index
        %221 = arith.muli %220, %3 : index
        %222 = arith.addi %221, %18 : index
        %223 = memref.load %arg1[%222] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %224 = arith.addi %1, %16 : index
        %225 = arith.muli %224, %3 : index
        %226 = arith.addi %225, %19 : index
        %227 = memref.load %arg1[%226] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %228 = arith.addi %1, %20 : index
        %229 = arith.muli %228, %3 : index
        %230 = arith.addi %229, %18 : index
        %231 = memref.load %arg1[%230] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %232 = arith.addi %1, %21 : index
        %233 = arith.muli %232, %3 : index
        %234 = arith.addi %233, %22 : index
        %235 = memref.load %arg1[%234] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %236 = arith.addf %223, %227 : f32
        %237 = arith.addf %236, %231 : f32
        %238 = arith.addf %237, %235 : f32
        %239 = arith.muli %7, %c7 : index
        %240 = arith.addi %239, %global_id_y : index
        %241 = arith.muli %240, %9 : index
        %242 = arith.addi %241, %global_id_x : index
        %243 = arith.mulf %238, %cst : f32
        memref.store %243, %arg2[%242] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %244 = arith.muli %1, %c2 : index
        %245 = arith.addi %244, %16 : index
        %246 = arith.muli %245, %3 : index
        %247 = arith.addi %246, %18 : index
        %248 = memref.load %arg1[%247] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %249 = arith.muli %1, %c2 : index
        %250 = arith.addi %249, %16 : index
        %251 = arith.muli %250, %3 : index
        %252 = arith.addi %251, %19 : index
        %253 = memref.load %arg1[%252] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %254 = arith.muli %1, %c2 : index
        %255 = arith.addi %254, %20 : index
        %256 = arith.muli %255, %3 : index
        %257 = arith.addi %256, %18 : index
        %258 = memref.load %arg1[%257] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %259 = arith.muli %1, %c2 : index
        %260 = arith.addi %259, %21 : index
        %261 = arith.muli %260, %3 : index
        %262 = arith.addi %261, %22 : index
        %263 = memref.load %arg1[%262] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %264 = arith.addf %248, %253 : f32
        %265 = arith.addf %264, %258 : f32
        %266 = arith.addf %265, %263 : f32
        %267 = arith.muli %7, %c8 : index
        %268 = arith.addi %267, %global_id_y : index
        %269 = arith.muli %268, %9 : index
        %270 = arith.addi %269, %global_id_x : index
        %271 = arith.mulf %266, %cst : f32
        memref.store %271, %arg2[%270] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %272 = arith.muli %1, %c3 : index
        %273 = arith.addi %272, %16 : index
        %274 = arith.muli %273, %3 : index
        %275 = arith.addi %274, %18 : index
        %276 = memref.load %arg1[%275] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %277 = arith.muli %1, %c3 : index
        %278 = arith.addi %277, %16 : index
        %279 = arith.muli %278, %3 : index
        %280 = arith.addi %279, %19 : index
        %281 = memref.load %arg1[%280] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %282 = arith.muli %1, %c3 : index
        %283 = arith.addi %282, %20 : index
        %284 = arith.muli %283, %3 : index
        %285 = arith.addi %284, %18 : index
        %286 = memref.load %arg1[%285] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %287 = arith.muli %1, %c3 : index
        %288 = arith.addi %287, %21 : index
        %289 = arith.muli %288, %3 : index
        %290 = arith.addi %289, %22 : index
        %291 = memref.load %arg1[%290] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %292 = arith.addf %276, %281 : f32
        %293 = arith.addf %292, %286 : f32
        %294 = arith.addf %293, %291 : f32
        %295 = arith.muli %7, %c9 : index
        %296 = arith.addi %295, %global_id_y : index
        %297 = arith.muli %296, %9 : index
        %298 = arith.addi %297, %global_id_x : index
        %299 = arith.mulf %294, %cst : f32
        memref.store %299, %arg2[%298] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %300 = arith.muli %1, %c4 : index
        %301 = arith.addi %300, %16 : index
        %302 = arith.muli %301, %3 : index
        %303 = arith.addi %302, %18 : index
        %304 = memref.load %arg1[%303] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %305 = arith.muli %1, %c4 : index
        %306 = arith.addi %305, %16 : index
        %307 = arith.muli %306, %3 : index
        %308 = arith.addi %307, %19 : index
        %309 = memref.load %arg1[%308] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %310 = arith.muli %1, %c4 : index
        %311 = arith.addi %310, %20 : index
        %312 = arith.muli %311, %3 : index
        %313 = arith.addi %312, %18 : index
        %314 = memref.load %arg1[%313] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %315 = arith.muli %1, %c4 : index
        %316 = arith.addi %315, %21 : index
        %317 = arith.muli %316, %3 : index
        %318 = arith.addi %317, %22 : index
        %319 = memref.load %arg1[%318] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %320 = arith.addf %304, %309 : f32
        %321 = arith.addf %320, %314 : f32
        %322 = arith.addf %321, %319 : f32
        %323 = arith.muli %7, %c10 : index
        %324 = arith.addi %323, %global_id_y : index
        %325 = arith.muli %324, %9 : index
        %326 = arith.addi %325, %global_id_x : index
        %327 = arith.mulf %322, %cst : f32
        memref.store %327, %arg2[%326] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %328 = arith.muli %1, %c5 : index
        %329 = arith.addi %328, %16 : index
        %330 = arith.muli %329, %3 : index
        %331 = arith.addi %330, %18 : index
        %332 = memref.load %arg1[%331] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %333 = arith.muli %1, %c5 : index
        %334 = arith.addi %333, %16 : index
        %335 = arith.muli %334, %3 : index
        %336 = arith.addi %335, %19 : index
        %337 = memref.load %arg1[%336] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %338 = arith.muli %1, %c5 : index
        %339 = arith.addi %338, %20 : index
        %340 = arith.muli %339, %3 : index
        %341 = arith.addi %340, %18 : index
        %342 = memref.load %arg1[%341] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %343 = arith.muli %1, %c5 : index
        %344 = arith.addi %343, %21 : index
        %345 = arith.muli %344, %3 : index
        %346 = arith.addi %345, %22 : index
        %347 = memref.load %arg1[%346] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %348 = arith.addf %332, %337 : f32
        %349 = arith.addf %348, %342 : f32
        %350 = arith.addf %349, %347 : f32
        %351 = arith.muli %7, %c11 : index
        %352 = arith.addi %351, %global_id_y : index
        %353 = arith.muli %352, %9 : index
        %354 = arith.addi %353, %global_id_x : index
        %355 = arith.mulf %350, %cst : f32
        memref.store %355, %arg2[%354] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %356 = arith.muli %1, %c6 : index
        %357 = arith.addi %356, %16 : index
        %358 = arith.muli %357, %3 : index
        %359 = arith.addi %358, %18 : index
        %360 = memref.load %arg1[%359] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %361 = arith.muli %1, %c6 : index
        %362 = arith.addi %361, %16 : index
        %363 = arith.muli %362, %3 : index
        %364 = arith.addi %363, %19 : index
        %365 = memref.load %arg1[%364] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %366 = arith.muli %1, %c6 : index
        %367 = arith.addi %366, %20 : index
        %368 = arith.muli %367, %3 : index
        %369 = arith.addi %368, %18 : index
        %370 = memref.load %arg1[%369] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %371 = arith.muli %1, %c6 : index
        %372 = arith.addi %371, %21 : index
        %373 = arith.muli %372, %3 : index
        %374 = arith.addi %373, %22 : index
        %375 = memref.load %arg1[%374] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %376 = arith.addf %360, %365 : f32
        %377 = arith.addf %376, %370 : f32
        %378 = arith.addf %377, %375 : f32
        %379 = arith.muli %7, %c12 : index
        %380 = arith.addi %379, %global_id_y : index
        %381 = arith.muli %380, %9 : index
        %382 = arith.addi %381, %global_id_x : index
        %383 = arith.mulf %378, %cst : f32
        memref.store %383, %arg2[%382] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %384 = arith.muli %1, %c7 : index
        %385 = arith.addi %384, %16 : index
        %386 = arith.muli %385, %3 : index
        %387 = arith.addi %386, %18 : index
        %388 = memref.load %arg1[%387] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %389 = arith.muli %1, %c7 : index
        %390 = arith.addi %389, %16 : index
        %391 = arith.muli %390, %3 : index
        %392 = arith.addi %391, %19 : index
        %393 = memref.load %arg1[%392] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %394 = arith.muli %1, %c7 : index
        %395 = arith.addi %394, %20 : index
        %396 = arith.muli %395, %3 : index
        %397 = arith.addi %396, %18 : index
        %398 = memref.load %arg1[%397] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %399 = arith.muli %1, %c7 : index
        %400 = arith.addi %399, %21 : index
        %401 = arith.muli %400, %3 : index
        %402 = arith.addi %401, %22 : index
        %403 = memref.load %arg1[%402] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %404 = arith.addf %388, %393 : f32
        %405 = arith.addf %404, %398 : f32
        %406 = arith.addf %405, %403 : f32
        %407 = arith.muli %7, %c13 : index
        %408 = arith.addi %407, %global_id_y : index
        %409 = arith.muli %408, %9 : index
        %410 = arith.addi %409, %global_id_x : index
        %411 = arith.mulf %406, %cst : f32
        memref.store %411, %arg2[%410] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
        %412 = arith.muli %1, %c6 : index
        %413 = arith.addi %412, %16 : index
        %414 = arith.muli %413, %3 : index
        %415 = arith.addi %414, %18 : index
        %416 = memref.load %arg0[%415] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %417 = arith.extf %416 : f16 to f32
        %418 = arith.muli %1, %c6 : index
        %419 = arith.addi %418, %16 : index
        %420 = arith.muli %419, %3 : index
        %421 = arith.addi %420, %19 : index
        %422 = memref.load %arg0[%421] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %423 = arith.extf %422 : f16 to f32
        %424 = arith.muli %1, %c6 : index
        %425 = arith.addi %424, %20 : index
        %426 = arith.muli %425, %3 : index
        %427 = arith.addi %426, %18 : index
        %428 = memref.load %arg0[%427] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %429 = arith.extf %428 : f16 to f32
        %430 = arith.muli %1, %c6 : index
        %431 = arith.addi %430, %21 : index
        %432 = arith.muli %431, %3 : index
        %433 = arith.addi %432, %22 : index
        %434 = memref.load %arg0[%433] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %435 = arith.extf %434 : f16 to f32
        %436 = arith.addf %417, %423 : f32
        %437 = arith.addf %436, %429 : f32
        %438 = arith.addf %437, %435 : f32
        %439 = arith.muli %7, %c14 : index
        %440 = arith.addi %439, %global_id_y : index
        %441 = arith.muli %440, %9 : index
        %442 = arith.addi %441, %global_id_x : index
        %443 = arith.mulf %438, %cst : f32
        memref.store %443, %arg2[%442] : memref<?xf32, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

