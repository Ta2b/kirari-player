module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__rife Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__NumWorkgroups__ built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @main_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @main_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>
      %cst_f32 = spirv.Constant 6.550400e+04 : f32
      %cst_f32_0 = spirv.Constant -6.550400e+04 : f32
      %cst19_i32 = spirv.Constant 19 : i32
      %cst18_i32 = spirv.Constant 18 : i32
      %cst17_i32 = spirv.Constant 17 : i32
      %cst16_i32 = spirv.Constant 16 : i32
      %cst27_i32 = spirv.Constant 27 : i32
      %cst23_i32 = spirv.Constant 23 : i32
      %cst26_i32 = spirv.Constant 26 : i32
      %cst22_i32 = spirv.Constant 22 : i32
      %cst25_i32 = spirv.Constant 25 : i32
      %cst21_i32 = spirv.Constant 21 : i32
      %cst24_i32 = spirv.Constant 24 : i32
      %cst20_i32 = spirv.Constant 20 : i32
      %cst256_i32 = spirv.Constant 256 : i32
      %cst15_i32 = spirv.Constant 15 : i32
      %cst14_i32 = spirv.Constant 14 : i32
      %cst13_i32 = spirv.Constant 13 : i32
      %cst12_i32 = spirv.Constant 12 : i32
      %cst11_i32 = spirv.Constant 11 : i32
      %cst10_i32 = spirv.Constant 10 : i32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst7_i32 = spirv.Constant 7 : i32
      %cst5_i32 = spirv.Constant 5 : i32
      %cst4_i32 = spirv.Constant 4 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst0_i32_1 = spirv.Constant 0 : i32
      %cst0_i32_2 = spirv.Constant 0 : i32
      %cst1_i32_3 = spirv.Constant 1 : i32
      %0 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_1, %cst1_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %1 = spirv.Load "PushConstant" %0 : i32
      %cst0_i32_4 = spirv.Constant 0 : i32
      %cst0_i32_5 = spirv.Constant 0 : i32
      %cst1_i32_6 = spirv.Constant 1 : i32
      %2 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_4, %cst2_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %3 = spirv.Load "PushConstant" %2 : i32
      %cst0_i32_7 = spirv.Constant 0 : i32
      %cst0_i32_8 = spirv.Constant 0 : i32
      %cst1_i32_9 = spirv.Constant 1 : i32
      %4 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_7, %cst3_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %5 = spirv.Load "PushConstant" %4 : i32
      %cst0_i32_10 = spirv.Constant 0 : i32
      %cst0_i32_11 = spirv.Constant 0 : i32
      %cst1_i32_12 = spirv.Constant 1 : i32
      %6 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_10, %cst4_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %7 = spirv.Load "PushConstant" %6 : i32
      %cst0_i32_13 = spirv.Constant 0 : i32
      %cst0_i32_14 = spirv.Constant 0 : i32
      %cst1_i32_15 = spirv.Constant 1 : i32
      %8 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_13, %cst5_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %9 = spirv.Load "PushConstant" %8 : i32
      %cst0_i32_16 = spirv.Constant 0 : i32
      %cst0_i32_17 = spirv.Constant 0 : i32
      %cst1_i32_18 = spirv.Constant 1 : i32
      %10 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_16, %cst7_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %11 = spirv.Load "PushConstant" %10 : i32
      %cst0_i32_19 = spirv.Constant 0 : i32
      %cst0_i32_20 = spirv.Constant 0 : i32
      %cst1_i32_21 = spirv.Constant 1 : i32
      %12 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_19, %cst8_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %13 = spirv.Load "PushConstant" %12 : i32
      %cst0_i32_22 = spirv.Constant 0 : i32
      %cst0_i32_23 = spirv.Constant 0 : i32
      %cst1_i32_24 = spirv.Constant 1 : i32
      %14 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_22, %cst9_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %15 = spirv.Load "PushConstant" %14 : i32
      %cst0_i32_25 = spirv.Constant 0 : i32
      %cst0_i32_26 = spirv.Constant 0 : i32
      %cst1_i32_27 = spirv.Constant 1 : i32
      %16 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_25, %cst10_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %17 = spirv.Load "PushConstant" %16 : i32
      %cst0_i32_28 = spirv.Constant 0 : i32
      %cst0_i32_29 = spirv.Constant 0 : i32
      %cst1_i32_30 = spirv.Constant 1 : i32
      %18 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_28, %cst11_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %19 = spirv.Load "PushConstant" %18 : i32
      %cst0_i32_31 = spirv.Constant 0 : i32
      %cst0_i32_32 = spirv.Constant 0 : i32
      %cst1_i32_33 = spirv.Constant 1 : i32
      %20 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_31, %cst12_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %21 = spirv.Load "PushConstant" %20 : i32
      %cst0_i32_34 = spirv.Constant 0 : i32
      %cst0_i32_35 = spirv.Constant 0 : i32
      %cst1_i32_36 = spirv.Constant 1 : i32
      %22 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_34, %cst13_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %23 = spirv.Load "PushConstant" %22 : i32
      %cst0_i32_37 = spirv.Constant 0 : i32
      %cst0_i32_38 = spirv.Constant 0 : i32
      %cst1_i32_39 = spirv.Constant 1 : i32
      %24 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_37, %cst14_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %25 = spirv.Load "PushConstant" %24 : i32
      %cst0_i32_40 = spirv.Constant 0 : i32
      %cst0_i32_41 = spirv.Constant 0 : i32
      %cst1_i32_42 = spirv.Constant 1 : i32
      %26 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_40, %cst15_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
      %27 = spirv.Load "PushConstant" %26 : i32
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %28 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %29 = spirv.CompositeExtract %28[0 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr_43 = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %30 = spirv.Load "Input" %__builtin__WorkgroupId___addr_43 : vector<3xi32>
      %31 = spirv.CompositeExtract %30[1 : i32] : vector<3xi32>
      %__builtin__NumWorkgroups___addr = spirv.mlir.addressof @__builtin__NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>
      %32 = spirv.Load "Input" %__builtin__NumWorkgroups___addr : vector<3xi32>
      %33 = spirv.CompositeExtract %32[0 : i32] : vector<3xi32>
      %__builtin__LocalInvocationId___addr = spirv.mlir.addressof @__builtin__LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %34 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %35 = spirv.CompositeExtract %34[0 : i32] : vector<3xi32>
      %36 = spirv.IMul %31, %33 : i32
      %37 = spirv.IAdd %36, %29 : i32
      %38 = spirv.IMul %37, %cst256_i32 : i32
      %39 = spirv.IAdd %38, %35 : i32
      %40 = spirv.IMul %21, %23 : i32
      %41 = spirv.IMul %40, %25 : i32
      %42 = spirv.IMul %41, %27 : i32
      %43 = spirv.ULessThan %39, %42 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %43, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %44 = spirv.IMul %27, %25 : i32
        %45 = spirv.UDiv %39, %44 : i32
        %46 = spirv.UDiv %39, %23 : i32
        %47 = spirv.UDiv %45, %23 : i32
        %48 = spirv.UMod %45, %23 : i32
        %49 = spirv.UDiv %39, %27 : i32
        %50 = spirv.UMod %49, %25 : i32
        %51 = spirv.UMod %39, %27 : i32
        %52 = spirv.UDiv %46, %44 : i32
        %53 = spirv.UMod %39, %23 : i32
        %54 = spirv.UDiv %46, %27 : i32
        %55 = spirv.UMod %54, %25 : i32
        %56 = spirv.UMod %46, %27 : i32
        %57 = spirv.IEqual %17, %cst0_i32 : i32
        %58 = spirv.Select %57, %47, %52 : i1, i32
        %59 = spirv.Select %57, %48, %53 : i1, i32
        %60 = spirv.Select %57, %50, %55 : i1, i32
        %61 = spirv.Select %57, %51, %56 : i1, i32
        %cst0_i32_44 = spirv.Constant 0 : i32
        %cst0_i32_45 = spirv.Constant 0 : i32
        %cst1_i32_46 = spirv.Constant 1 : i32
        %62 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_44, %cst20_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %63 = spirv.Load "PushConstant" %62 : i32
        %cst0_i32_47 = spirv.Constant 0 : i32
        %cst0_i32_48 = spirv.Constant 0 : i32
        %cst1_i32_49 = spirv.Constant 1 : i32
        %64 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_47, %cst24_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %65 = spirv.Load "PushConstant" %64 : i32
        %66 = spirv.IMul %58, %65 : i32
        %67 = spirv.IAdd %63, %66 : i32
        %cst0_i32_50 = spirv.Constant 0 : i32
        %cst0_i32_51 = spirv.Constant 0 : i32
        %cst1_i32_52 = spirv.Constant 1 : i32
        %68 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_50, %cst21_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %69 = spirv.Load "PushConstant" %68 : i32
        %cst0_i32_53 = spirv.Constant 0 : i32
        %cst0_i32_54 = spirv.Constant 0 : i32
        %cst1_i32_55 = spirv.Constant 1 : i32
        %70 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_53, %cst25_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %71 = spirv.Load "PushConstant" %70 : i32
        %72 = spirv.IMul %59, %71 : i32
        %73 = spirv.IAdd %69, %72 : i32
        %cst0_i32_56 = spirv.Constant 0 : i32
        %cst0_i32_57 = spirv.Constant 0 : i32
        %cst1_i32_58 = spirv.Constant 1 : i32
        %74 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_56, %cst22_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %75 = spirv.Load "PushConstant" %74 : i32
        %cst0_i32_59 = spirv.Constant 0 : i32
        %cst0_i32_60 = spirv.Constant 0 : i32
        %cst1_i32_61 = spirv.Constant 1 : i32
        %76 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_59, %cst26_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %77 = spirv.Load "PushConstant" %76 : i32
        %78 = spirv.IMul %60, %77 : i32
        %79 = spirv.IAdd %75, %78 : i32
        %cst0_i32_62 = spirv.Constant 0 : i32
        %cst0_i32_63 = spirv.Constant 0 : i32
        %cst1_i32_64 = spirv.Constant 1 : i32
        %80 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_62, %cst23_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %81 = spirv.Load "PushConstant" %80 : i32
        %cst0_i32_65 = spirv.Constant 0 : i32
        %cst0_i32_66 = spirv.Constant 0 : i32
        %cst1_i32_67 = spirv.Constant 1 : i32
        %82 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_65, %cst27_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %83 = spirv.Load "PushConstant" %82 : i32
        %84 = spirv.IMul %61, %83 : i32
        %85 = spirv.IAdd %81, %84 : i32
        %cst0_i32_68 = spirv.Constant 0 : i32
        %cst0_i32_69 = spirv.Constant 0 : i32
        %cst1_i32_70 = spirv.Constant 1 : i32
        %86 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_68, %cst16_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %87 = spirv.Load "PushConstant" %86 : i32
        %88 = spirv.IAdd %58, %87 : i32
        %cst0_i32_71 = spirv.Constant 0 : i32
        %cst0_i32_72 = spirv.Constant 0 : i32
        %cst1_i32_73 = spirv.Constant 1 : i32
        %89 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_71, %cst17_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %90 = spirv.Load "PushConstant" %89 : i32
        %91 = spirv.IAdd %59, %90 : i32
        %cst0_i32_74 = spirv.Constant 0 : i32
        %cst0_i32_75 = spirv.Constant 0 : i32
        %cst1_i32_76 = spirv.Constant 1 : i32
        %92 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_74, %cst18_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %93 = spirv.Load "PushConstant" %92 : i32
        %94 = spirv.IAdd %60, %93 : i32
        %cst0_i32_77 = spirv.Constant 0 : i32
        %cst0_i32_78 = spirv.Constant 0 : i32
        %cst1_i32_79 = spirv.Constant 1 : i32
        %95 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_77, %cst19_i32] : !spirv.ptr<!spirv.struct<(!spirv.array<29 x i32, stride=4> [0])>, PushConstant>, i32, i32 -> !spirv.ptr<i32, PushConstant>
        %96 = spirv.Load "PushConstant" %95 : i32
        %97 = spirv.IAdd %61, %96 : i32
        %98 = spirv.IMul %88, %11 : i32
        %99 = spirv.IAdd %98, %91 : i32
        %100 = spirv.IMul %99, %13 : i32
        %101 = spirv.IAdd %100, %94 : i32
        %102 = spirv.IMul %101, %15 : i32
        %103 = spirv.IAdd %102, %97 : i32
        %104 = spirv.IMul %88, %13 : i32
        %105 = spirv.IAdd %104, %94 : i32
        %106 = spirv.IMul %105, %15 : i32
        %107 = spirv.IAdd %106, %97 : i32
        %108 = spirv.IMul %107, %19 : i32
        %109 = spirv.IAdd %108, %91 : i32
        %110 = spirv.IEqual %17, %cst0_i32 : i32
        %111 = spirv.Select %110, %103, %109 : i1, i32
        %112 = spirv.IMul %67, %1 : i32
        %113 = spirv.IAdd %112, %73 : i32
        %114 = spirv.IMul %113, %3 : i32
        %115 = spirv.IAdd %114, %79 : i32
        %116 = spirv.IMul %115, %5 : i32
        %117 = spirv.IAdd %116, %85 : i32
        %118 = spirv.IMul %67, %3 : i32
        %119 = spirv.IAdd %118, %79 : i32
        %120 = spirv.IMul %119, %5 : i32
        %121 = spirv.IAdd %120, %85 : i32
        %122 = spirv.IMul %121, %9 : i32
        %123 = spirv.IAdd %122, %73 : i32
        %124 = spirv.IEqual %7, %cst0_i32 : i32
        %125 = spirv.Select %124, %117, %123 : i1, i32
        %cst0_i32_80 = spirv.Constant 0 : i32
        %cst0_i32_81 = spirv.Constant 0 : i32
        %cst1_i32_82 = spirv.Constant 1 : i32
        %126 = spirv.AccessChain %main_arg_0_addr[%cst0_i32_80, %125] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %127 = spirv.Load "StorageBuffer" %126 : f16
        %128 = spirv.FConvert %127 : f16 to f32
        %129 = spirv.IsNan %128 : f32
        %130 = spirv.IsNan %128 : f32
        %131 = spirv.LogicalOr %129, %130 : i1
        %132 = spirv.GL.FClamp %128, %cst_f32_0, %cst_f32 : f32
        %133 = spirv.Select %131, %128, %132 : i1, f32
        %134 = spirv.FConvert %133 : f32 to f16
        %cst0_i32_83 = spirv.Constant 0 : i32
        %cst0_i32_84 = spirv.Constant 0 : i32
        %cst1_i32_85 = spirv.Constant 1 : i32
        %135 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_83, %111] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %135, %134 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 256, 1, 1
  }
  gpu.module @rife {
    gpu.func @main(%arg0: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<?xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<29xi32, #spirv.storage_class<PushConstant>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} {
      %cst = arith.constant 6.550400e+04 : f32
      %cst_0 = arith.constant -6.550400e+04 : f32
      %c19 = arith.constant 19 : index
      %c18 = arith.constant 18 : index
      %c17 = arith.constant 17 : index
      %c16 = arith.constant 16 : index
      %c27 = arith.constant 27 : index
      %c23 = arith.constant 23 : index
      %c26 = arith.constant 26 : index
      %c22 = arith.constant 22 : index
      %c25 = arith.constant 25 : index
      %c21 = arith.constant 21 : index
      %c24 = arith.constant 24 : index
      %c20 = arith.constant 20 : index
      %c256 = arith.constant 256 : index
      %c15 = arith.constant 15 : index
      %c14 = arith.constant 14 : index
      %c13 = arith.constant 13 : index
      %c12 = arith.constant 12 : index
      %c11 = arith.constant 11 : index
      %c10 = arith.constant 10 : index
      %c9 = arith.constant 9 : index
      %c8 = arith.constant 8 : index
      %c7 = arith.constant 7 : index
      %c5 = arith.constant 5 : index
      %c4 = arith.constant 4 : index
      %c3 = arith.constant 3 : index
      %c2 = arith.constant 2 : index
      %c1 = arith.constant 1 : index
      %c0 = arith.constant 0 : index
      %0 = memref.load %arg2[%c1] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %1 = arith.index_castui %0 : i32 to index
      %2 = memref.load %arg2[%c2] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %3 = arith.index_castui %2 : i32 to index
      %4 = memref.load %arg2[%c3] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %5 = arith.index_castui %4 : i32 to index
      %6 = memref.load %arg2[%c4] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %7 = arith.index_castui %6 : i32 to index
      %8 = memref.load %arg2[%c5] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %9 = arith.index_castui %8 : i32 to index
      %10 = memref.load %arg2[%c7] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %11 = arith.index_castui %10 : i32 to index
      %12 = memref.load %arg2[%c8] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %13 = arith.index_castui %12 : i32 to index
      %14 = memref.load %arg2[%c9] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %15 = arith.index_castui %14 : i32 to index
      %16 = memref.load %arg2[%c10] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %17 = arith.index_castui %16 : i32 to index
      %18 = memref.load %arg2[%c11] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %19 = arith.index_castui %18 : i32 to index
      %20 = memref.load %arg2[%c12] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %21 = arith.index_castui %20 : i32 to index
      %22 = memref.load %arg2[%c13] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %23 = arith.index_castui %22 : i32 to index
      %24 = memref.load %arg2[%c14] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %25 = arith.index_castui %24 : i32 to index
      %26 = memref.load %arg2[%c15] : memref<29xi32, #spirv.storage_class<PushConstant>>
      %27 = arith.index_castui %26 : i32 to index
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %grid_dim_x = gpu.grid_dim x
      %thread_id_x = gpu.thread_id x
      %28 = arith.muli %block_id_y, %grid_dim_x : index
      %29 = arith.addi %28, %block_id_x : index
      %30 = arith.muli %29, %c256 : index
      %31 = arith.addi %30, %thread_id_x : index
      %32 = arith.muli %21, %23 : index
      %33 = arith.muli %32, %25 : index
      %34 = arith.muli %33, %27 : index
      %35 = arith.cmpi ult, %31, %34 : index
      scf.if %35 {
        %36 = arith.muli %27, %25 : index
        %37 = arith.divui %31, %36 : index
        %38 = arith.divui %31, %23 : index
        %39 = arith.divui %37, %23 : index
        %40 = arith.remui %37, %23 : index
        %41 = arith.divui %31, %27 : index
        %42 = arith.remui %41, %25 : index
        %43 = arith.remui %31, %27 : index
        %44 = arith.divui %38, %36 : index
        %45 = arith.remui %31, %23 : index
        %46 = arith.divui %38, %27 : index
        %47 = arith.remui %46, %25 : index
        %48 = arith.remui %38, %27 : index
        %49 = arith.cmpi eq, %17, %c0 : index
        %50 = arith.select %49, %39, %44 : index
        %51 = arith.select %49, %40, %45 : index
        %52 = arith.select %49, %42, %47 : index
        %53 = arith.select %49, %43, %48 : index
        %54 = memref.load %arg2[%c20] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %55 = arith.index_castui %54 : i32 to index
        %56 = memref.load %arg2[%c24] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %57 = arith.index_castui %56 : i32 to index
        %58 = arith.muli %50, %57 : index
        %59 = arith.addi %55, %58 : index
        %60 = memref.load %arg2[%c21] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %61 = arith.index_castui %60 : i32 to index
        %62 = memref.load %arg2[%c25] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %63 = arith.index_castui %62 : i32 to index
        %64 = arith.muli %51, %63 : index
        %65 = arith.addi %61, %64 : index
        %66 = memref.load %arg2[%c22] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %67 = arith.index_castui %66 : i32 to index
        %68 = memref.load %arg2[%c26] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %69 = arith.index_castui %68 : i32 to index
        %70 = arith.muli %52, %69 : index
        %71 = arith.addi %67, %70 : index
        %72 = memref.load %arg2[%c23] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %73 = arith.index_castui %72 : i32 to index
        %74 = memref.load %arg2[%c27] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %75 = arith.index_castui %74 : i32 to index
        %76 = arith.muli %53, %75 : index
        %77 = arith.addi %73, %76 : index
        %78 = memref.load %arg2[%c16] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %79 = arith.index_castui %78 : i32 to index
        %80 = arith.addi %50, %79 : index
        %81 = memref.load %arg2[%c17] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %82 = arith.index_castui %81 : i32 to index
        %83 = arith.addi %51, %82 : index
        %84 = memref.load %arg2[%c18] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %85 = arith.index_castui %84 : i32 to index
        %86 = arith.addi %52, %85 : index
        %87 = memref.load %arg2[%c19] : memref<29xi32, #spirv.storage_class<PushConstant>>
        %88 = arith.index_castui %87 : i32 to index
        %89 = arith.addi %53, %88 : index
        %90 = arith.muli %80, %11 : index
        %91 = arith.addi %90, %83 : index
        %92 = arith.muli %91, %13 : index
        %93 = arith.addi %92, %86 : index
        %94 = arith.muli %93, %15 : index
        %95 = arith.addi %94, %89 : index
        %96 = arith.muli %80, %13 : index
        %97 = arith.addi %96, %86 : index
        %98 = arith.muli %97, %15 : index
        %99 = arith.addi %98, %89 : index
        %100 = arith.muli %99, %19 : index
        %101 = arith.addi %100, %83 : index
        %102 = arith.cmpi eq, %17, %c0 : index
        %103 = arith.select %102, %95, %101 : index
        %104 = arith.muli %59, %1 : index
        %105 = arith.addi %104, %65 : index
        %106 = arith.muli %105, %3 : index
        %107 = arith.addi %106, %71 : index
        %108 = arith.muli %107, %5 : index
        %109 = arith.addi %108, %77 : index
        %110 = arith.muli %59, %3 : index
        %111 = arith.addi %110, %71 : index
        %112 = arith.muli %111, %5 : index
        %113 = arith.addi %112, %77 : index
        %114 = arith.muli %113, %9 : index
        %115 = arith.addi %114, %65 : index
        %116 = arith.cmpi eq, %7, %c0 : index
        %117 = arith.select %116, %109, %115 : index
        %118 = memref.load %arg0[%117] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
        %119 = arith.extf %118 : f16 to f32
        %120 = arith.cmpf uno, %119, %119 : f32
        %121 = spirv.GL.FClamp %119, %cst_0, %cst : f32
        %122 = arith.select %120, %119, %121 : f32
        %123 = arith.truncf %122 : f32 to f16
        memref.store %123, %arg1[%103] : memref<?xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

