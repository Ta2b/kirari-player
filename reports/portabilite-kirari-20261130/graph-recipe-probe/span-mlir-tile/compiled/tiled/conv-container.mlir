module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  spirv.module @__spv__span_c64_gpu Logical GLSL450 {
    spirv.GlobalVariable @__builtin__WorkgroupId__ built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @__builtin__GlobalInvocationId__ built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.GlobalVariable @conv_arg_0 bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_2 bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>
    spirv.GlobalVariable @conv_arg_3 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
    spirv.func @conv() "None" attributes {kernel} {
      %conv_arg_0_addr = spirv.mlir.addressof @conv_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_1_addr = spirv.mlir.addressof @conv_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_2_addr = spirv.mlir.addressof @conv_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>
      %conv_arg_3_addr = spirv.mlir.addressof @conv_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>
      %cst1036800_i32 = spirv.Constant 1036800 : i32
      %cst1152_i32 = spirv.Constant 1152 : i32
      %cst8_i32 = spirv.Constant 8 : i32
      %cst7_i32 = spirv.Constant 7 : i32
      %cst6_i32 = spirv.Constant 6 : i32
      %cst5_i32 = spirv.Constant 5 : i32
      %cst-1_i32 = spirv.Constant -1 : i32
      %cst9_i32 = spirv.Constant 9 : i32
      %cst518400_i32 = spirv.Constant 518400 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst576_i32 = spirv.Constant 576 : i32
      %cst_f16 = spirv.Constant 0.000000e+00 : f16
      %cst_vec_4xf32 = spirv.Constant dense<0.000000e+00> : vector<4xf32>
      %cst539_i32 = spirv.Constant 539 : i32
      %cst540_i32 = spirv.Constant 540 : i32
      %cst960_i32 = spirv.Constant 960 : i32
      %cst3_i32 = spirv.Constant 3 : i32
      %cst0_i32 = spirv.Constant 0 : i32
      %cst1_i32 = spirv.Constant 1 : i32
      %cst2_i32 = spirv.Constant 2 : i32
      %cst4_i32 = spirv.Constant 4 : i32
      %__builtin__GlobalInvocationId___addr = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %0 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %__builtin__GlobalInvocationId___addr_0 = spirv.mlir.addressof @__builtin__GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>
      %2 = spirv.Load "Input" %__builtin__GlobalInvocationId___addr_0 : vector<3xi32>
      %3 = spirv.CompositeExtract %2[1 : i32] : vector<3xi32>
      %__builtin__WorkgroupId___addr = spirv.mlir.addressof @__builtin__WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>
      %4 = spirv.Load "Input" %__builtin__WorkgroupId___addr : vector<3xi32>
      %5 = spirv.CompositeExtract %4[2 : i32] : vector<3xi32>
      %6 = spirv.IMul %1, %cst4_i32 : i32
      %7 = spirv.IMul %5, %cst2_i32 : i32
      %8 = spirv.IAdd %7, %cst1_i32 : i32
      %9 = spirv.IAdd %6, %cst1_i32 : i32
      %10 = spirv.IAdd %6, %cst2_i32 : i32
      %11 = spirv.IAdd %6, %cst3_i32 : i32
      %12 = spirv.ULessThan %6, %cst960_i32 : i32
      %13 = spirv.ULessThan %3, %cst540_i32 : i32
      %14 = spirv.LogicalAnd %12, %13 : i1
      spirv.mlir.selection {
        spirv.BranchConditional %14, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %15 = spirv.IAdd %6, %cst4_i32 : i32
        %16 = spirv.UGreaterThan %6, %cst0_i32 : i32
        %17 = spirv.ULessThan %15, %cst960_i32 : i32
        %18 = spirv.LogicalAnd %16, %17 : i1
        %19 = spirv.UGreaterThan %3, %cst0_i32 : i32
        %20 = spirv.ULessThan %3, %cst539_i32 : i32
        %21 = spirv.LogicalAnd %19, %20 : i1
        %22 = spirv.LogicalAnd %18, %21 : i1
        %23 = spirv.IMul %5, %cst1152_i32 : i32
        %24 = spirv.IMul %8, %cst576_i32 : i32
        %25 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
        %26 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
        spirv.mlir.selection {
          spirv.BranchConditional %22, ^bb1, ^bb2
        ^bb1:  // pred: ^bb0
          %70 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
          %71 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
          spirv.mlir.loop {
            spirv.Branch ^bb1(%cst0_i32, %cst_vec_4xf32, %cst_vec_4xf32 : i32, vector<4xf32>, vector<4xf32>)
          ^bb1(%78: i32, %79: vector<4xf32>, %80: vector<4xf32>):  // 2 preds: ^bb0, ^bb2
            %81 = spirv.SLessThan %78, %cst64_i32 : i32
            spirv.BranchConditional %81, ^bb2, ^bb3
          ^bb2:  // pred: ^bb1
            %82 = spirv.IMul %78, %cst518400_i32 : i32
            %83 = spirv.IMul %78, %cst9_i32 : i32
            %84 = spirv.IAdd %23, %83 : i32
            %85 = spirv.IAdd %24, %83 : i32
            %86 = spirv.IAdd %3, %cst-1_i32 : i32
            %87 = spirv.IMul %86, %cst960_i32 : i32
            %88 = spirv.IAdd %82, %87 : i32
            %89 = spirv.IAdd %6, %cst-1_i32 : i32
            %90 = spirv.IAdd %88, %89 : i32
            %cst0_i32_31 = spirv.Constant 0 : i32
            %cst0_i32_32 = spirv.Constant 0 : i32
            %cst1_i32_33 = spirv.Constant 1 : i32
            %91 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_31, %90] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %92 = spirv.Load "StorageBuffer" %91 : f16
            %93 = spirv.IAdd %88, %6 : i32
            %cst0_i32_34 = spirv.Constant 0 : i32
            %cst0_i32_35 = spirv.Constant 0 : i32
            %cst1_i32_36 = spirv.Constant 1 : i32
            %94 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_34, %93] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %95 = spirv.Load "StorageBuffer" %94 : f16
            %96 = spirv.IAdd %88, %9 : i32
            %cst0_i32_37 = spirv.Constant 0 : i32
            %cst0_i32_38 = spirv.Constant 0 : i32
            %cst1_i32_39 = spirv.Constant 1 : i32
            %97 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_37, %96] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %98 = spirv.Load "StorageBuffer" %97 : f16
            %99 = spirv.IAdd %88, %10 : i32
            %cst0_i32_40 = spirv.Constant 0 : i32
            %cst0_i32_41 = spirv.Constant 0 : i32
            %cst1_i32_42 = spirv.Constant 1 : i32
            %100 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_40, %99] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %101 = spirv.Load "StorageBuffer" %100 : f16
            %102 = spirv.CompositeConstruct %92, %95, %98, %101 : (f16, f16, f16, f16) -> vector<4xf16>
            %103 = spirv.FConvert %102 : vector<4xf16> to vector<4xf32>
            %cst0_i32_43 = spirv.Constant 0 : i32
            %cst0_i32_44 = spirv.Constant 0 : i32
            %cst1_i32_45 = spirv.Constant 1 : i32
            %104 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_43, %84] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %105 = spirv.Load "StorageBuffer" %104 : f16
            %106 = spirv.FConvert %105 : f16 to f32
            %107 = spirv.CompositeConstruct %106, %106, %106, %106 : (f32, f32, f32, f32) -> vector<4xf32>
            %108 = spirv.FMul %103, %107 : vector<4xf32>
            %109 = spirv.FAdd %79, %108 : vector<4xf32>
            %cst0_i32_46 = spirv.Constant 0 : i32
            %cst0_i32_47 = spirv.Constant 0 : i32
            %cst1_i32_48 = spirv.Constant 1 : i32
            %110 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_46, %85] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %111 = spirv.Load "StorageBuffer" %110 : f16
            %112 = spirv.FConvert %111 : f16 to f32
            %113 = spirv.CompositeConstruct %112, %112, %112, %112 : (f32, f32, f32, f32) -> vector<4xf32>
            %114 = spirv.FMul %103, %113 : vector<4xf32>
            %115 = spirv.FAdd %80, %114 : vector<4xf32>
            %116 = spirv.IAdd %88, %11 : i32
            %cst0_i32_49 = spirv.Constant 0 : i32
            %cst0_i32_50 = spirv.Constant 0 : i32
            %cst1_i32_51 = spirv.Constant 1 : i32
            %117 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_49, %116] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %118 = spirv.Load "StorageBuffer" %117 : f16
            %119 = spirv.CompositeConstruct %95, %98, %101, %118 : (f16, f16, f16, f16) -> vector<4xf16>
            %120 = spirv.FConvert %119 : vector<4xf16> to vector<4xf32>
            %121 = spirv.IAdd %84, %cst1_i32 : i32
            %cst0_i32_52 = spirv.Constant 0 : i32
            %cst0_i32_53 = spirv.Constant 0 : i32
            %cst1_i32_54 = spirv.Constant 1 : i32
            %122 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_52, %121] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %123 = spirv.Load "StorageBuffer" %122 : f16
            %124 = spirv.FConvert %123 : f16 to f32
            %125 = spirv.CompositeConstruct %124, %124, %124, %124 : (f32, f32, f32, f32) -> vector<4xf32>
            %126 = spirv.FMul %120, %125 : vector<4xf32>
            %127 = spirv.FAdd %109, %126 : vector<4xf32>
            %128 = spirv.IAdd %85, %cst1_i32 : i32
            %cst0_i32_55 = spirv.Constant 0 : i32
            %cst0_i32_56 = spirv.Constant 0 : i32
            %cst1_i32_57 = spirv.Constant 1 : i32
            %129 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_55, %128] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %130 = spirv.Load "StorageBuffer" %129 : f16
            %131 = spirv.FConvert %130 : f16 to f32
            %132 = spirv.CompositeConstruct %131, %131, %131, %131 : (f32, f32, f32, f32) -> vector<4xf32>
            %133 = spirv.FMul %120, %132 : vector<4xf32>
            %134 = spirv.FAdd %115, %133 : vector<4xf32>
            %135 = spirv.IAdd %88, %15 : i32
            %cst0_i32_58 = spirv.Constant 0 : i32
            %cst0_i32_59 = spirv.Constant 0 : i32
            %cst1_i32_60 = spirv.Constant 1 : i32
            %136 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_58, %135] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %137 = spirv.Load "StorageBuffer" %136 : f16
            %138 = spirv.CompositeConstruct %98, %101, %118, %137 : (f16, f16, f16, f16) -> vector<4xf16>
            %139 = spirv.FConvert %138 : vector<4xf16> to vector<4xf32>
            %140 = spirv.IAdd %84, %cst2_i32 : i32
            %cst0_i32_61 = spirv.Constant 0 : i32
            %cst0_i32_62 = spirv.Constant 0 : i32
            %cst1_i32_63 = spirv.Constant 1 : i32
            %141 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_61, %140] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %142 = spirv.Load "StorageBuffer" %141 : f16
            %143 = spirv.FConvert %142 : f16 to f32
            %144 = spirv.CompositeConstruct %143, %143, %143, %143 : (f32, f32, f32, f32) -> vector<4xf32>
            %145 = spirv.FMul %139, %144 : vector<4xf32>
            %146 = spirv.FAdd %127, %145 : vector<4xf32>
            %147 = spirv.IAdd %85, %cst2_i32 : i32
            %cst0_i32_64 = spirv.Constant 0 : i32
            %cst0_i32_65 = spirv.Constant 0 : i32
            %cst1_i32_66 = spirv.Constant 1 : i32
            %148 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_64, %147] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %149 = spirv.Load "StorageBuffer" %148 : f16
            %150 = spirv.FConvert %149 : f16 to f32
            %151 = spirv.CompositeConstruct %150, %150, %150, %150 : (f32, f32, f32, f32) -> vector<4xf32>
            %152 = spirv.FMul %139, %151 : vector<4xf32>
            %153 = spirv.FAdd %134, %152 : vector<4xf32>
            %154 = spirv.IMul %3, %cst960_i32 : i32
            %155 = spirv.IAdd %82, %154 : i32
            %156 = spirv.IAdd %155, %89 : i32
            %cst0_i32_67 = spirv.Constant 0 : i32
            %cst0_i32_68 = spirv.Constant 0 : i32
            %cst1_i32_69 = spirv.Constant 1 : i32
            %157 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_67, %156] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %158 = spirv.Load "StorageBuffer" %157 : f16
            %159 = spirv.IAdd %155, %6 : i32
            %cst0_i32_70 = spirv.Constant 0 : i32
            %cst0_i32_71 = spirv.Constant 0 : i32
            %cst1_i32_72 = spirv.Constant 1 : i32
            %160 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_70, %159] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %161 = spirv.Load "StorageBuffer" %160 : f16
            %162 = spirv.IAdd %155, %9 : i32
            %cst0_i32_73 = spirv.Constant 0 : i32
            %cst0_i32_74 = spirv.Constant 0 : i32
            %cst1_i32_75 = spirv.Constant 1 : i32
            %163 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_73, %162] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %164 = spirv.Load "StorageBuffer" %163 : f16
            %165 = spirv.IAdd %155, %10 : i32
            %cst0_i32_76 = spirv.Constant 0 : i32
            %cst0_i32_77 = spirv.Constant 0 : i32
            %cst1_i32_78 = spirv.Constant 1 : i32
            %166 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_76, %165] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %167 = spirv.Load "StorageBuffer" %166 : f16
            %168 = spirv.CompositeConstruct %158, %161, %164, %167 : (f16, f16, f16, f16) -> vector<4xf16>
            %169 = spirv.FConvert %168 : vector<4xf16> to vector<4xf32>
            %170 = spirv.IAdd %84, %cst3_i32 : i32
            %cst0_i32_79 = spirv.Constant 0 : i32
            %cst0_i32_80 = spirv.Constant 0 : i32
            %cst1_i32_81 = spirv.Constant 1 : i32
            %171 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_79, %170] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %172 = spirv.Load "StorageBuffer" %171 : f16
            %173 = spirv.FConvert %172 : f16 to f32
            %174 = spirv.CompositeConstruct %173, %173, %173, %173 : (f32, f32, f32, f32) -> vector<4xf32>
            %175 = spirv.FMul %169, %174 : vector<4xf32>
            %176 = spirv.FAdd %146, %175 : vector<4xf32>
            %177 = spirv.IAdd %85, %cst3_i32 : i32
            %cst0_i32_82 = spirv.Constant 0 : i32
            %cst0_i32_83 = spirv.Constant 0 : i32
            %cst1_i32_84 = spirv.Constant 1 : i32
            %178 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_82, %177] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %179 = spirv.Load "StorageBuffer" %178 : f16
            %180 = spirv.FConvert %179 : f16 to f32
            %181 = spirv.CompositeConstruct %180, %180, %180, %180 : (f32, f32, f32, f32) -> vector<4xf32>
            %182 = spirv.FMul %169, %181 : vector<4xf32>
            %183 = spirv.FAdd %153, %182 : vector<4xf32>
            %184 = spirv.IAdd %155, %11 : i32
            %cst0_i32_85 = spirv.Constant 0 : i32
            %cst0_i32_86 = spirv.Constant 0 : i32
            %cst1_i32_87 = spirv.Constant 1 : i32
            %185 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %184] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %186 = spirv.Load "StorageBuffer" %185 : f16
            %187 = spirv.CompositeConstruct %161, %164, %167, %186 : (f16, f16, f16, f16) -> vector<4xf16>
            %188 = spirv.FConvert %187 : vector<4xf16> to vector<4xf32>
            %189 = spirv.IAdd %84, %cst4_i32 : i32
            %cst0_i32_88 = spirv.Constant 0 : i32
            %cst0_i32_89 = spirv.Constant 0 : i32
            %cst1_i32_90 = spirv.Constant 1 : i32
            %190 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_88, %189] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %191 = spirv.Load "StorageBuffer" %190 : f16
            %192 = spirv.FConvert %191 : f16 to f32
            %193 = spirv.CompositeConstruct %192, %192, %192, %192 : (f32, f32, f32, f32) -> vector<4xf32>
            %194 = spirv.FMul %188, %193 : vector<4xf32>
            %195 = spirv.FAdd %176, %194 : vector<4xf32>
            %196 = spirv.IAdd %85, %cst4_i32 : i32
            %cst0_i32_91 = spirv.Constant 0 : i32
            %cst0_i32_92 = spirv.Constant 0 : i32
            %cst1_i32_93 = spirv.Constant 1 : i32
            %197 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_91, %196] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %198 = spirv.Load "StorageBuffer" %197 : f16
            %199 = spirv.FConvert %198 : f16 to f32
            %200 = spirv.CompositeConstruct %199, %199, %199, %199 : (f32, f32, f32, f32) -> vector<4xf32>
            %201 = spirv.FMul %188, %200 : vector<4xf32>
            %202 = spirv.FAdd %183, %201 : vector<4xf32>
            %203 = spirv.IAdd %155, %15 : i32
            %cst0_i32_94 = spirv.Constant 0 : i32
            %cst0_i32_95 = spirv.Constant 0 : i32
            %cst1_i32_96 = spirv.Constant 1 : i32
            %204 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_94, %203] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %205 = spirv.Load "StorageBuffer" %204 : f16
            %206 = spirv.CompositeConstruct %164, %167, %186, %205 : (f16, f16, f16, f16) -> vector<4xf16>
            %207 = spirv.FConvert %206 : vector<4xf16> to vector<4xf32>
            %208 = spirv.IAdd %84, %cst5_i32 : i32
            %cst0_i32_97 = spirv.Constant 0 : i32
            %cst0_i32_98 = spirv.Constant 0 : i32
            %cst1_i32_99 = spirv.Constant 1 : i32
            %209 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_97, %208] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %210 = spirv.Load "StorageBuffer" %209 : f16
            %211 = spirv.FConvert %210 : f16 to f32
            %212 = spirv.CompositeConstruct %211, %211, %211, %211 : (f32, f32, f32, f32) -> vector<4xf32>
            %213 = spirv.FMul %207, %212 : vector<4xf32>
            %214 = spirv.FAdd %195, %213 : vector<4xf32>
            %215 = spirv.IAdd %85, %cst5_i32 : i32
            %cst0_i32_100 = spirv.Constant 0 : i32
            %cst0_i32_101 = spirv.Constant 0 : i32
            %cst1_i32_102 = spirv.Constant 1 : i32
            %216 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_100, %215] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %217 = spirv.Load "StorageBuffer" %216 : f16
            %218 = spirv.FConvert %217 : f16 to f32
            %219 = spirv.CompositeConstruct %218, %218, %218, %218 : (f32, f32, f32, f32) -> vector<4xf32>
            %220 = spirv.FMul %207, %219 : vector<4xf32>
            %221 = spirv.FAdd %202, %220 : vector<4xf32>
            %222 = spirv.IAdd %3, %cst1_i32 : i32
            %223 = spirv.IMul %222, %cst960_i32 : i32
            %224 = spirv.IAdd %82, %223 : i32
            %225 = spirv.IAdd %224, %89 : i32
            %cst0_i32_103 = spirv.Constant 0 : i32
            %cst0_i32_104 = spirv.Constant 0 : i32
            %cst1_i32_105 = spirv.Constant 1 : i32
            %226 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_103, %225] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %227 = spirv.Load "StorageBuffer" %226 : f16
            %228 = spirv.IAdd %224, %6 : i32
            %cst0_i32_106 = spirv.Constant 0 : i32
            %cst0_i32_107 = spirv.Constant 0 : i32
            %cst1_i32_108 = spirv.Constant 1 : i32
            %229 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_106, %228] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %230 = spirv.Load "StorageBuffer" %229 : f16
            %231 = spirv.IAdd %224, %9 : i32
            %cst0_i32_109 = spirv.Constant 0 : i32
            %cst0_i32_110 = spirv.Constant 0 : i32
            %cst1_i32_111 = spirv.Constant 1 : i32
            %232 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_109, %231] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %233 = spirv.Load "StorageBuffer" %232 : f16
            %234 = spirv.IAdd %224, %10 : i32
            %cst0_i32_112 = spirv.Constant 0 : i32
            %cst0_i32_113 = spirv.Constant 0 : i32
            %cst1_i32_114 = spirv.Constant 1 : i32
            %235 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_112, %234] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %236 = spirv.Load "StorageBuffer" %235 : f16
            %237 = spirv.CompositeConstruct %227, %230, %233, %236 : (f16, f16, f16, f16) -> vector<4xf16>
            %238 = spirv.FConvert %237 : vector<4xf16> to vector<4xf32>
            %239 = spirv.IAdd %84, %cst6_i32 : i32
            %cst0_i32_115 = spirv.Constant 0 : i32
            %cst0_i32_116 = spirv.Constant 0 : i32
            %cst1_i32_117 = spirv.Constant 1 : i32
            %240 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_115, %239] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %241 = spirv.Load "StorageBuffer" %240 : f16
            %242 = spirv.FConvert %241 : f16 to f32
            %243 = spirv.CompositeConstruct %242, %242, %242, %242 : (f32, f32, f32, f32) -> vector<4xf32>
            %244 = spirv.FMul %238, %243 : vector<4xf32>
            %245 = spirv.FAdd %214, %244 : vector<4xf32>
            %246 = spirv.IAdd %85, %cst6_i32 : i32
            %cst0_i32_118 = spirv.Constant 0 : i32
            %cst0_i32_119 = spirv.Constant 0 : i32
            %cst1_i32_120 = spirv.Constant 1 : i32
            %247 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_118, %246] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %248 = spirv.Load "StorageBuffer" %247 : f16
            %249 = spirv.FConvert %248 : f16 to f32
            %250 = spirv.CompositeConstruct %249, %249, %249, %249 : (f32, f32, f32, f32) -> vector<4xf32>
            %251 = spirv.FMul %238, %250 : vector<4xf32>
            %252 = spirv.FAdd %221, %251 : vector<4xf32>
            %253 = spirv.IAdd %224, %11 : i32
            %cst0_i32_121 = spirv.Constant 0 : i32
            %cst0_i32_122 = spirv.Constant 0 : i32
            %cst1_i32_123 = spirv.Constant 1 : i32
            %254 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_121, %253] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %255 = spirv.Load "StorageBuffer" %254 : f16
            %256 = spirv.CompositeConstruct %230, %233, %236, %255 : (f16, f16, f16, f16) -> vector<4xf16>
            %257 = spirv.FConvert %256 : vector<4xf16> to vector<4xf32>
            %258 = spirv.IAdd %84, %cst7_i32 : i32
            %cst0_i32_124 = spirv.Constant 0 : i32
            %cst0_i32_125 = spirv.Constant 0 : i32
            %cst1_i32_126 = spirv.Constant 1 : i32
            %259 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_124, %258] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %260 = spirv.Load "StorageBuffer" %259 : f16
            %261 = spirv.FConvert %260 : f16 to f32
            %262 = spirv.CompositeConstruct %261, %261, %261, %261 : (f32, f32, f32, f32) -> vector<4xf32>
            %263 = spirv.FMul %257, %262 : vector<4xf32>
            %264 = spirv.FAdd %245, %263 : vector<4xf32>
            %265 = spirv.IAdd %85, %cst7_i32 : i32
            %cst0_i32_127 = spirv.Constant 0 : i32
            %cst0_i32_128 = spirv.Constant 0 : i32
            %cst1_i32_129 = spirv.Constant 1 : i32
            %266 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_127, %265] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %267 = spirv.Load "StorageBuffer" %266 : f16
            %268 = spirv.FConvert %267 : f16 to f32
            %269 = spirv.CompositeConstruct %268, %268, %268, %268 : (f32, f32, f32, f32) -> vector<4xf32>
            %270 = spirv.FMul %257, %269 : vector<4xf32>
            %271 = spirv.FAdd %252, %270 : vector<4xf32>
            %272 = spirv.IAdd %224, %15 : i32
            %cst0_i32_130 = spirv.Constant 0 : i32
            %cst0_i32_131 = spirv.Constant 0 : i32
            %cst1_i32_132 = spirv.Constant 1 : i32
            %273 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_130, %272] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %274 = spirv.Load "StorageBuffer" %273 : f16
            %275 = spirv.CompositeConstruct %233, %236, %255, %274 : (f16, f16, f16, f16) -> vector<4xf16>
            %276 = spirv.FConvert %275 : vector<4xf16> to vector<4xf32>
            %277 = spirv.IAdd %84, %cst8_i32 : i32
            %cst0_i32_133 = spirv.Constant 0 : i32
            %cst0_i32_134 = spirv.Constant 0 : i32
            %cst1_i32_135 = spirv.Constant 1 : i32
            %278 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_133, %277] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %279 = spirv.Load "StorageBuffer" %278 : f16
            %280 = spirv.FConvert %279 : f16 to f32
            %281 = spirv.CompositeConstruct %280, %280, %280, %280 : (f32, f32, f32, f32) -> vector<4xf32>
            %282 = spirv.FMul %276, %281 : vector<4xf32>
            %283 = spirv.FAdd %264, %282 : vector<4xf32>
            %284 = spirv.IAdd %85, %cst8_i32 : i32
            %cst0_i32_136 = spirv.Constant 0 : i32
            %cst0_i32_137 = spirv.Constant 0 : i32
            %cst1_i32_138 = spirv.Constant 1 : i32
            %285 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_136, %284] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %286 = spirv.Load "StorageBuffer" %285 : f16
            %287 = spirv.FConvert %286 : f16 to f32
            %288 = spirv.CompositeConstruct %287, %287, %287, %287 : (f32, f32, f32, f32) -> vector<4xf32>
            %289 = spirv.FMul %276, %288 : vector<4xf32>
            %290 = spirv.FAdd %271, %289 : vector<4xf32>
            spirv.Store "Function" %70, %283 : vector<4xf32>
            spirv.Store "Function" %71, %290 : vector<4xf32>
            %291 = spirv.IAdd %78, %cst1_i32 : i32
            spirv.Branch ^bb1(%291, %283, %290 : i32, vector<4xf32>, vector<4xf32>)
          ^bb3:  // pred: ^bb1
            spirv.mlir.merge
          }
          %72 = spirv.Load "Function" %71 : vector<4xf32>
          %73 = spirv.Load "Function" %70 : vector<4xf32>
          spirv.Store "Function" %25, %73 : vector<4xf32>
          spirv.Store "Function" %26, %72 : vector<4xf32>
          spirv.Branch ^bb3
        ^bb2:  // pred: ^bb0
          %74 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
          %75 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>
          spirv.mlir.loop {
            spirv.Branch ^bb1(%cst0_i32, %cst_vec_4xf32, %cst_vec_4xf32 : i32, vector<4xf32>, vector<4xf32>)
          ^bb1(%78: i32, %79: vector<4xf32>, %80: vector<4xf32>):  // 2 preds: ^bb0, ^bb2
            %81 = spirv.SLessThan %78, %cst64_i32 : i32
            spirv.BranchConditional %81, ^bb2, ^bb3
          ^bb2:  // pred: ^bb1
            %82 = spirv.IMul %78, %cst518400_i32 : i32
            %83 = spirv.IMul %78, %cst9_i32 : i32
            %84 = spirv.IAdd %23, %83 : i32
            %85 = spirv.IAdd %24, %83 : i32
            %86 = spirv.IAdd %3, %cst-1_i32 : i32
            %87 = spirv.IMul %86, %cst960_i32 : i32
            %88 = spirv.IAdd %82, %87 : i32
            %89 = spirv.IAdd %6, %cst-1_i32 : i32
            %90 = spirv.IAdd %88, %89 : i32
            %91 = spirv.ULessThan %86, %cst540_i32 : i32
            %92 = spirv.ULessThan %89, %cst960_i32 : i32
            %93 = spirv.LogicalAnd %91, %92 : i1
            %94 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %93, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %90] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %94, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %94, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %95 = spirv.Load "Function" %94 : f16
            %96 = spirv.IAdd %88, %6 : i32
            %97 = spirv.LogicalAnd %91, %12 : i1
            %98 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %97, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %96] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %98, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %98, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %99 = spirv.Load "Function" %98 : f16
            %100 = spirv.IAdd %88, %9 : i32
            %101 = spirv.ULessThan %9, %cst960_i32 : i32
            %102 = spirv.LogicalAnd %91, %101 : i1
            %103 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %102, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %100] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %103, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %103, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %104 = spirv.Load "Function" %103 : f16
            %105 = spirv.IAdd %88, %10 : i32
            %106 = spirv.ULessThan %10, %cst960_i32 : i32
            %107 = spirv.LogicalAnd %91, %106 : i1
            %108 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %107, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %105] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %108, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %108, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %109 = spirv.Load "Function" %108 : f16
            %110 = spirv.CompositeConstruct %95, %99, %104, %109 : (f16, f16, f16, f16) -> vector<4xf16>
            %111 = spirv.FConvert %110 : vector<4xf16> to vector<4xf32>
            %112 = spirv.CompositeConstruct %93, %97, %102, %107 : (i1, i1, i1, i1) -> vector<4xi1>
            %cst0_i32_31 = spirv.Constant 0 : i32
            %cst0_i32_32 = spirv.Constant 0 : i32
            %cst1_i32_33 = spirv.Constant 1 : i32
            %113 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_31, %84] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %114 = spirv.Load "StorageBuffer" %113 : f16
            %115 = spirv.FConvert %114 : f16 to f32
            %116 = spirv.CompositeConstruct %115, %115, %115, %115 : (f32, f32, f32, f32) -> vector<4xf32>
            %117 = spirv.FMul %111, %116 : vector<4xf32>
            %118 = spirv.FAdd %79, %117 : vector<4xf32>
            %119 = spirv.Select %112, %118, %79 : vector<4xi1>, vector<4xf32>
            %cst0_i32_34 = spirv.Constant 0 : i32
            %cst0_i32_35 = spirv.Constant 0 : i32
            %cst1_i32_36 = spirv.Constant 1 : i32
            %120 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_34, %85] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %121 = spirv.Load "StorageBuffer" %120 : f16
            %122 = spirv.FConvert %121 : f16 to f32
            %123 = spirv.CompositeConstruct %122, %122, %122, %122 : (f32, f32, f32, f32) -> vector<4xf32>
            %124 = spirv.FMul %111, %123 : vector<4xf32>
            %125 = spirv.FAdd %80, %124 : vector<4xf32>
            %126 = spirv.Select %112, %125, %80 : vector<4xi1>, vector<4xf32>
            %127 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %97, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %96] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %127, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %127, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %128 = spirv.Load "Function" %127 : f16
            %129 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %102, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %100] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %129, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %129, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %130 = spirv.Load "Function" %129 : f16
            %131 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %107, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %105] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %131, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %131, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %132 = spirv.Load "Function" %131 : f16
            %133 = spirv.IAdd %88, %11 : i32
            %134 = spirv.ULessThan %11, %cst960_i32 : i32
            %135 = spirv.LogicalAnd %91, %134 : i1
            %136 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %135, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %133] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %136, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %136, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %137 = spirv.Load "Function" %136 : f16
            %138 = spirv.CompositeConstruct %128, %130, %132, %137 : (f16, f16, f16, f16) -> vector<4xf16>
            %139 = spirv.FConvert %138 : vector<4xf16> to vector<4xf32>
            %140 = spirv.CompositeConstruct %97, %102, %107, %135 : (i1, i1, i1, i1) -> vector<4xi1>
            %141 = spirv.IAdd %84, %cst1_i32 : i32
            %cst0_i32_37 = spirv.Constant 0 : i32
            %cst0_i32_38 = spirv.Constant 0 : i32
            %cst1_i32_39 = spirv.Constant 1 : i32
            %142 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_37, %141] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %143 = spirv.Load "StorageBuffer" %142 : f16
            %144 = spirv.FConvert %143 : f16 to f32
            %145 = spirv.CompositeConstruct %144, %144, %144, %144 : (f32, f32, f32, f32) -> vector<4xf32>
            %146 = spirv.FMul %139, %145 : vector<4xf32>
            %147 = spirv.FAdd %119, %146 : vector<4xf32>
            %148 = spirv.Select %140, %147, %119 : vector<4xi1>, vector<4xf32>
            %149 = spirv.IAdd %85, %cst1_i32 : i32
            %cst0_i32_40 = spirv.Constant 0 : i32
            %cst0_i32_41 = spirv.Constant 0 : i32
            %cst1_i32_42 = spirv.Constant 1 : i32
            %150 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_40, %149] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %151 = spirv.Load "StorageBuffer" %150 : f16
            %152 = spirv.FConvert %151 : f16 to f32
            %153 = spirv.CompositeConstruct %152, %152, %152, %152 : (f32, f32, f32, f32) -> vector<4xf32>
            %154 = spirv.FMul %139, %153 : vector<4xf32>
            %155 = spirv.FAdd %126, %154 : vector<4xf32>
            %156 = spirv.Select %140, %155, %126 : vector<4xi1>, vector<4xf32>
            %157 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %102, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %100] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %157, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %157, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %158 = spirv.Load "Function" %157 : f16
            %159 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %107, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %105] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %159, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %159, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %160 = spirv.Load "Function" %159 : f16
            %161 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %135, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %133] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %161, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %161, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %162 = spirv.Load "Function" %161 : f16
            %163 = spirv.IAdd %88, %15 : i32
            %164 = spirv.LogicalAnd %91, %17 : i1
            %165 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %164, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %163] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %165, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %165, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %166 = spirv.Load "Function" %165 : f16
            %167 = spirv.CompositeConstruct %158, %160, %162, %166 : (f16, f16, f16, f16) -> vector<4xf16>
            %168 = spirv.FConvert %167 : vector<4xf16> to vector<4xf32>
            %169 = spirv.CompositeConstruct %102, %107, %135, %164 : (i1, i1, i1, i1) -> vector<4xi1>
            %170 = spirv.IAdd %84, %cst2_i32 : i32
            %cst0_i32_43 = spirv.Constant 0 : i32
            %cst0_i32_44 = spirv.Constant 0 : i32
            %cst1_i32_45 = spirv.Constant 1 : i32
            %171 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_43, %170] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %172 = spirv.Load "StorageBuffer" %171 : f16
            %173 = spirv.FConvert %172 : f16 to f32
            %174 = spirv.CompositeConstruct %173, %173, %173, %173 : (f32, f32, f32, f32) -> vector<4xf32>
            %175 = spirv.FMul %168, %174 : vector<4xf32>
            %176 = spirv.FAdd %148, %175 : vector<4xf32>
            %177 = spirv.Select %169, %176, %148 : vector<4xi1>, vector<4xf32>
            %178 = spirv.IAdd %85, %cst2_i32 : i32
            %cst0_i32_46 = spirv.Constant 0 : i32
            %cst0_i32_47 = spirv.Constant 0 : i32
            %cst1_i32_48 = spirv.Constant 1 : i32
            %179 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_46, %178] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %180 = spirv.Load "StorageBuffer" %179 : f16
            %181 = spirv.FConvert %180 : f16 to f32
            %182 = spirv.CompositeConstruct %181, %181, %181, %181 : (f32, f32, f32, f32) -> vector<4xf32>
            %183 = spirv.FMul %168, %182 : vector<4xf32>
            %184 = spirv.FAdd %156, %183 : vector<4xf32>
            %185 = spirv.Select %169, %184, %156 : vector<4xi1>, vector<4xf32>
            %186 = spirv.IMul %3, %cst960_i32 : i32
            %187 = spirv.IAdd %82, %186 : i32
            %188 = spirv.IAdd %187, %89 : i32
            %189 = spirv.LogicalAnd %13, %92 : i1
            %190 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %189, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %188] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %190, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %190, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %191 = spirv.Load "Function" %190 : f16
            %192 = spirv.IAdd %187, %6 : i32
            %193 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %14, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %192] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %193, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %193, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %194 = spirv.Load "Function" %193 : f16
            %195 = spirv.IAdd %187, %9 : i32
            %196 = spirv.LogicalAnd %13, %101 : i1
            %197 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %196, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %195] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %197, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %197, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %198 = spirv.Load "Function" %197 : f16
            %199 = spirv.IAdd %187, %10 : i32
            %200 = spirv.LogicalAnd %13, %106 : i1
            %201 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %200, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %199] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %201, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %201, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %202 = spirv.Load "Function" %201 : f16
            %203 = spirv.CompositeConstruct %191, %194, %198, %202 : (f16, f16, f16, f16) -> vector<4xf16>
            %204 = spirv.FConvert %203 : vector<4xf16> to vector<4xf32>
            %205 = spirv.CompositeConstruct %189, %14, %196, %200 : (i1, i1, i1, i1) -> vector<4xi1>
            %206 = spirv.IAdd %84, %cst3_i32 : i32
            %cst0_i32_49 = spirv.Constant 0 : i32
            %cst0_i32_50 = spirv.Constant 0 : i32
            %cst1_i32_51 = spirv.Constant 1 : i32
            %207 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_49, %206] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %208 = spirv.Load "StorageBuffer" %207 : f16
            %209 = spirv.FConvert %208 : f16 to f32
            %210 = spirv.CompositeConstruct %209, %209, %209, %209 : (f32, f32, f32, f32) -> vector<4xf32>
            %211 = spirv.FMul %204, %210 : vector<4xf32>
            %212 = spirv.FAdd %177, %211 : vector<4xf32>
            %213 = spirv.Select %205, %212, %177 : vector<4xi1>, vector<4xf32>
            %214 = spirv.IAdd %85, %cst3_i32 : i32
            %cst0_i32_52 = spirv.Constant 0 : i32
            %cst0_i32_53 = spirv.Constant 0 : i32
            %cst1_i32_54 = spirv.Constant 1 : i32
            %215 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_52, %214] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %216 = spirv.Load "StorageBuffer" %215 : f16
            %217 = spirv.FConvert %216 : f16 to f32
            %218 = spirv.CompositeConstruct %217, %217, %217, %217 : (f32, f32, f32, f32) -> vector<4xf32>
            %219 = spirv.FMul %204, %218 : vector<4xf32>
            %220 = spirv.FAdd %185, %219 : vector<4xf32>
            %221 = spirv.Select %205, %220, %185 : vector<4xi1>, vector<4xf32>
            %222 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %14, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %192] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %222, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %222, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %223 = spirv.Load "Function" %222 : f16
            %224 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %196, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %195] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %224, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %224, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %225 = spirv.Load "Function" %224 : f16
            %226 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %200, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %199] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %226, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %226, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %227 = spirv.Load "Function" %226 : f16
            %228 = spirv.IAdd %187, %11 : i32
            %229 = spirv.LogicalAnd %13, %134 : i1
            %230 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %229, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %228] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %230, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %230, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %231 = spirv.Load "Function" %230 : f16
            %232 = spirv.CompositeConstruct %223, %225, %227, %231 : (f16, f16, f16, f16) -> vector<4xf16>
            %233 = spirv.FConvert %232 : vector<4xf16> to vector<4xf32>
            %234 = spirv.CompositeConstruct %14, %196, %200, %229 : (i1, i1, i1, i1) -> vector<4xi1>
            %235 = spirv.IAdd %84, %cst4_i32 : i32
            %cst0_i32_55 = spirv.Constant 0 : i32
            %cst0_i32_56 = spirv.Constant 0 : i32
            %cst1_i32_57 = spirv.Constant 1 : i32
            %236 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_55, %235] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %237 = spirv.Load "StorageBuffer" %236 : f16
            %238 = spirv.FConvert %237 : f16 to f32
            %239 = spirv.CompositeConstruct %238, %238, %238, %238 : (f32, f32, f32, f32) -> vector<4xf32>
            %240 = spirv.FMul %233, %239 : vector<4xf32>
            %241 = spirv.FAdd %213, %240 : vector<4xf32>
            %242 = spirv.Select %234, %241, %213 : vector<4xi1>, vector<4xf32>
            %243 = spirv.IAdd %85, %cst4_i32 : i32
            %cst0_i32_58 = spirv.Constant 0 : i32
            %cst0_i32_59 = spirv.Constant 0 : i32
            %cst1_i32_60 = spirv.Constant 1 : i32
            %244 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_58, %243] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %245 = spirv.Load "StorageBuffer" %244 : f16
            %246 = spirv.FConvert %245 : f16 to f32
            %247 = spirv.CompositeConstruct %246, %246, %246, %246 : (f32, f32, f32, f32) -> vector<4xf32>
            %248 = spirv.FMul %233, %247 : vector<4xf32>
            %249 = spirv.FAdd %221, %248 : vector<4xf32>
            %250 = spirv.Select %234, %249, %221 : vector<4xi1>, vector<4xf32>
            %251 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %196, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %195] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %251, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %251, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %252 = spirv.Load "Function" %251 : f16
            %253 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %200, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %199] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %253, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %253, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %254 = spirv.Load "Function" %253 : f16
            %255 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %229, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %228] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %255, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %255, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %256 = spirv.Load "Function" %255 : f16
            %257 = spirv.IAdd %187, %15 : i32
            %258 = spirv.LogicalAnd %13, %17 : i1
            %259 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %258, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %257] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %259, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %259, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %260 = spirv.Load "Function" %259 : f16
            %261 = spirv.CompositeConstruct %252, %254, %256, %260 : (f16, f16, f16, f16) -> vector<4xf16>
            %262 = spirv.FConvert %261 : vector<4xf16> to vector<4xf32>
            %263 = spirv.CompositeConstruct %196, %200, %229, %258 : (i1, i1, i1, i1) -> vector<4xi1>
            %264 = spirv.IAdd %84, %cst5_i32 : i32
            %cst0_i32_61 = spirv.Constant 0 : i32
            %cst0_i32_62 = spirv.Constant 0 : i32
            %cst1_i32_63 = spirv.Constant 1 : i32
            %265 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_61, %264] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %266 = spirv.Load "StorageBuffer" %265 : f16
            %267 = spirv.FConvert %266 : f16 to f32
            %268 = spirv.CompositeConstruct %267, %267, %267, %267 : (f32, f32, f32, f32) -> vector<4xf32>
            %269 = spirv.FMul %262, %268 : vector<4xf32>
            %270 = spirv.FAdd %242, %269 : vector<4xf32>
            %271 = spirv.Select %263, %270, %242 : vector<4xi1>, vector<4xf32>
            %272 = spirv.IAdd %85, %cst5_i32 : i32
            %cst0_i32_64 = spirv.Constant 0 : i32
            %cst0_i32_65 = spirv.Constant 0 : i32
            %cst1_i32_66 = spirv.Constant 1 : i32
            %273 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_64, %272] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %274 = spirv.Load "StorageBuffer" %273 : f16
            %275 = spirv.FConvert %274 : f16 to f32
            %276 = spirv.CompositeConstruct %275, %275, %275, %275 : (f32, f32, f32, f32) -> vector<4xf32>
            %277 = spirv.FMul %262, %276 : vector<4xf32>
            %278 = spirv.FAdd %250, %277 : vector<4xf32>
            %279 = spirv.Select %263, %278, %250 : vector<4xi1>, vector<4xf32>
            %280 = spirv.IAdd %3, %cst1_i32 : i32
            %281 = spirv.IMul %280, %cst960_i32 : i32
            %282 = spirv.IAdd %82, %281 : i32
            %283 = spirv.IAdd %282, %89 : i32
            %284 = spirv.ULessThan %280, %cst540_i32 : i32
            %285 = spirv.LogicalAnd %284, %92 : i1
            %286 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %285, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %283] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %286, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %286, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %287 = spirv.Load "Function" %286 : f16
            %288 = spirv.IAdd %282, %6 : i32
            %289 = spirv.LogicalAnd %284, %12 : i1
            %290 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %289, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %288] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %290, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %290, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %291 = spirv.Load "Function" %290 : f16
            %292 = spirv.IAdd %282, %9 : i32
            %293 = spirv.LogicalAnd %284, %101 : i1
            %294 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %293, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %292] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %294, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %294, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %295 = spirv.Load "Function" %294 : f16
            %296 = spirv.IAdd %282, %10 : i32
            %297 = spirv.LogicalAnd %284, %106 : i1
            %298 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %297, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %296] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %298, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %298, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %299 = spirv.Load "Function" %298 : f16
            %300 = spirv.CompositeConstruct %287, %291, %295, %299 : (f16, f16, f16, f16) -> vector<4xf16>
            %301 = spirv.FConvert %300 : vector<4xf16> to vector<4xf32>
            %302 = spirv.CompositeConstruct %285, %289, %293, %297 : (i1, i1, i1, i1) -> vector<4xi1>
            %303 = spirv.IAdd %84, %cst6_i32 : i32
            %cst0_i32_67 = spirv.Constant 0 : i32
            %cst0_i32_68 = spirv.Constant 0 : i32
            %cst1_i32_69 = spirv.Constant 1 : i32
            %304 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_67, %303] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %305 = spirv.Load "StorageBuffer" %304 : f16
            %306 = spirv.FConvert %305 : f16 to f32
            %307 = spirv.CompositeConstruct %306, %306, %306, %306 : (f32, f32, f32, f32) -> vector<4xf32>
            %308 = spirv.FMul %301, %307 : vector<4xf32>
            %309 = spirv.FAdd %271, %308 : vector<4xf32>
            %310 = spirv.Select %302, %309, %271 : vector<4xi1>, vector<4xf32>
            %311 = spirv.IAdd %85, %cst6_i32 : i32
            %cst0_i32_70 = spirv.Constant 0 : i32
            %cst0_i32_71 = spirv.Constant 0 : i32
            %cst1_i32_72 = spirv.Constant 1 : i32
            %312 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_70, %311] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %313 = spirv.Load "StorageBuffer" %312 : f16
            %314 = spirv.FConvert %313 : f16 to f32
            %315 = spirv.CompositeConstruct %314, %314, %314, %314 : (f32, f32, f32, f32) -> vector<4xf32>
            %316 = spirv.FMul %301, %315 : vector<4xf32>
            %317 = spirv.FAdd %279, %316 : vector<4xf32>
            %318 = spirv.Select %302, %317, %279 : vector<4xi1>, vector<4xf32>
            %319 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %289, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %288] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %319, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %319, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %320 = spirv.Load "Function" %319 : f16
            %321 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %293, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %292] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %321, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %321, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %322 = spirv.Load "Function" %321 : f16
            %323 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %297, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %296] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %323, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %323, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %324 = spirv.Load "Function" %323 : f16
            %325 = spirv.IAdd %282, %11 : i32
            %326 = spirv.LogicalAnd %284, %134 : i1
            %327 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %326, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %325] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %327, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %327, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %328 = spirv.Load "Function" %327 : f16
            %329 = spirv.CompositeConstruct %320, %322, %324, %328 : (f16, f16, f16, f16) -> vector<4xf16>
            %330 = spirv.FConvert %329 : vector<4xf16> to vector<4xf32>
            %331 = spirv.CompositeConstruct %289, %293, %297, %326 : (i1, i1, i1, i1) -> vector<4xi1>
            %332 = spirv.IAdd %84, %cst7_i32 : i32
            %cst0_i32_73 = spirv.Constant 0 : i32
            %cst0_i32_74 = spirv.Constant 0 : i32
            %cst1_i32_75 = spirv.Constant 1 : i32
            %333 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_73, %332] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %334 = spirv.Load "StorageBuffer" %333 : f16
            %335 = spirv.FConvert %334 : f16 to f32
            %336 = spirv.CompositeConstruct %335, %335, %335, %335 : (f32, f32, f32, f32) -> vector<4xf32>
            %337 = spirv.FMul %330, %336 : vector<4xf32>
            %338 = spirv.FAdd %310, %337 : vector<4xf32>
            %339 = spirv.Select %331, %338, %310 : vector<4xi1>, vector<4xf32>
            %340 = spirv.IAdd %85, %cst7_i32 : i32
            %cst0_i32_76 = spirv.Constant 0 : i32
            %cst0_i32_77 = spirv.Constant 0 : i32
            %cst1_i32_78 = spirv.Constant 1 : i32
            %341 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_76, %340] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %342 = spirv.Load "StorageBuffer" %341 : f16
            %343 = spirv.FConvert %342 : f16 to f32
            %344 = spirv.CompositeConstruct %343, %343, %343, %343 : (f32, f32, f32, f32) -> vector<4xf32>
            %345 = spirv.FMul %330, %344 : vector<4xf32>
            %346 = spirv.FAdd %318, %345 : vector<4xf32>
            %347 = spirv.Select %331, %346, %318 : vector<4xi1>, vector<4xf32>
            %348 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %293, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %292] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %348, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %348, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %349 = spirv.Load "Function" %348 : f16
            %350 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %297, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %296] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %350, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %350, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %351 = spirv.Load "Function" %350 : f16
            %352 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %326, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %325] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %352, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %352, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %353 = spirv.Load "Function" %352 : f16
            %354 = spirv.IAdd %282, %15 : i32
            %355 = spirv.LogicalAnd %284, %17 : i1
            %356 = spirv.Variable : !spirv.ptr<f16, Function>
            spirv.mlir.selection {
              spirv.BranchConditional %355, ^bb1, ^bb2
            ^bb1:  // pred: ^bb0
              %cst0_i32_85 = spirv.Constant 0 : i32
              %cst0_i32_86 = spirv.Constant 0 : i32
              %cst1_i32_87 = spirv.Constant 1 : i32
              %378 = spirv.AccessChain %conv_arg_0_addr[%cst0_i32_85, %354] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
              %379 = spirv.Load "StorageBuffer" %378 : f16
              spirv.Store "Function" %356, %379 : f16
              spirv.Branch ^bb3
            ^bb2:  // pred: ^bb0
              spirv.Store "Function" %356, %cst_f16 : f16
              spirv.Branch ^bb3
            ^bb3:  // 2 preds: ^bb1, ^bb2
              spirv.mlir.merge
            }
            %357 = spirv.Load "Function" %356 : f16
            %358 = spirv.CompositeConstruct %349, %351, %353, %357 : (f16, f16, f16, f16) -> vector<4xf16>
            %359 = spirv.FConvert %358 : vector<4xf16> to vector<4xf32>
            %360 = spirv.CompositeConstruct %293, %297, %326, %355 : (i1, i1, i1, i1) -> vector<4xi1>
            %361 = spirv.IAdd %84, %cst8_i32 : i32
            %cst0_i32_79 = spirv.Constant 0 : i32
            %cst0_i32_80 = spirv.Constant 0 : i32
            %cst1_i32_81 = spirv.Constant 1 : i32
            %362 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_79, %361] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %363 = spirv.Load "StorageBuffer" %362 : f16
            %364 = spirv.FConvert %363 : f16 to f32
            %365 = spirv.CompositeConstruct %364, %364, %364, %364 : (f32, f32, f32, f32) -> vector<4xf32>
            %366 = spirv.FMul %359, %365 : vector<4xf32>
            %367 = spirv.FAdd %339, %366 : vector<4xf32>
            %368 = spirv.Select %360, %367, %339 : vector<4xi1>, vector<4xf32>
            %369 = spirv.IAdd %85, %cst8_i32 : i32
            %cst0_i32_82 = spirv.Constant 0 : i32
            %cst0_i32_83 = spirv.Constant 0 : i32
            %cst1_i32_84 = spirv.Constant 1 : i32
            %370 = spirv.AccessChain %conv_arg_1_addr[%cst0_i32_82, %369] : !spirv.ptr<!spirv.struct<(!spirv.array<36864 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
            %371 = spirv.Load "StorageBuffer" %370 : f16
            %372 = spirv.FConvert %371 : f16 to f32
            %373 = spirv.CompositeConstruct %372, %372, %372, %372 : (f32, f32, f32, f32) -> vector<4xf32>
            %374 = spirv.FMul %359, %373 : vector<4xf32>
            %375 = spirv.FAdd %347, %374 : vector<4xf32>
            %376 = spirv.Select %360, %375, %347 : vector<4xi1>, vector<4xf32>
            spirv.Store "Function" %74, %368 : vector<4xf32>
            spirv.Store "Function" %75, %376 : vector<4xf32>
            %377 = spirv.IAdd %78, %cst1_i32 : i32
            spirv.Branch ^bb1(%377, %368, %376 : i32, vector<4xf32>, vector<4xf32>)
          ^bb3:  // pred: ^bb1
            spirv.mlir.merge
          }
          %76 = spirv.Load "Function" %75 : vector<4xf32>
          %77 = spirv.Load "Function" %74 : vector<4xf32>
          spirv.Store "Function" %25, %77 : vector<4xf32>
          spirv.Store "Function" %26, %76 : vector<4xf32>
          spirv.Branch ^bb3
        ^bb3:  // 2 preds: ^bb1, ^bb2
          spirv.mlir.merge
        }
        %27 = spirv.Load "Function" %26 : vector<4xf32>
        %28 = spirv.Load "Function" %25 : vector<4xf32>
        %29 = spirv.IMul %3, %cst960_i32 : i32
        %cst0_i32_1 = spirv.Constant 0 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst1_i32_3 = spirv.Constant 1 : i32
        %30 = spirv.AccessChain %conv_arg_2_addr[%cst0_i32_1, %7] : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %31 = spirv.Load "StorageBuffer" %30 : f16
        %32 = spirv.FConvert %31 : f16 to f32
        %33 = spirv.CompositeConstruct %32, %32, %32, %32 : (f32, f32, f32, f32) -> vector<4xf32>
        %34 = spirv.FAdd %28, %33 : vector<4xf32>
        %35 = spirv.FConvert %34 : vector<4xf32> to vector<4xf16>
        %36 = spirv.IMul %5, %cst1036800_i32 : i32
        %37 = spirv.IAdd %36, %29 : i32
        %38 = spirv.CompositeExtract %35[0 : i32] : vector<4xf16>
        %39 = spirv.IAdd %37, %6 : i32
        %cst0_i32_4 = spirv.Constant 0 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst1_i32_6 = spirv.Constant 1 : i32
        %40 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_4, %39] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %40, %38 : f16
        %41 = spirv.CompositeExtract %35[1 : i32] : vector<4xf16>
        %42 = spirv.IAdd %37, %9 : i32
        %cst0_i32_7 = spirv.Constant 0 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst1_i32_9 = spirv.Constant 1 : i32
        %43 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_7, %42] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %43, %41 : f16
        %44 = spirv.CompositeExtract %35[2 : i32] : vector<4xf16>
        %45 = spirv.IAdd %37, %10 : i32
        %cst0_i32_10 = spirv.Constant 0 : i32
        %cst0_i32_11 = spirv.Constant 0 : i32
        %cst1_i32_12 = spirv.Constant 1 : i32
        %46 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_10, %45] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %46, %44 : f16
        %47 = spirv.CompositeExtract %35[3 : i32] : vector<4xf16>
        %48 = spirv.IAdd %37, %11 : i32
        %cst0_i32_13 = spirv.Constant 0 : i32
        %cst0_i32_14 = spirv.Constant 0 : i32
        %cst1_i32_15 = spirv.Constant 1 : i32
        %49 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_13, %48] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %49, %47 : f16
        %cst0_i32_16 = spirv.Constant 0 : i32
        %cst0_i32_17 = spirv.Constant 0 : i32
        %cst1_i32_18 = spirv.Constant 1 : i32
        %50 = spirv.AccessChain %conv_arg_2_addr[%cst0_i32_16, %8] : !spirv.ptr<!spirv.struct<(!spirv.array<64 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        %51 = spirv.Load "StorageBuffer" %50 : f16
        %52 = spirv.FConvert %51 : f16 to f32
        %53 = spirv.CompositeConstruct %52, %52, %52, %52 : (f32, f32, f32, f32) -> vector<4xf32>
        %54 = spirv.FAdd %27, %53 : vector<4xf32>
        %55 = spirv.FConvert %54 : vector<4xf32> to vector<4xf16>
        %56 = spirv.IMul %8, %cst518400_i32 : i32
        %57 = spirv.IAdd %56, %29 : i32
        %58 = spirv.CompositeExtract %55[0 : i32] : vector<4xf16>
        %59 = spirv.IAdd %57, %6 : i32
        %cst0_i32_19 = spirv.Constant 0 : i32
        %cst0_i32_20 = spirv.Constant 0 : i32
        %cst1_i32_21 = spirv.Constant 1 : i32
        %60 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_19, %59] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %60, %58 : f16
        %61 = spirv.CompositeExtract %55[1 : i32] : vector<4xf16>
        %62 = spirv.IAdd %57, %9 : i32
        %cst0_i32_22 = spirv.Constant 0 : i32
        %cst0_i32_23 = spirv.Constant 0 : i32
        %cst1_i32_24 = spirv.Constant 1 : i32
        %63 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_22, %62] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %63, %61 : f16
        %64 = spirv.CompositeExtract %55[2 : i32] : vector<4xf16>
        %65 = spirv.IAdd %57, %10 : i32
        %cst0_i32_25 = spirv.Constant 0 : i32
        %cst0_i32_26 = spirv.Constant 0 : i32
        %cst1_i32_27 = spirv.Constant 1 : i32
        %66 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_25, %65] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %66, %64 : f16
        %67 = spirv.CompositeExtract %55[3 : i32] : vector<4xf16>
        %68 = spirv.IAdd %57, %11 : i32
        %cst0_i32_28 = spirv.Constant 0 : i32
        %cst0_i32_29 = spirv.Constant 0 : i32
        %cst1_i32_30 = spirv.Constant 1 : i32
        %69 = spirv.AccessChain %conv_arg_3_addr[%cst0_i32_28, %68] : !spirv.ptr<!spirv.struct<(!spirv.array<33177600 x f16, stride=2> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f16, StorageBuffer>
        spirv.Store "StorageBuffer" %69, %67 : f16
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @conv, @__builtin__GlobalInvocationId__, @__builtin__WorkgroupId__
    spirv.ExecutionMode @conv "LocalSize", 16, 8, 1
  }
  gpu.module @span_c64_gpu {
    gpu.func @conv(%arg0: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>, %arg1: memref<36864xf16, #spirv.storage_class<StorageBuffer>>, %arg2: memref<64xf16, #spirv.storage_class<StorageBuffer>>, %arg3: memref<33177600xf16, #spirv.storage_class<StorageBuffer>>) kernel attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16, 8, 1]>} {
      %c1036800 = arith.constant 1036800 : index
      %c1152 = arith.constant 1152 : index
      %c8 = arith.constant 8 : index
      %c7 = arith.constant 7 : index
      %c6 = arith.constant 6 : index
      %c5 = arith.constant 5 : index
      %c-1 = arith.constant -1 : index
      %c9 = arith.constant 9 : index
      %c518400 = arith.constant 518400 : index
      %c64 = arith.constant 64 : index
      %c576 = arith.constant 576 : index
      %cst = arith.constant 0.000000e+00 : f16
      %cst_0 = arith.constant dense<0.000000e+00> : vector<4xf32>
      %c539 = arith.constant 539 : index
      %c540 = arith.constant 540 : index
      %c960 = arith.constant 960 : index
      %c3 = arith.constant 3 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c4 = arith.constant 4 : index
      %global_id_x = gpu.global_id x
      %global_id_y = gpu.global_id y
      %block_id_z = gpu.block_id z
      %0 = arith.muli %global_id_x, %c4 : index
      %1 = arith.muli %block_id_z, %c2 : index
      %2 = arith.addi %1, %c1 : index
      %3 = arith.addi %0, %c1 : index
      %4 = arith.addi %0, %c2 : index
      %5 = arith.addi %0, %c3 : index
      %6 = arith.cmpi ult, %0, %c960 : index
      %7 = arith.cmpi ult, %global_id_y, %c540 : index
      %8 = arith.andi %6, %7 : i1
      scf.if %8 {
        %9 = arith.addi %0, %c4 : index
        %10 = arith.cmpi ugt, %0, %c0 : index
        %11 = arith.cmpi ult, %9, %c960 : index
        %12 = arith.andi %10, %11 : i1
        %13 = arith.cmpi ugt, %global_id_y, %c0 : index
        %14 = arith.cmpi ult, %global_id_y, %c539 : index
        %15 = arith.andi %13, %14 : i1
        %16 = arith.andi %12, %15 : i1
        %17 = arith.muli %block_id_z, %c1152 : index
        %18 = arith.muli %2, %c576 : index
        %19:2 = scf.if %16 -> (vector<4xf32>, vector<4xf32>) {
          %51:2 = scf.for %arg4 = %c0 to %c64 step %c1 iter_args(%arg5 = %cst_0, %arg6 = %cst_0) -> (vector<4xf32>, vector<4xf32>) {
            %52 = arith.muli %arg4, %c518400 : index
            %53 = arith.muli %arg4, %c9 : index
            %54 = arith.addi %17, %53 : index
            %55 = arith.addi %18, %53 : index
            %56 = arith.addi %global_id_y, %c-1 : index
            %57 = arith.muli %56, %c960 : index
            %58 = arith.addi %52, %57 : index
            %59 = arith.addi %0, %c-1 : index
            %60 = arith.addi %58, %59 : index
            %61 = memref.load %arg0[%60] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %62 = arith.addi %58, %0 : index
            %63 = memref.load %arg0[%62] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %64 = arith.addi %58, %3 : index
            %65 = memref.load %arg0[%64] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %66 = arith.addi %58, %4 : index
            %67 = memref.load %arg0[%66] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %68 = spirv.CompositeConstruct %61, %63, %65, %67 : (f16, f16, f16, f16) -> vector<4xf16>
            %69 = arith.extf %68 : vector<4xf16> to vector<4xf32>
            %70 = memref.load %arg1[%54] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %71 = arith.extf %70 : f16 to f32
            %72 = spirv.CompositeConstruct %71, %71, %71, %71 : (f32, f32, f32, f32) -> vector<4xf32>
            %73 = arith.mulf %69, %72 : vector<4xf32>
            %74 = arith.addf %arg5, %73 : vector<4xf32>
            %75 = memref.load %arg1[%55] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %76 = arith.extf %75 : f16 to f32
            %77 = spirv.CompositeConstruct %76, %76, %76, %76 : (f32, f32, f32, f32) -> vector<4xf32>
            %78 = arith.mulf %69, %77 : vector<4xf32>
            %79 = arith.addf %arg6, %78 : vector<4xf32>
            %80 = arith.addi %58, %5 : index
            %81 = memref.load %arg0[%80] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %82 = spirv.CompositeConstruct %63, %65, %67, %81 : (f16, f16, f16, f16) -> vector<4xf16>
            %83 = arith.extf %82 : vector<4xf16> to vector<4xf32>
            %84 = arith.addi %54, %c1 : index
            %85 = memref.load %arg1[%84] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %86 = arith.extf %85 : f16 to f32
            %87 = spirv.CompositeConstruct %86, %86, %86, %86 : (f32, f32, f32, f32) -> vector<4xf32>
            %88 = arith.mulf %83, %87 : vector<4xf32>
            %89 = arith.addf %74, %88 : vector<4xf32>
            %90 = arith.addi %55, %c1 : index
            %91 = memref.load %arg1[%90] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %92 = arith.extf %91 : f16 to f32
            %93 = spirv.CompositeConstruct %92, %92, %92, %92 : (f32, f32, f32, f32) -> vector<4xf32>
            %94 = arith.mulf %83, %93 : vector<4xf32>
            %95 = arith.addf %79, %94 : vector<4xf32>
            %96 = arith.addi %58, %9 : index
            %97 = memref.load %arg0[%96] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %98 = spirv.CompositeConstruct %65, %67, %81, %97 : (f16, f16, f16, f16) -> vector<4xf16>
            %99 = arith.extf %98 : vector<4xf16> to vector<4xf32>
            %100 = arith.addi %54, %c2 : index
            %101 = memref.load %arg1[%100] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %102 = arith.extf %101 : f16 to f32
            %103 = spirv.CompositeConstruct %102, %102, %102, %102 : (f32, f32, f32, f32) -> vector<4xf32>
            %104 = arith.mulf %99, %103 : vector<4xf32>
            %105 = arith.addf %89, %104 : vector<4xf32>
            %106 = arith.addi %55, %c2 : index
            %107 = memref.load %arg1[%106] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %108 = arith.extf %107 : f16 to f32
            %109 = spirv.CompositeConstruct %108, %108, %108, %108 : (f32, f32, f32, f32) -> vector<4xf32>
            %110 = arith.mulf %99, %109 : vector<4xf32>
            %111 = arith.addf %95, %110 : vector<4xf32>
            %112 = arith.muli %global_id_y, %c960 : index
            %113 = arith.addi %52, %112 : index
            %114 = arith.addi %113, %59 : index
            %115 = memref.load %arg0[%114] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %116 = arith.addi %113, %0 : index
            %117 = memref.load %arg0[%116] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %118 = arith.addi %113, %3 : index
            %119 = memref.load %arg0[%118] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %120 = arith.addi %113, %4 : index
            %121 = memref.load %arg0[%120] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %122 = spirv.CompositeConstruct %115, %117, %119, %121 : (f16, f16, f16, f16) -> vector<4xf16>
            %123 = arith.extf %122 : vector<4xf16> to vector<4xf32>
            %124 = arith.addi %54, %c3 : index
            %125 = memref.load %arg1[%124] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %126 = arith.extf %125 : f16 to f32
            %127 = spirv.CompositeConstruct %126, %126, %126, %126 : (f32, f32, f32, f32) -> vector<4xf32>
            %128 = arith.mulf %123, %127 : vector<4xf32>
            %129 = arith.addf %105, %128 : vector<4xf32>
            %130 = arith.addi %55, %c3 : index
            %131 = memref.load %arg1[%130] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %132 = arith.extf %131 : f16 to f32
            %133 = spirv.CompositeConstruct %132, %132, %132, %132 : (f32, f32, f32, f32) -> vector<4xf32>
            %134 = arith.mulf %123, %133 : vector<4xf32>
            %135 = arith.addf %111, %134 : vector<4xf32>
            %136 = arith.addi %113, %5 : index
            %137 = memref.load %arg0[%136] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %138 = spirv.CompositeConstruct %117, %119, %121, %137 : (f16, f16, f16, f16) -> vector<4xf16>
            %139 = arith.extf %138 : vector<4xf16> to vector<4xf32>
            %140 = arith.addi %54, %c4 : index
            %141 = memref.load %arg1[%140] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %142 = arith.extf %141 : f16 to f32
            %143 = spirv.CompositeConstruct %142, %142, %142, %142 : (f32, f32, f32, f32) -> vector<4xf32>
            %144 = arith.mulf %139, %143 : vector<4xf32>
            %145 = arith.addf %129, %144 : vector<4xf32>
            %146 = arith.addi %55, %c4 : index
            %147 = memref.load %arg1[%146] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %148 = arith.extf %147 : f16 to f32
            %149 = spirv.CompositeConstruct %148, %148, %148, %148 : (f32, f32, f32, f32) -> vector<4xf32>
            %150 = arith.mulf %139, %149 : vector<4xf32>
            %151 = arith.addf %135, %150 : vector<4xf32>
            %152 = arith.addi %113, %9 : index
            %153 = memref.load %arg0[%152] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %154 = spirv.CompositeConstruct %119, %121, %137, %153 : (f16, f16, f16, f16) -> vector<4xf16>
            %155 = arith.extf %154 : vector<4xf16> to vector<4xf32>
            %156 = arith.addi %54, %c5 : index
            %157 = memref.load %arg1[%156] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %158 = arith.extf %157 : f16 to f32
            %159 = spirv.CompositeConstruct %158, %158, %158, %158 : (f32, f32, f32, f32) -> vector<4xf32>
            %160 = arith.mulf %155, %159 : vector<4xf32>
            %161 = arith.addf %145, %160 : vector<4xf32>
            %162 = arith.addi %55, %c5 : index
            %163 = memref.load %arg1[%162] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %164 = arith.extf %163 : f16 to f32
            %165 = spirv.CompositeConstruct %164, %164, %164, %164 : (f32, f32, f32, f32) -> vector<4xf32>
            %166 = arith.mulf %155, %165 : vector<4xf32>
            %167 = arith.addf %151, %166 : vector<4xf32>
            %168 = arith.addi %global_id_y, %c1 : index
            %169 = arith.muli %168, %c960 : index
            %170 = arith.addi %52, %169 : index
            %171 = arith.addi %170, %59 : index
            %172 = memref.load %arg0[%171] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %173 = arith.addi %170, %0 : index
            %174 = memref.load %arg0[%173] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %175 = arith.addi %170, %3 : index
            %176 = memref.load %arg0[%175] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %177 = arith.addi %170, %4 : index
            %178 = memref.load %arg0[%177] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %179 = spirv.CompositeConstruct %172, %174, %176, %178 : (f16, f16, f16, f16) -> vector<4xf16>
            %180 = arith.extf %179 : vector<4xf16> to vector<4xf32>
            %181 = arith.addi %54, %c6 : index
            %182 = memref.load %arg1[%181] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %183 = arith.extf %182 : f16 to f32
            %184 = spirv.CompositeConstruct %183, %183, %183, %183 : (f32, f32, f32, f32) -> vector<4xf32>
            %185 = arith.mulf %180, %184 : vector<4xf32>
            %186 = arith.addf %161, %185 : vector<4xf32>
            %187 = arith.addi %55, %c6 : index
            %188 = memref.load %arg1[%187] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %189 = arith.extf %188 : f16 to f32
            %190 = spirv.CompositeConstruct %189, %189, %189, %189 : (f32, f32, f32, f32) -> vector<4xf32>
            %191 = arith.mulf %180, %190 : vector<4xf32>
            %192 = arith.addf %167, %191 : vector<4xf32>
            %193 = arith.addi %170, %5 : index
            %194 = memref.load %arg0[%193] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %195 = spirv.CompositeConstruct %174, %176, %178, %194 : (f16, f16, f16, f16) -> vector<4xf16>
            %196 = arith.extf %195 : vector<4xf16> to vector<4xf32>
            %197 = arith.addi %54, %c7 : index
            %198 = memref.load %arg1[%197] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %199 = arith.extf %198 : f16 to f32
            %200 = spirv.CompositeConstruct %199, %199, %199, %199 : (f32, f32, f32, f32) -> vector<4xf32>
            %201 = arith.mulf %196, %200 : vector<4xf32>
            %202 = arith.addf %186, %201 : vector<4xf32>
            %203 = arith.addi %55, %c7 : index
            %204 = memref.load %arg1[%203] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %205 = arith.extf %204 : f16 to f32
            %206 = spirv.CompositeConstruct %205, %205, %205, %205 : (f32, f32, f32, f32) -> vector<4xf32>
            %207 = arith.mulf %196, %206 : vector<4xf32>
            %208 = arith.addf %192, %207 : vector<4xf32>
            %209 = arith.addi %170, %9 : index
            %210 = memref.load %arg0[%209] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
            %211 = spirv.CompositeConstruct %176, %178, %194, %210 : (f16, f16, f16, f16) -> vector<4xf16>
            %212 = arith.extf %211 : vector<4xf16> to vector<4xf32>
            %213 = arith.addi %54, %c8 : index
            %214 = memref.load %arg1[%213] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %215 = arith.extf %214 : f16 to f32
            %216 = spirv.CompositeConstruct %215, %215, %215, %215 : (f32, f32, f32, f32) -> vector<4xf32>
            %217 = arith.mulf %212, %216 : vector<4xf32>
            %218 = arith.addf %202, %217 : vector<4xf32>
            %219 = arith.addi %55, %c8 : index
            %220 = memref.load %arg1[%219] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %221 = arith.extf %220 : f16 to f32
            %222 = spirv.CompositeConstruct %221, %221, %221, %221 : (f32, f32, f32, f32) -> vector<4xf32>
            %223 = arith.mulf %212, %222 : vector<4xf32>
            %224 = arith.addf %208, %223 : vector<4xf32>
            scf.yield %218, %224 : vector<4xf32>, vector<4xf32>
          }
          scf.yield %51#0, %51#1 : vector<4xf32>, vector<4xf32>
        } else {
          %51:2 = scf.for %arg4 = %c0 to %c64 step %c1 iter_args(%arg5 = %cst_0, %arg6 = %cst_0) -> (vector<4xf32>, vector<4xf32>) {
            %52 = arith.muli %arg4, %c518400 : index
            %53 = arith.muli %arg4, %c9 : index
            %54 = arith.addi %17, %53 : index
            %55 = arith.addi %18, %53 : index
            %56 = arith.addi %global_id_y, %c-1 : index
            %57 = arith.muli %56, %c960 : index
            %58 = arith.addi %52, %57 : index
            %59 = arith.addi %0, %c-1 : index
            %60 = arith.addi %58, %59 : index
            %61 = arith.cmpi ult, %56, %c540 : index
            %62 = arith.cmpi ult, %59, %c960 : index
            %63 = arith.andi %61, %62 : i1
            %64 = scf.if %63 -> (f16) {
              %293 = memref.load %arg0[%60] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %65 = arith.addi %58, %0 : index
            %66 = arith.andi %61, %6 : i1
            %67 = scf.if %66 -> (f16) {
              %293 = memref.load %arg0[%65] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %68 = arith.addi %58, %3 : index
            %69 = arith.cmpi ult, %3, %c960 : index
            %70 = arith.andi %61, %69 : i1
            %71 = scf.if %70 -> (f16) {
              %293 = memref.load %arg0[%68] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %72 = arith.addi %58, %4 : index
            %73 = arith.cmpi ult, %4, %c960 : index
            %74 = arith.andi %61, %73 : i1
            %75 = scf.if %74 -> (f16) {
              %293 = memref.load %arg0[%72] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %76 = spirv.CompositeConstruct %64, %67, %71, %75 : (f16, f16, f16, f16) -> vector<4xf16>
            %77 = arith.extf %76 : vector<4xf16> to vector<4xf32>
            %78 = spirv.CompositeConstruct %63, %66, %70, %74 : (i1, i1, i1, i1) -> vector<4xi1>
            %79 = memref.load %arg1[%54] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %80 = arith.extf %79 : f16 to f32
            %81 = spirv.CompositeConstruct %80, %80, %80, %80 : (f32, f32, f32, f32) -> vector<4xf32>
            %82 = arith.mulf %77, %81 : vector<4xf32>
            %83 = arith.addf %arg5, %82 : vector<4xf32>
            %84 = arith.select %78, %83, %arg5 : vector<4xi1>, vector<4xf32>
            %85 = memref.load %arg1[%55] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %86 = arith.extf %85 : f16 to f32
            %87 = spirv.CompositeConstruct %86, %86, %86, %86 : (f32, f32, f32, f32) -> vector<4xf32>
            %88 = arith.mulf %77, %87 : vector<4xf32>
            %89 = arith.addf %arg6, %88 : vector<4xf32>
            %90 = arith.select %78, %89, %arg6 : vector<4xi1>, vector<4xf32>
            %91 = scf.if %66 -> (f16) {
              %293 = memref.load %arg0[%65] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %92 = scf.if %70 -> (f16) {
              %293 = memref.load %arg0[%68] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %93 = scf.if %74 -> (f16) {
              %293 = memref.load %arg0[%72] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %94 = arith.addi %58, %5 : index
            %95 = arith.cmpi ult, %5, %c960 : index
            %96 = arith.andi %61, %95 : i1
            %97 = scf.if %96 -> (f16) {
              %293 = memref.load %arg0[%94] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %98 = spirv.CompositeConstruct %91, %92, %93, %97 : (f16, f16, f16, f16) -> vector<4xf16>
            %99 = arith.extf %98 : vector<4xf16> to vector<4xf32>
            %100 = spirv.CompositeConstruct %66, %70, %74, %96 : (i1, i1, i1, i1) -> vector<4xi1>
            %101 = arith.addi %54, %c1 : index
            %102 = memref.load %arg1[%101] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %103 = arith.extf %102 : f16 to f32
            %104 = spirv.CompositeConstruct %103, %103, %103, %103 : (f32, f32, f32, f32) -> vector<4xf32>
            %105 = arith.mulf %99, %104 : vector<4xf32>
            %106 = arith.addf %84, %105 : vector<4xf32>
            %107 = arith.select %100, %106, %84 : vector<4xi1>, vector<4xf32>
            %108 = arith.addi %55, %c1 : index
            %109 = memref.load %arg1[%108] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %110 = arith.extf %109 : f16 to f32
            %111 = spirv.CompositeConstruct %110, %110, %110, %110 : (f32, f32, f32, f32) -> vector<4xf32>
            %112 = arith.mulf %99, %111 : vector<4xf32>
            %113 = arith.addf %90, %112 : vector<4xf32>
            %114 = arith.select %100, %113, %90 : vector<4xi1>, vector<4xf32>
            %115 = scf.if %70 -> (f16) {
              %293 = memref.load %arg0[%68] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %116 = scf.if %74 -> (f16) {
              %293 = memref.load %arg0[%72] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %117 = scf.if %96 -> (f16) {
              %293 = memref.load %arg0[%94] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %118 = arith.addi %58, %9 : index
            %119 = arith.andi %61, %11 : i1
            %120 = scf.if %119 -> (f16) {
              %293 = memref.load %arg0[%118] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %121 = spirv.CompositeConstruct %115, %116, %117, %120 : (f16, f16, f16, f16) -> vector<4xf16>
            %122 = arith.extf %121 : vector<4xf16> to vector<4xf32>
            %123 = spirv.CompositeConstruct %70, %74, %96, %119 : (i1, i1, i1, i1) -> vector<4xi1>
            %124 = arith.addi %54, %c2 : index
            %125 = memref.load %arg1[%124] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %126 = arith.extf %125 : f16 to f32
            %127 = spirv.CompositeConstruct %126, %126, %126, %126 : (f32, f32, f32, f32) -> vector<4xf32>
            %128 = arith.mulf %122, %127 : vector<4xf32>
            %129 = arith.addf %107, %128 : vector<4xf32>
            %130 = arith.select %123, %129, %107 : vector<4xi1>, vector<4xf32>
            %131 = arith.addi %55, %c2 : index
            %132 = memref.load %arg1[%131] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %133 = arith.extf %132 : f16 to f32
            %134 = spirv.CompositeConstruct %133, %133, %133, %133 : (f32, f32, f32, f32) -> vector<4xf32>
            %135 = arith.mulf %122, %134 : vector<4xf32>
            %136 = arith.addf %114, %135 : vector<4xf32>
            %137 = arith.select %123, %136, %114 : vector<4xi1>, vector<4xf32>
            %138 = arith.muli %global_id_y, %c960 : index
            %139 = arith.addi %52, %138 : index
            %140 = arith.addi %139, %59 : index
            %141 = arith.andi %7, %62 : i1
            %142 = scf.if %141 -> (f16) {
              %293 = memref.load %arg0[%140] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %143 = arith.addi %139, %0 : index
            %144 = scf.if %8 -> (f16) {
              %293 = memref.load %arg0[%143] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %145 = arith.addi %139, %3 : index
            %146 = arith.andi %7, %69 : i1
            %147 = scf.if %146 -> (f16) {
              %293 = memref.load %arg0[%145] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %148 = arith.addi %139, %4 : index
            %149 = arith.andi %7, %73 : i1
            %150 = scf.if %149 -> (f16) {
              %293 = memref.load %arg0[%148] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %151 = spirv.CompositeConstruct %142, %144, %147, %150 : (f16, f16, f16, f16) -> vector<4xf16>
            %152 = arith.extf %151 : vector<4xf16> to vector<4xf32>
            %153 = spirv.CompositeConstruct %141, %8, %146, %149 : (i1, i1, i1, i1) -> vector<4xi1>
            %154 = arith.addi %54, %c3 : index
            %155 = memref.load %arg1[%154] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %156 = arith.extf %155 : f16 to f32
            %157 = spirv.CompositeConstruct %156, %156, %156, %156 : (f32, f32, f32, f32) -> vector<4xf32>
            %158 = arith.mulf %152, %157 : vector<4xf32>
            %159 = arith.addf %130, %158 : vector<4xf32>
            %160 = arith.select %153, %159, %130 : vector<4xi1>, vector<4xf32>
            %161 = arith.addi %55, %c3 : index
            %162 = memref.load %arg1[%161] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %163 = arith.extf %162 : f16 to f32
            %164 = spirv.CompositeConstruct %163, %163, %163, %163 : (f32, f32, f32, f32) -> vector<4xf32>
            %165 = arith.mulf %152, %164 : vector<4xf32>
            %166 = arith.addf %137, %165 : vector<4xf32>
            %167 = arith.select %153, %166, %137 : vector<4xi1>, vector<4xf32>
            %168 = scf.if %8 -> (f16) {
              %293 = memref.load %arg0[%143] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %169 = scf.if %146 -> (f16) {
              %293 = memref.load %arg0[%145] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %170 = scf.if %149 -> (f16) {
              %293 = memref.load %arg0[%148] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %171 = arith.addi %139, %5 : index
            %172 = arith.andi %7, %95 : i1
            %173 = scf.if %172 -> (f16) {
              %293 = memref.load %arg0[%171] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %174 = spirv.CompositeConstruct %168, %169, %170, %173 : (f16, f16, f16, f16) -> vector<4xf16>
            %175 = arith.extf %174 : vector<4xf16> to vector<4xf32>
            %176 = spirv.CompositeConstruct %8, %146, %149, %172 : (i1, i1, i1, i1) -> vector<4xi1>
            %177 = arith.addi %54, %c4 : index
            %178 = memref.load %arg1[%177] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %179 = arith.extf %178 : f16 to f32
            %180 = spirv.CompositeConstruct %179, %179, %179, %179 : (f32, f32, f32, f32) -> vector<4xf32>
            %181 = arith.mulf %175, %180 : vector<4xf32>
            %182 = arith.addf %160, %181 : vector<4xf32>
            %183 = arith.select %176, %182, %160 : vector<4xi1>, vector<4xf32>
            %184 = arith.addi %55, %c4 : index
            %185 = memref.load %arg1[%184] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %186 = arith.extf %185 : f16 to f32
            %187 = spirv.CompositeConstruct %186, %186, %186, %186 : (f32, f32, f32, f32) -> vector<4xf32>
            %188 = arith.mulf %175, %187 : vector<4xf32>
            %189 = arith.addf %167, %188 : vector<4xf32>
            %190 = arith.select %176, %189, %167 : vector<4xi1>, vector<4xf32>
            %191 = scf.if %146 -> (f16) {
              %293 = memref.load %arg0[%145] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %192 = scf.if %149 -> (f16) {
              %293 = memref.load %arg0[%148] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %193 = scf.if %172 -> (f16) {
              %293 = memref.load %arg0[%171] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %194 = arith.addi %139, %9 : index
            %195 = arith.andi %7, %11 : i1
            %196 = scf.if %195 -> (f16) {
              %293 = memref.load %arg0[%194] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %197 = spirv.CompositeConstruct %191, %192, %193, %196 : (f16, f16, f16, f16) -> vector<4xf16>
            %198 = arith.extf %197 : vector<4xf16> to vector<4xf32>
            %199 = spirv.CompositeConstruct %146, %149, %172, %195 : (i1, i1, i1, i1) -> vector<4xi1>
            %200 = arith.addi %54, %c5 : index
            %201 = memref.load %arg1[%200] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %202 = arith.extf %201 : f16 to f32
            %203 = spirv.CompositeConstruct %202, %202, %202, %202 : (f32, f32, f32, f32) -> vector<4xf32>
            %204 = arith.mulf %198, %203 : vector<4xf32>
            %205 = arith.addf %183, %204 : vector<4xf32>
            %206 = arith.select %199, %205, %183 : vector<4xi1>, vector<4xf32>
            %207 = arith.addi %55, %c5 : index
            %208 = memref.load %arg1[%207] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %209 = arith.extf %208 : f16 to f32
            %210 = spirv.CompositeConstruct %209, %209, %209, %209 : (f32, f32, f32, f32) -> vector<4xf32>
            %211 = arith.mulf %198, %210 : vector<4xf32>
            %212 = arith.addf %190, %211 : vector<4xf32>
            %213 = arith.select %199, %212, %190 : vector<4xi1>, vector<4xf32>
            %214 = arith.addi %global_id_y, %c1 : index
            %215 = arith.muli %214, %c960 : index
            %216 = arith.addi %52, %215 : index
            %217 = arith.addi %216, %59 : index
            %218 = arith.cmpi ult, %214, %c540 : index
            %219 = arith.andi %218, %62 : i1
            %220 = scf.if %219 -> (f16) {
              %293 = memref.load %arg0[%217] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %221 = arith.addi %216, %0 : index
            %222 = arith.andi %218, %6 : i1
            %223 = scf.if %222 -> (f16) {
              %293 = memref.load %arg0[%221] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %224 = arith.addi %216, %3 : index
            %225 = arith.andi %218, %69 : i1
            %226 = scf.if %225 -> (f16) {
              %293 = memref.load %arg0[%224] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %227 = arith.addi %216, %4 : index
            %228 = arith.andi %218, %73 : i1
            %229 = scf.if %228 -> (f16) {
              %293 = memref.load %arg0[%227] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %230 = spirv.CompositeConstruct %220, %223, %226, %229 : (f16, f16, f16, f16) -> vector<4xf16>
            %231 = arith.extf %230 : vector<4xf16> to vector<4xf32>
            %232 = spirv.CompositeConstruct %219, %222, %225, %228 : (i1, i1, i1, i1) -> vector<4xi1>
            %233 = arith.addi %54, %c6 : index
            %234 = memref.load %arg1[%233] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %235 = arith.extf %234 : f16 to f32
            %236 = spirv.CompositeConstruct %235, %235, %235, %235 : (f32, f32, f32, f32) -> vector<4xf32>
            %237 = arith.mulf %231, %236 : vector<4xf32>
            %238 = arith.addf %206, %237 : vector<4xf32>
            %239 = arith.select %232, %238, %206 : vector<4xi1>, vector<4xf32>
            %240 = arith.addi %55, %c6 : index
            %241 = memref.load %arg1[%240] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %242 = arith.extf %241 : f16 to f32
            %243 = spirv.CompositeConstruct %242, %242, %242, %242 : (f32, f32, f32, f32) -> vector<4xf32>
            %244 = arith.mulf %231, %243 : vector<4xf32>
            %245 = arith.addf %213, %244 : vector<4xf32>
            %246 = arith.select %232, %245, %213 : vector<4xi1>, vector<4xf32>
            %247 = scf.if %222 -> (f16) {
              %293 = memref.load %arg0[%221] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %248 = scf.if %225 -> (f16) {
              %293 = memref.load %arg0[%224] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %249 = scf.if %228 -> (f16) {
              %293 = memref.load %arg0[%227] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %250 = arith.addi %216, %5 : index
            %251 = arith.andi %218, %95 : i1
            %252 = scf.if %251 -> (f16) {
              %293 = memref.load %arg0[%250] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %253 = spirv.CompositeConstruct %247, %248, %249, %252 : (f16, f16, f16, f16) -> vector<4xf16>
            %254 = arith.extf %253 : vector<4xf16> to vector<4xf32>
            %255 = spirv.CompositeConstruct %222, %225, %228, %251 : (i1, i1, i1, i1) -> vector<4xi1>
            %256 = arith.addi %54, %c7 : index
            %257 = memref.load %arg1[%256] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %258 = arith.extf %257 : f16 to f32
            %259 = spirv.CompositeConstruct %258, %258, %258, %258 : (f32, f32, f32, f32) -> vector<4xf32>
            %260 = arith.mulf %254, %259 : vector<4xf32>
            %261 = arith.addf %239, %260 : vector<4xf32>
            %262 = arith.select %255, %261, %239 : vector<4xi1>, vector<4xf32>
            %263 = arith.addi %55, %c7 : index
            %264 = memref.load %arg1[%263] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %265 = arith.extf %264 : f16 to f32
            %266 = spirv.CompositeConstruct %265, %265, %265, %265 : (f32, f32, f32, f32) -> vector<4xf32>
            %267 = arith.mulf %254, %266 : vector<4xf32>
            %268 = arith.addf %246, %267 : vector<4xf32>
            %269 = arith.select %255, %268, %246 : vector<4xi1>, vector<4xf32>
            %270 = scf.if %225 -> (f16) {
              %293 = memref.load %arg0[%224] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %271 = scf.if %228 -> (f16) {
              %293 = memref.load %arg0[%227] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %272 = scf.if %251 -> (f16) {
              %293 = memref.load %arg0[%250] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %273 = arith.addi %216, %9 : index
            %274 = arith.andi %218, %11 : i1
            %275 = scf.if %274 -> (f16) {
              %293 = memref.load %arg0[%273] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
              scf.yield %293 : f16
            } else {
              scf.yield %cst : f16
            }
            %276 = spirv.CompositeConstruct %270, %271, %272, %275 : (f16, f16, f16, f16) -> vector<4xf16>
            %277 = arith.extf %276 : vector<4xf16> to vector<4xf32>
            %278 = spirv.CompositeConstruct %225, %228, %251, %274 : (i1, i1, i1, i1) -> vector<4xi1>
            %279 = arith.addi %54, %c8 : index
            %280 = memref.load %arg1[%279] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %281 = arith.extf %280 : f16 to f32
            %282 = spirv.CompositeConstruct %281, %281, %281, %281 : (f32, f32, f32, f32) -> vector<4xf32>
            %283 = arith.mulf %277, %282 : vector<4xf32>
            %284 = arith.addf %262, %283 : vector<4xf32>
            %285 = arith.select %278, %284, %262 : vector<4xi1>, vector<4xf32>
            %286 = arith.addi %55, %c8 : index
            %287 = memref.load %arg1[%286] : memref<36864xf16, #spirv.storage_class<StorageBuffer>>
            %288 = arith.extf %287 : f16 to f32
            %289 = spirv.CompositeConstruct %288, %288, %288, %288 : (f32, f32, f32, f32) -> vector<4xf32>
            %290 = arith.mulf %277, %289 : vector<4xf32>
            %291 = arith.addf %269, %290 : vector<4xf32>
            %292 = arith.select %278, %291, %269 : vector<4xi1>, vector<4xf32>
            scf.yield %285, %292 : vector<4xf32>, vector<4xf32>
          }
          scf.yield %51#0, %51#1 : vector<4xf32>, vector<4xf32>
        }
        %20 = arith.muli %global_id_y, %c960 : index
        %21 = memref.load %arg2[%1] : memref<64xf16, #spirv.storage_class<StorageBuffer>>
        %22 = arith.extf %21 : f16 to f32
        %23 = spirv.CompositeConstruct %22, %22, %22, %22 : (f32, f32, f32, f32) -> vector<4xf32>
        %24 = arith.addf %19#0, %23 : vector<4xf32>
        %25 = arith.truncf %24 : vector<4xf32> to vector<4xf16>
        %26 = arith.muli %block_id_z, %c1036800 : index
        %27 = arith.addi %26, %20 : index
        %28 = spirv.CompositeExtract %25[0 : i32] : vector<4xf16>
        %29 = arith.addi %27, %0 : index
        memref.store %28, %arg3[%29] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %30 = spirv.CompositeExtract %25[1 : i32] : vector<4xf16>
        %31 = arith.addi %27, %3 : index
        memref.store %30, %arg3[%31] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %32 = spirv.CompositeExtract %25[2 : i32] : vector<4xf16>
        %33 = arith.addi %27, %4 : index
        memref.store %32, %arg3[%33] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %34 = spirv.CompositeExtract %25[3 : i32] : vector<4xf16>
        %35 = arith.addi %27, %5 : index
        memref.store %34, %arg3[%35] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %36 = memref.load %arg2[%2] : memref<64xf16, #spirv.storage_class<StorageBuffer>>
        %37 = arith.extf %36 : f16 to f32
        %38 = spirv.CompositeConstruct %37, %37, %37, %37 : (f32, f32, f32, f32) -> vector<4xf32>
        %39 = arith.addf %19#1, %38 : vector<4xf32>
        %40 = arith.truncf %39 : vector<4xf32> to vector<4xf16>
        %41 = arith.muli %2, %c518400 : index
        %42 = arith.addi %41, %20 : index
        %43 = spirv.CompositeExtract %40[0 : i32] : vector<4xf16>
        %44 = arith.addi %42, %0 : index
        memref.store %43, %arg3[%44] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %45 = spirv.CompositeExtract %40[1 : i32] : vector<4xf16>
        %46 = arith.addi %42, %3 : index
        memref.store %45, %arg3[%46] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %47 = spirv.CompositeExtract %40[2 : i32] : vector<4xf16>
        %48 = arith.addi %42, %4 : index
        memref.store %47, %arg3[%48] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
        %49 = spirv.CompositeExtract %40[3 : i32] : vector<4xf16>
        %50 = arith.addi %42, %5 : index
        memref.store %49, %arg3[%50] : memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
      }
      gpu.return
    }
  }
}

