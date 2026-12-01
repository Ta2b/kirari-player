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
    spirv.func @main() "None" attributes {kernel} {
      %main_arg_0_addr = spirv.mlir.addressof @main_arg_0 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_1_addr = spirv.mlir.addressof @main_arg_1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_2_addr = spirv.mlir.addressof @main_arg_2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_3_addr = spirv.mlir.addressof @main_arg_3 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_4_addr = spirv.mlir.addressof @main_arg_4 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %main_arg_5_addr = spirv.mlir.addressof @main_arg_5 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>
      %cst2040_i32 = spirv.Constant 2040 : i32
      %cst64_i32 = spirv.Constant 64 : i32
      %cst742560_i32 = spirv.Constant 742560 : i32
      %cst636480_i32 = spirv.Constant 636480 : i32
      %cst530400_i32 = spirv.Constant 530400 : i32
      %cst424320_i32 = spirv.Constant 424320 : i32
      %cst318240_i32 = spirv.Constant 318240 : i32
      %cst212160_i32 = spirv.Constant 212160 : i32
      %cst_f32 = spirv.Constant 0.000000e+00 : f32
      %cst60_i32 = spirv.Constant 60 : i32
      %cst34_i32 = spirv.Constant 34 : i32
      %cst52_i32 = spirv.Constant 52 : i32
      %cst106080_i32 = spirv.Constant 106080 : i32
      %cst256_i32 = spirv.Constant 256 : i32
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
      %10 = spirv.IMul %9, %cst256_i32 : i32
      %11 = spirv.IAdd %10, %7 : i32
      %12 = spirv.ULessThan %11, %cst106080_i32 : i32
      spirv.mlir.selection {
        spirv.BranchConditional %12, ^bb1, ^bb2
      ^bb1:  // pred: ^bb0
        %13 = spirv.UDiv %11, %cst2040_i32 : i32
        %14 = spirv.UDiv %13, %cst52_i32 : i32
        %15 = spirv.UMod %13, %cst52_i32 : i32
        %16 = spirv.UDiv %11, %cst60_i32 : i32
        %17 = spirv.UMod %16, %cst34_i32 : i32
        %18 = spirv.UMod %11, %cst60_i32 : i32
        %cst0_i32 = spirv.Constant 0 : i32
        %cst0_i32_1 = spirv.Constant 0 : i32
        %cst1_i32 = spirv.Constant 1 : i32
        %19 = spirv.AccessChain %main_arg_1_addr[%cst0_i32, %11] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %20 = spirv.Load "StorageBuffer" %19 : f32
        %21 = spirv.FAdd %20, %cst_f32 : f32
        %22 = spirv.IAdd %11, %cst106080_i32 : i32
        %cst0_i32_2 = spirv.Constant 0 : i32
        %cst0_i32_3 = spirv.Constant 0 : i32
        %cst1_i32_4 = spirv.Constant 1 : i32
        %23 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_2, %22] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %24 = spirv.Load "StorageBuffer" %23 : f32
        %25 = spirv.FAdd %21, %24 : f32
        %26 = spirv.IAdd %11, %cst212160_i32 : i32
        %cst0_i32_5 = spirv.Constant 0 : i32
        %cst0_i32_6 = spirv.Constant 0 : i32
        %cst1_i32_7 = spirv.Constant 1 : i32
        %27 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_5, %26] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %28 = spirv.Load "StorageBuffer" %27 : f32
        %29 = spirv.FAdd %25, %28 : f32
        %30 = spirv.IAdd %11, %cst318240_i32 : i32
        %cst0_i32_8 = spirv.Constant 0 : i32
        %cst0_i32_9 = spirv.Constant 0 : i32
        %cst1_i32_10 = spirv.Constant 1 : i32
        %31 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_8, %30] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %32 = spirv.Load "StorageBuffer" %31 : f32
        %33 = spirv.FAdd %29, %32 : f32
        %34 = spirv.IAdd %11, %cst424320_i32 : i32
        %cst0_i32_11 = spirv.Constant 0 : i32
        %cst0_i32_12 = spirv.Constant 0 : i32
        %cst1_i32_13 = spirv.Constant 1 : i32
        %35 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_11, %34] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %36 = spirv.Load "StorageBuffer" %35 : f32
        %37 = spirv.FAdd %33, %36 : f32
        %38 = spirv.IAdd %11, %cst530400_i32 : i32
        %cst0_i32_14 = spirv.Constant 0 : i32
        %cst0_i32_15 = spirv.Constant 0 : i32
        %cst1_i32_16 = spirv.Constant 1 : i32
        %39 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_14, %38] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %40 = spirv.Load "StorageBuffer" %39 : f32
        %41 = spirv.FAdd %37, %40 : f32
        %42 = spirv.IAdd %11, %cst636480_i32 : i32
        %cst0_i32_17 = spirv.Constant 0 : i32
        %cst0_i32_18 = spirv.Constant 0 : i32
        %cst1_i32_19 = spirv.Constant 1 : i32
        %43 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_17, %42] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %44 = spirv.Load "StorageBuffer" %43 : f32
        %45 = spirv.FAdd %41, %44 : f32
        %46 = spirv.IAdd %11, %cst742560_i32 : i32
        %cst0_i32_20 = spirv.Constant 0 : i32
        %cst0_i32_21 = spirv.Constant 0 : i32
        %cst1_i32_22 = spirv.Constant 1 : i32
        %47 = spirv.AccessChain %main_arg_1_addr[%cst0_i32_20, %46] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %48 = spirv.Load "StorageBuffer" %47 : f32
        %49 = spirv.FAdd %45, %48 : f32
        %cst0_i32_23 = spirv.Constant 0 : i32
        %cst0_i32_24 = spirv.Constant 0 : i32
        %cst1_i32_25 = spirv.Constant 1 : i32
        %50 = spirv.AccessChain %main_arg_2_addr[%cst0_i32_23, %15] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %51 = spirv.Load "StorageBuffer" %50 : f32
        %52 = spirv.FAdd %49, %51 : f32
        %53 = spirv.IMul %14, %cst34_i32 : i32
        %54 = spirv.IAdd %53, %17 : i32
        %55 = spirv.IMul %54, %cst60_i32 : i32
        %56 = spirv.IAdd %55, %18 : i32
        %57 = spirv.IMul %56, %cst64_i32 : i32
        %58 = spirv.IAdd %57, %15 : i32
        %cst0_i32_26 = spirv.Constant 0 : i32
        %cst0_i32_27 = spirv.Constant 0 : i32
        %cst1_i32_28 = spirv.Constant 1 : i32
        %59 = spirv.AccessChain %main_arg_5_addr[%cst0_i32_26, %58] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %59, %52 : f32
        spirv.Branch ^bb2
      ^bb2:  // 2 preds: ^bb0, ^bb1
        spirv.mlir.merge
      }
      spirv.Return
    }
    spirv.EntryPoint "GLCompute" @main, @__builtin__WorkgroupId__, @__builtin__NumWorkgroups__, @__builtin__LocalInvocationId__
    spirv.ExecutionMode @main "LocalSize", 256, 1, 1
  }
