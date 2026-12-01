!buffer0 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer1 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer2 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer3 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer4 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer5 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  gpu.module @rife {
    gpu.func @main(%b0: !buffer0, %b1: !buffer1, %b2: !buffer2, %b3: !buffer3, %b4: !buffer4, %b5: !buffer5) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} {
      %v0 = gpu.block_id x
      %v1 = gpu.block_id y
      %v2 = gpu.grid_dim x
      %v3 = gpu.thread_id x
      %v4 = arith.muli %v1, %v2 : index
      %v5 = arith.addi %v4, %v0 : index
      %v6 = arith.constant 256 : index
      %v7 = arith.muli %v5, %v6 : index
      %v8 = arith.addi %v7, %v3 : index
      %v9 = arith.constant 106080 : index
      %v10 = arith.cmpi ult, %v8, %v9 : index
      scf.if %v10 {
        %v11 = arith.constant 1 : index
        %v12 = arith.constant 52 : index
        %v13 = arith.constant 34 : index
        %v14 = arith.constant 60 : index
        %v15 = arith.constant 0 : index
        %v16 = arith.muli %v14, %v13 : index
        %v17 = arith.divui %v8, %v16 : index
        %v18 = arith.divui %v8, %v12 : index
        %v19 = arith.divui %v17, %v12 : index
        %v20 = arith.remui %v17, %v12 : index
        %v21 = arith.divui %v8, %v14 : index
        %v22 = arith.remui %v21, %v13 : index
        %v23 = arith.remui %v8, %v14 : index
        %v24 = arith.divui %v18, %v16 : index
        %v25 = arith.remui %v8, %v12 : index
        %v26 = arith.divui %v18, %v14 : index
        %v27 = arith.remui %v26, %v13 : index
        %v28 = arith.remui %v18, %v14 : index
        %v29 = arith.constant 0 : index
        %v30 = arith.cmpi eq, %v15, %v29 : index
        %v31 = arith.select %v30, %v19, %v24 : index
        %v32 = arith.select %v30, %v20, %v25 : index
        %v33 = arith.select %v30, %v22, %v27 : index
        %v34 = arith.select %v30, %v23, %v28 : index
        %v35 = arith.constant 0.0 : f32
        %v36 = arith.constant 0 : index
        %v37 = arith.addi %v8, %v36 : index
        %v38 = memref.load %b1[%v37] : !buffer1
        %v39 = arith.addf %v35, %v38 : f32
        %v40 = arith.constant 106080 : index
        %v41 = arith.addi %v8, %v40 : index
        %v42 = memref.load %b1[%v41] : !buffer1
        %v43 = arith.addf %v39, %v42 : f32
        %v44 = arith.constant 212160 : index
        %v45 = arith.addi %v8, %v44 : index
        %v46 = memref.load %b1[%v45] : !buffer1
        %v47 = arith.addf %v43, %v46 : f32
        %v48 = arith.constant 318240 : index
        %v49 = arith.addi %v8, %v48 : index
        %v50 = memref.load %b1[%v49] : !buffer1
        %v51 = arith.addf %v47, %v50 : f32
        %v52 = arith.constant 424320 : index
        %v53 = arith.addi %v8, %v52 : index
        %v54 = memref.load %b1[%v53] : !buffer1
        %v55 = arith.addf %v51, %v54 : f32
        %v56 = arith.constant 530400 : index
        %v57 = arith.addi %v8, %v56 : index
        %v58 = memref.load %b1[%v57] : !buffer1
        %v59 = arith.addf %v55, %v58 : f32
        %v60 = arith.constant 636480 : index
        %v61 = arith.addi %v8, %v60 : index
        %v62 = memref.load %b1[%v61] : !buffer1
        %v63 = arith.addf %v59, %v62 : f32
        %v64 = arith.constant 742560 : index
        %v65 = arith.addi %v8, %v64 : index
        %v66 = memref.load %b1[%v65] : !buffer1
        %v67 = arith.addf %v63, %v66 : f32
        %v68 = memref.load %b2[%v32] : !buffer2
        %v69 = arith.addf %v67, %v68 : f32
        %v70 = arith.constant 1 : index
        %v71 = arith.constant 52 : index
        %v72 = arith.constant 34 : index
        %v73 = arith.constant 60 : index
        %v74 = arith.constant 1 : index
        %v75 = arith.constant 64 : index
        %v76 = arith.muli %v31, %v71 : index
        %v77 = arith.addi %v76, %v32 : index
        %v78 = arith.muli %v77, %v72 : index
        %v79 = arith.addi %v78, %v33 : index
        %v80 = arith.muli %v79, %v73 : index
        %v81 = arith.addi %v80, %v34 : index
        %v82 = arith.muli %v31, %v72 : index
        %v83 = arith.addi %v82, %v33 : index
        %v84 = arith.muli %v83, %v73 : index
        %v85 = arith.addi %v84, %v34 : index
        %v86 = arith.muli %v85, %v75 : index
        %v87 = arith.addi %v86, %v32 : index
        %v88 = arith.constant 0 : index
        %v89 = arith.cmpi eq, %v74, %v88 : index
        %v90 = arith.select %v89, %v81, %v87 : index
        memref.store %v69, %b5[%v90] : !buffer5
      }
      gpu.return
    }
  }
}
