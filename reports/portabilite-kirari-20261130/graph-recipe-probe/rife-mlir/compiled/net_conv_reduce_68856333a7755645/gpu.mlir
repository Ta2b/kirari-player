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
        %v52 = memref.load %b2[%v32] : !buffer2
        %v53 = arith.addf %v51, %v52 : f32
        %v54 = arith.constant 1 : index
        %v55 = arith.constant 52 : index
        %v56 = arith.constant 34 : index
        %v57 = arith.constant 60 : index
        %v58 = arith.constant 1 : index
        %v59 = arith.constant 64 : index
        %v60 = arith.muli %v31, %v55 : index
        %v61 = arith.addi %v60, %v32 : index
        %v62 = arith.muli %v61, %v56 : index
        %v63 = arith.addi %v62, %v33 : index
        %v64 = arith.muli %v63, %v57 : index
        %v65 = arith.addi %v64, %v34 : index
        %v66 = arith.muli %v31, %v56 : index
        %v67 = arith.addi %v66, %v33 : index
        %v68 = arith.muli %v67, %v57 : index
        %v69 = arith.addi %v68, %v34 : index
        %v70 = arith.muli %v69, %v59 : index
        %v71 = arith.addi %v70, %v32 : index
        %v72 = arith.constant 0 : index
        %v73 = arith.cmpi eq, %v58, %v72 : index
        %v74 = arith.select %v73, %v65, %v71 : index
        memref.store %v53, %b5[%v74] : !buffer5
      }
      gpu.return
    }
  }
}
