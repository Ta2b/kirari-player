!buffer0 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer1 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer2 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer3 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer4 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer5 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!buffer6 = memref<?xf32, #spirv.storage_class<StorageBuffer>>
module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  gpu.module @rife {
    gpu.func @main(%b0: !buffer0, %b1: !buffer1, %b2: !buffer2, %b3: !buffer3, %b4: !buffer4, %b5: !buffer5, %b6: !buffer6) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [128, 1, 1]>} {
      %v0 = gpu.block_id x
      %v1 = gpu.block_id y
      %v2 = gpu.grid_dim x
      %v3 = gpu.thread_id x
      %v4 = arith.muli %v1, %v2 : index
      %v5 = arith.addi %v4, %v0 : index
      %v6 = arith.constant 128 : index
      %v7 = arith.muli %v5, %v6 : index
      %v8 = arith.addi %v7, %v3 : index
      %v9 = arith.constant 3133440 : index
      %v10 = arith.cmpi ult, %v8, %v9 : index
      scf.if %v10 {
        %v11 = arith.constant 391680 : index
        %v12 = arith.remui %v8, %v11 : index
        %v13 = arith.constant 391680 : index
        %v14 = arith.divui %v8, %v13 : index
        %v15 = arith.constant 1 : index
        %v16 = arith.constant 192 : index
        %v17 = arith.constant 34 : index
        %v18 = arith.constant 60 : index
        %v19 = arith.constant 0 : index
        %v20 = arith.muli %v18, %v17 : index
        %v21 = arith.divui %v12, %v20 : index
        %v22 = arith.divui %v12, %v16 : index
        %v23 = arith.divui %v21, %v16 : index
        %v24 = arith.remui %v21, %v16 : index
        %v25 = arith.divui %v12, %v18 : index
        %v26 = arith.remui %v25, %v17 : index
        %v27 = arith.remui %v12, %v18 : index
        %v28 = arith.divui %v22, %v20 : index
        %v29 = arith.remui %v12, %v16 : index
        %v30 = arith.divui %v22, %v18 : index
        %v31 = arith.remui %v30, %v17 : index
        %v32 = arith.remui %v22, %v18 : index
        %v33 = arith.constant 0 : index
        %v34 = arith.cmpi eq, %v19, %v33 : index
        %v35 = arith.select %v34, %v23, %v28 : index
        %v36 = arith.select %v34, %v24, %v29 : index
        %v37 = arith.select %v34, %v26, %v31 : index
        %v38 = arith.select %v34, %v27, %v32 : index
        %v39 = arith.constant 0 : index
        %v40 = arith.constant 1 : index
        %v41 = arith.constant 192 : index
        %v42 = arith.constant 24 : index
        %v43 = arith.muli %v14, %v42 : index
        %v44 = arith.addi %v43, %v42 : index
        %v45 = arith.cmpi ult, %v43, %v41 : index
        %v46 = arith.select %v45, %v43, %v41 : index
        %v47 = arith.cmpi ult, %v44, %v41 : index
        %v48 = arith.select %v47, %v44, %v41 : index
        %v49 = arith.subi %v48, %v46 : index
        %v50 = arith.constant 9 : index
        %v51 = arith.muli %v49, %v50 : index
        %v52 = arith.constant 0.0 : f32
        %sum = scf.for %j = %v39 to %v51 step %v40 iter_args(%acc = %v52) -> f32 {
          %v53 = arith.divui %j, %v49 : index
          %v54 = arith.constant 3 : index
          %v55 = arith.divui %v53, %v54 : index
          %v56 = arith.constant 3 : index
          %v57 = arith.remui %v53, %v56 : index
          %v58 = arith.remui %j, %v49 : index
          %v59 = arith.addi %v46, %v58 : index
          %v60 = arith.constant 1 : index
          %v61 = arith.muli %v37, %v60 : index
          %v62 = arith.constant 1 : index
          %v63 = arith.muli %v55, %v62 : index
          %v64 = arith.addi %v61, %v63 : index
          %v65 = arith.constant 1 : index
          %v66 = arith.subi %v64, %v65 : index
          %v67 = arith.constant 1 : index
          %v68 = arith.muli %v38, %v67 : index
          %v69 = arith.constant 1 : index
          %v70 = arith.muli %v57, %v69 : index
          %v71 = arith.addi %v68, %v70 : index
          %v72 = arith.constant 1 : index
          %v73 = arith.subi %v71, %v72 : index
          %v74 = arith.constant 34 : index
          %v75 = arith.cmpi ult, %v66, %v74 : index
          %v76 = arith.constant 60 : index
          %v77 = arith.cmpi ult, %v73, %v76 : index
          %v78 = arith.andi %v75, %v77 : i1
          %next = scf.if %v78 -> f32 {
            %v79 = arith.constant 1 : index
            %v80 = arith.constant 192 : index
            %v81 = arith.constant 34 : index
            %v82 = arith.constant 60 : index
            %v83 = arith.constant 1 : index
            %v84 = arith.constant 192 : index
            %v85 = arith.muli %v35, %v80 : index
            %v86 = arith.addi %v85, %v59 : index
            %v87 = arith.muli %v86, %v81 : index
            %v88 = arith.addi %v87, %v66 : index
            %v89 = arith.muli %v88, %v82 : index
            %v90 = arith.addi %v89, %v73 : index
            %v91 = arith.muli %v35, %v81 : index
            %v92 = arith.addi %v91, %v66 : index
            %v93 = arith.muli %v92, %v82 : index
            %v94 = arith.addi %v93, %v73 : index
            %v95 = arith.muli %v94, %v84 : index
            %v96 = arith.addi %v95, %v59 : index
            %v97 = arith.constant 0 : index
            %v98 = arith.cmpi eq, %v83, %v97 : index
            %v99 = arith.select %v98, %v90, %v96 : index
            %v100 = memref.load %b0[%v99] : !buffer0
            %v101 = arith.constant 16 : index
            %v102 = arith.divui %v36, %v101 : index
            %v103 = arith.remui %v36, %v101 : index
            %v104 = arith.constant 9 : index
            %v105 = arith.muli %v102, %v104 : index
            %v106 = arith.addi %v105, %v53 : index
            %v107 = arith.constant 192 : index
            %v108 = arith.muli %v106, %v107 : index
            %v109 = arith.addi %v108, %v59 : index
            %v110 = arith.muli %v109, %v101 : index
            %v111 = arith.addi %v110, %v103 : index
            %v112 = memref.load %b1[%v111] : !buffer1
            %v113 = spirv.GL.Fma %v100, %v112, %acc : f32
            scf.yield %v113 : f32
          } else {
            scf.yield %acc : f32
          }
          scf.yield %next : f32
        }
        memref.store %sum, %b6[%v8] : !buffer6
      }
      gpu.return
    }
  }
}
