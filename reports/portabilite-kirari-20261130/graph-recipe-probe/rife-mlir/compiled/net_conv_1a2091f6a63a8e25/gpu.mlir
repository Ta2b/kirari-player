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
      %v9 = arith.constant 8355840 : index
      %v10 = arith.cmpi ult, %v8, %v9 : index
      scf.if %v10 {
        %v11 = arith.constant 1 : index
        %v12 = arith.constant 16 : index
        %v13 = arith.constant 544 : index
        %v14 = arith.constant 960 : index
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
        %v35 = arith.constant 0 : index
        %v36 = arith.constant 1 : index
        %v37 = arith.constant 16 : index
        %v38 = arith.constant 9 : index
        %v39 = arith.muli %v37, %v38 : index
        %v40 = arith.constant 0.0 : f32
        %sum = scf.for %j = %v35 to %v39 step %v36 iter_args(%acc = %v40) -> f32 {
          %v41 = arith.divui %j, %v37 : index
          %v42 = arith.constant 3 : index
          %v43 = arith.divui %v41, %v42 : index
          %v44 = arith.constant 3 : index
          %v45 = arith.remui %v41, %v44 : index
          %v46 = arith.remui %j, %v37 : index
          %v47 = arith.addi %v35, %v46 : index
          %v48 = arith.constant 1 : index
          %v49 = arith.muli %v33, %v48 : index
          %v50 = arith.constant 1 : index
          %v51 = arith.muli %v43, %v50 : index
          %v52 = arith.addi %v49, %v51 : index
          %v53 = arith.constant 1 : index
          %v54 = arith.subi %v52, %v53 : index
          %v55 = arith.constant 1 : index
          %v56 = arith.muli %v34, %v55 : index
          %v57 = arith.constant 1 : index
          %v58 = arith.muli %v45, %v57 : index
          %v59 = arith.addi %v56, %v58 : index
          %v60 = arith.constant 1 : index
          %v61 = arith.subi %v59, %v60 : index
          %v62 = arith.constant 544 : index
          %v63 = arith.cmpi ult, %v54, %v62 : index
          %v64 = arith.constant 960 : index
          %v65 = arith.cmpi ult, %v61, %v64 : index
          %v66 = arith.andi %v63, %v65 : i1
          %next = scf.if %v66 -> f32 {
            %v67 = arith.constant 1 : index
            %v68 = arith.constant 16 : index
            %v69 = arith.constant 544 : index
            %v70 = arith.constant 960 : index
            %v71 = arith.constant 1 : index
            %v72 = arith.constant 16 : index
            %v73 = arith.muli %v31, %v68 : index
            %v74 = arith.addi %v73, %v47 : index
            %v75 = arith.muli %v74, %v69 : index
            %v76 = arith.addi %v75, %v54 : index
            %v77 = arith.muli %v76, %v70 : index
            %v78 = arith.addi %v77, %v61 : index
            %v79 = arith.muli %v31, %v69 : index
            %v80 = arith.addi %v79, %v54 : index
            %v81 = arith.muli %v80, %v70 : index
            %v82 = arith.addi %v81, %v61 : index
            %v83 = arith.muli %v82, %v72 : index
            %v84 = arith.addi %v83, %v47 : index
            %v85 = arith.constant 0 : index
            %v86 = arith.cmpi eq, %v71, %v85 : index
            %v87 = arith.select %v86, %v78, %v84 : index
            %v88 = memref.load %b0[%v87] : !buffer0
            %v89 = arith.constant 16 : index
            %v90 = arith.divui %v32, %v89 : index
            %v91 = arith.remui %v32, %v89 : index
            %v92 = arith.constant 9 : index
            %v93 = arith.muli %v90, %v92 : index
            %v94 = arith.addi %v93, %v41 : index
            %v95 = arith.constant 16 : index
            %v96 = arith.muli %v94, %v95 : index
            %v97 = arith.addi %v96, %v47 : index
            %v98 = arith.muli %v97, %v89 : index
            %v99 = arith.addi %v98, %v91 : index
            %v100 = memref.load %b1[%v99] : !buffer1
            %v101 = spirv.GL.Fma %v88, %v100, %acc : f32
            scf.yield %v101 : f32
          } else {
            scf.yield %acc : f32
          }
          scf.yield %next : f32
        }
        %v102 = memref.load %b2[%v32] : !buffer2
        %v103 = arith.addf %sum, %v102 : f32
        %v104 = arith.constant 2 : index
        %v105 = arith.constant 4 : index
        %v106 = arith.divui %v32, %v105 : index
        %v107 = arith.remui %v32, %v105 : index
        %v108 = arith.muli %v33, %v104 : index
        %v109 = arith.divui %v106, %v104 : index
        %v110 = arith.addi %v108, %v109 : index
        %v111 = arith.muli %v34, %v104 : index
        %v112 = arith.remui %v106, %v104 : index
        %v113 = arith.addi %v111, %v112 : index
        %v114 = arith.constant 1 : index
        %v115 = arith.constant 4 : index
        %v116 = arith.constant 1088 : index
        %v117 = arith.constant 1920 : index
        %v118 = arith.constant 0 : index
        %v119 = arith.constant 4 : index
        %v120 = arith.muli %v31, %v115 : index
        %v121 = arith.addi %v120, %v107 : index
        %v122 = arith.muli %v121, %v116 : index
        %v123 = arith.addi %v122, %v110 : index
        %v124 = arith.muli %v123, %v117 : index
        %v125 = arith.addi %v124, %v113 : index
        %v126 = arith.muli %v31, %v116 : index
        %v127 = arith.addi %v126, %v110 : index
        %v128 = arith.muli %v127, %v117 : index
        %v129 = arith.addi %v128, %v113 : index
        %v130 = arith.muli %v129, %v119 : index
        %v131 = arith.addi %v130, %v107 : index
        %v132 = arith.constant 0 : index
        %v133 = arith.cmpi eq, %v118, %v132 : index
        %v134 = arith.select %v133, %v125, %v131 : index
        memref.store %v103, %b5[%v134] : !buffer5
      }
      gpu.return
    }
  }
}
