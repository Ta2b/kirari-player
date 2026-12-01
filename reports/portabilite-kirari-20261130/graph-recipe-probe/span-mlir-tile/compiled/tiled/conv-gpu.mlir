!x = memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
!w = memref<36864xf16, #spirv.storage_class<StorageBuffer>>
!b = memref<64xf16, #spirv.storage_class<StorageBuffer>>
!out = memref<33177600xf16, #spirv.storage_class<StorageBuffer>>
module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader, Float16, StorageBuffer16BitAccess], [SPV_KHR_16bit_storage]>, #spirv.resource_limits<>>} {
  gpu.module @span_c64_gpu {
    gpu.func @conv(%x: !x, %w: !w, %b: !b, %out: !out) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [16,8,1]>} {
      %v0 = gpu.global_id x
      %v1 = gpu.global_id y
      %v2 = gpu.block_id z
      %v3 = arith.constant 4 : index
      %v4 = arith.muli %v0, %v3 : index
      %v5 = arith.constant 2 : index
      %v6 = arith.muli %v2, %v5 : index
      %v7 = arith.constant 1 : index
      %v8 = arith.addi %v6, %v7 : index
      %v9 = arith.constant 0 : index
      %v10 = arith.addi %v4, %v9 : index
      %v11 = arith.constant 1 : index
      %v12 = arith.addi %v4, %v11 : index
      %v13 = arith.constant 2 : index
      %v14 = arith.addi %v4, %v13 : index
      %v15 = arith.constant 3 : index
      %v16 = arith.addi %v4, %v15 : index
      %v17 = arith.constant 960 : index
      %v18 = arith.cmpi ult, %v4, %v17 : index
      %v19 = arith.constant 540 : index
      %v20 = arith.cmpi ult, %v1, %v19 : index
      %v21 = arith.andi %v18, %v20 : i1
      scf.if %v21 {
        %v22 = arith.constant 4 : index
        %v23 = arith.addi %v4, %v22 : index
        %v24 = arith.constant 0 : index
        %v25 = arith.cmpi ugt, %v4, %v24 : index
        %v26 = arith.constant 960 : index
        %v27 = arith.cmpi ult, %v23, %v26 : index
        %v28 = arith.andi %v25, %v27 : i1
        %v29 = arith.constant 0 : index
        %v30 = arith.cmpi ugt, %v1, %v29 : index
        %v31 = arith.constant 539 : index
        %v32 = arith.cmpi ult, %v1, %v31 : index
        %v33 = arith.andi %v30, %v32 : i1
        %v34 = arith.andi %v28, %v33 : i1
        %v35 = arith.constant dense<0.0> : vector<4xf32>
        %v36 = arith.constant 0.0 : f16
        %v37 = arith.constant 576 : index
        %v38 = arith.muli %v6, %v37 : index
        %v39 = arith.constant 576 : index
        %v40 = arith.muli %v8, %v39 : index
        %v41 = arith.constant 0 : index
        %v42 = arith.constant 64 : index
        %v43 = arith.constant 1 : index
        %outputs:2 = scf.if %v34 -> (vector<4xf32>, vector<4xf32>) {
          %sum:2 = scf.for %ci = %v41 to %v42 step %v43 iter_args(%acc0 = %v35, %acc1 = %v35) -> (vector<4xf32>, vector<4xf32>) {
            %v44 = arith.constant 518400 : index
            %v45 = arith.muli %ci, %v44 : index
            %v46 = arith.constant 9 : index
            %v47 = arith.muli %ci, %v46 : index
            %v48 = arith.addi %v38, %v47 : index
            %v49 = arith.addi %v40, %v47 : index
            %v50 = arith.constant -1 : index
            %v51 = arith.addi %v1, %v50 : index
            %v52 = arith.constant 960 : index
            %v53 = arith.muli %v51, %v52 : index
            %v54 = arith.addi %v45, %v53 : index
            %v55 = arith.constant -1 : index
            %v56 = arith.addi %v10, %v55 : index
            %v57 = arith.addi %v54, %v56 : index
            %v58 = memref.load %x[%v57] : !x
            %v59 = arith.constant -1 : index
            %v60 = arith.addi %v12, %v59 : index
            %v61 = arith.addi %v54, %v60 : index
            %v62 = memref.load %x[%v61] : !x
            %v63 = arith.constant -1 : index
            %v64 = arith.addi %v14, %v63 : index
            %v65 = arith.addi %v54, %v64 : index
            %v66 = memref.load %x[%v65] : !x
            %v67 = arith.constant -1 : index
            %v68 = arith.addi %v16, %v67 : index
            %v69 = arith.addi %v54, %v68 : index
            %v70 = memref.load %x[%v69] : !x
            %v71 = spirv.CompositeConstruct %v58, %v62, %v66, %v70 : (f16, f16, f16, f16) -> vector<4xf16>
            %v72 = arith.extf %v71 : vector<4xf16> to vector<4xf32>
            %v73 = arith.constant 0 : index
            %v74 = arith.addi %v48, %v73 : index
            %v75 = memref.load %w[%v74] : !w
            %v76 = arith.extf %v75 : f16 to f32
            %v77 = spirv.CompositeConstruct %v76, %v76, %v76, %v76 : (f32, f32, f32, f32) -> vector<4xf32>
            %v78 = arith.mulf %v72, %v77 : vector<4xf32>
            %v79 = arith.addf %acc0, %v78 : vector<4xf32>
            %v80 = arith.addi %v49, %v73 : index
            %v81 = memref.load %w[%v80] : !w
            %v82 = arith.extf %v81 : f16 to f32
            %v83 = spirv.CompositeConstruct %v82, %v82, %v82, %v82 : (f32, f32, f32, f32) -> vector<4xf32>
            %v84 = arith.mulf %v72, %v83 : vector<4xf32>
            %v85 = arith.addf %acc1, %v84 : vector<4xf32>
            %v86 = arith.constant 0 : index
            %v87 = arith.addi %v10, %v86 : index
            %v88 = arith.addi %v54, %v87 : index
            %v89 = memref.load %x[%v88] : !x
            %v90 = arith.constant 0 : index
            %v91 = arith.addi %v12, %v90 : index
            %v92 = arith.addi %v54, %v91 : index
            %v93 = memref.load %x[%v92] : !x
            %v94 = arith.constant 0 : index
            %v95 = arith.addi %v14, %v94 : index
            %v96 = arith.addi %v54, %v95 : index
            %v97 = memref.load %x[%v96] : !x
            %v98 = arith.constant 0 : index
            %v99 = arith.addi %v16, %v98 : index
            %v100 = arith.addi %v54, %v99 : index
            %v101 = memref.load %x[%v100] : !x
            %v102 = spirv.CompositeConstruct %v89, %v93, %v97, %v101 : (f16, f16, f16, f16) -> vector<4xf16>
            %v103 = arith.extf %v102 : vector<4xf16> to vector<4xf32>
            %v104 = arith.constant 1 : index
            %v105 = arith.addi %v48, %v104 : index
            %v106 = memref.load %w[%v105] : !w
            %v107 = arith.extf %v106 : f16 to f32
            %v108 = spirv.CompositeConstruct %v107, %v107, %v107, %v107 : (f32, f32, f32, f32) -> vector<4xf32>
            %v109 = arith.mulf %v103, %v108 : vector<4xf32>
            %v110 = arith.addf %v79, %v109 : vector<4xf32>
            %v111 = arith.addi %v49, %v104 : index
            %v112 = memref.load %w[%v111] : !w
            %v113 = arith.extf %v112 : f16 to f32
            %v114 = spirv.CompositeConstruct %v113, %v113, %v113, %v113 : (f32, f32, f32, f32) -> vector<4xf32>
            %v115 = arith.mulf %v103, %v114 : vector<4xf32>
            %v116 = arith.addf %v85, %v115 : vector<4xf32>
            %v117 = arith.constant 1 : index
            %v118 = arith.addi %v10, %v117 : index
            %v119 = arith.addi %v54, %v118 : index
            %v120 = memref.load %x[%v119] : !x
            %v121 = arith.constant 1 : index
            %v122 = arith.addi %v12, %v121 : index
            %v123 = arith.addi %v54, %v122 : index
            %v124 = memref.load %x[%v123] : !x
            %v125 = arith.constant 1 : index
            %v126 = arith.addi %v14, %v125 : index
            %v127 = arith.addi %v54, %v126 : index
            %v128 = memref.load %x[%v127] : !x
            %v129 = arith.constant 1 : index
            %v130 = arith.addi %v16, %v129 : index
            %v131 = arith.addi %v54, %v130 : index
            %v132 = memref.load %x[%v131] : !x
            %v133 = spirv.CompositeConstruct %v120, %v124, %v128, %v132 : (f16, f16, f16, f16) -> vector<4xf16>
            %v134 = arith.extf %v133 : vector<4xf16> to vector<4xf32>
            %v135 = arith.constant 2 : index
            %v136 = arith.addi %v48, %v135 : index
            %v137 = memref.load %w[%v136] : !w
            %v138 = arith.extf %v137 : f16 to f32
            %v139 = spirv.CompositeConstruct %v138, %v138, %v138, %v138 : (f32, f32, f32, f32) -> vector<4xf32>
            %v140 = arith.mulf %v134, %v139 : vector<4xf32>
            %v141 = arith.addf %v110, %v140 : vector<4xf32>
            %v142 = arith.addi %v49, %v135 : index
            %v143 = memref.load %w[%v142] : !w
            %v144 = arith.extf %v143 : f16 to f32
            %v145 = spirv.CompositeConstruct %v144, %v144, %v144, %v144 : (f32, f32, f32, f32) -> vector<4xf32>
            %v146 = arith.mulf %v134, %v145 : vector<4xf32>
            %v147 = arith.addf %v116, %v146 : vector<4xf32>
            %v148 = arith.constant 0 : index
            %v149 = arith.addi %v1, %v148 : index
            %v150 = arith.constant 960 : index
            %v151 = arith.muli %v149, %v150 : index
            %v152 = arith.addi %v45, %v151 : index
            %v153 = arith.constant -1 : index
            %v154 = arith.addi %v10, %v153 : index
            %v155 = arith.addi %v152, %v154 : index
            %v156 = memref.load %x[%v155] : !x
            %v157 = arith.constant -1 : index
            %v158 = arith.addi %v12, %v157 : index
            %v159 = arith.addi %v152, %v158 : index
            %v160 = memref.load %x[%v159] : !x
            %v161 = arith.constant -1 : index
            %v162 = arith.addi %v14, %v161 : index
            %v163 = arith.addi %v152, %v162 : index
            %v164 = memref.load %x[%v163] : !x
            %v165 = arith.constant -1 : index
            %v166 = arith.addi %v16, %v165 : index
            %v167 = arith.addi %v152, %v166 : index
            %v168 = memref.load %x[%v167] : !x
            %v169 = spirv.CompositeConstruct %v156, %v160, %v164, %v168 : (f16, f16, f16, f16) -> vector<4xf16>
            %v170 = arith.extf %v169 : vector<4xf16> to vector<4xf32>
            %v171 = arith.constant 3 : index
            %v172 = arith.addi %v48, %v171 : index
            %v173 = memref.load %w[%v172] : !w
            %v174 = arith.extf %v173 : f16 to f32
            %v175 = spirv.CompositeConstruct %v174, %v174, %v174, %v174 : (f32, f32, f32, f32) -> vector<4xf32>
            %v176 = arith.mulf %v170, %v175 : vector<4xf32>
            %v177 = arith.addf %v141, %v176 : vector<4xf32>
            %v178 = arith.addi %v49, %v171 : index
            %v179 = memref.load %w[%v178] : !w
            %v180 = arith.extf %v179 : f16 to f32
            %v181 = spirv.CompositeConstruct %v180, %v180, %v180, %v180 : (f32, f32, f32, f32) -> vector<4xf32>
            %v182 = arith.mulf %v170, %v181 : vector<4xf32>
            %v183 = arith.addf %v147, %v182 : vector<4xf32>
            %v184 = arith.constant 0 : index
            %v185 = arith.addi %v10, %v184 : index
            %v186 = arith.addi %v152, %v185 : index
            %v187 = memref.load %x[%v186] : !x
            %v188 = arith.constant 0 : index
            %v189 = arith.addi %v12, %v188 : index
            %v190 = arith.addi %v152, %v189 : index
            %v191 = memref.load %x[%v190] : !x
            %v192 = arith.constant 0 : index
            %v193 = arith.addi %v14, %v192 : index
            %v194 = arith.addi %v152, %v193 : index
            %v195 = memref.load %x[%v194] : !x
            %v196 = arith.constant 0 : index
            %v197 = arith.addi %v16, %v196 : index
            %v198 = arith.addi %v152, %v197 : index
            %v199 = memref.load %x[%v198] : !x
            %v200 = spirv.CompositeConstruct %v187, %v191, %v195, %v199 : (f16, f16, f16, f16) -> vector<4xf16>
            %v201 = arith.extf %v200 : vector<4xf16> to vector<4xf32>
            %v202 = arith.constant 4 : index
            %v203 = arith.addi %v48, %v202 : index
            %v204 = memref.load %w[%v203] : !w
            %v205 = arith.extf %v204 : f16 to f32
            %v206 = spirv.CompositeConstruct %v205, %v205, %v205, %v205 : (f32, f32, f32, f32) -> vector<4xf32>
            %v207 = arith.mulf %v201, %v206 : vector<4xf32>
            %v208 = arith.addf %v177, %v207 : vector<4xf32>
            %v209 = arith.addi %v49, %v202 : index
            %v210 = memref.load %w[%v209] : !w
            %v211 = arith.extf %v210 : f16 to f32
            %v212 = spirv.CompositeConstruct %v211, %v211, %v211, %v211 : (f32, f32, f32, f32) -> vector<4xf32>
            %v213 = arith.mulf %v201, %v212 : vector<4xf32>
            %v214 = arith.addf %v183, %v213 : vector<4xf32>
            %v215 = arith.constant 1 : index
            %v216 = arith.addi %v10, %v215 : index
            %v217 = arith.addi %v152, %v216 : index
            %v218 = memref.load %x[%v217] : !x
            %v219 = arith.constant 1 : index
            %v220 = arith.addi %v12, %v219 : index
            %v221 = arith.addi %v152, %v220 : index
            %v222 = memref.load %x[%v221] : !x
            %v223 = arith.constant 1 : index
            %v224 = arith.addi %v14, %v223 : index
            %v225 = arith.addi %v152, %v224 : index
            %v226 = memref.load %x[%v225] : !x
            %v227 = arith.constant 1 : index
            %v228 = arith.addi %v16, %v227 : index
            %v229 = arith.addi %v152, %v228 : index
            %v230 = memref.load %x[%v229] : !x
            %v231 = spirv.CompositeConstruct %v218, %v222, %v226, %v230 : (f16, f16, f16, f16) -> vector<4xf16>
            %v232 = arith.extf %v231 : vector<4xf16> to vector<4xf32>
            %v233 = arith.constant 5 : index
            %v234 = arith.addi %v48, %v233 : index
            %v235 = memref.load %w[%v234] : !w
            %v236 = arith.extf %v235 : f16 to f32
            %v237 = spirv.CompositeConstruct %v236, %v236, %v236, %v236 : (f32, f32, f32, f32) -> vector<4xf32>
            %v238 = arith.mulf %v232, %v237 : vector<4xf32>
            %v239 = arith.addf %v208, %v238 : vector<4xf32>
            %v240 = arith.addi %v49, %v233 : index
            %v241 = memref.load %w[%v240] : !w
            %v242 = arith.extf %v241 : f16 to f32
            %v243 = spirv.CompositeConstruct %v242, %v242, %v242, %v242 : (f32, f32, f32, f32) -> vector<4xf32>
            %v244 = arith.mulf %v232, %v243 : vector<4xf32>
            %v245 = arith.addf %v214, %v244 : vector<4xf32>
            %v246 = arith.constant 1 : index
            %v247 = arith.addi %v1, %v246 : index
            %v248 = arith.constant 960 : index
            %v249 = arith.muli %v247, %v248 : index
            %v250 = arith.addi %v45, %v249 : index
            %v251 = arith.constant -1 : index
            %v252 = arith.addi %v10, %v251 : index
            %v253 = arith.addi %v250, %v252 : index
            %v254 = memref.load %x[%v253] : !x
            %v255 = arith.constant -1 : index
            %v256 = arith.addi %v12, %v255 : index
            %v257 = arith.addi %v250, %v256 : index
            %v258 = memref.load %x[%v257] : !x
            %v259 = arith.constant -1 : index
            %v260 = arith.addi %v14, %v259 : index
            %v261 = arith.addi %v250, %v260 : index
            %v262 = memref.load %x[%v261] : !x
            %v263 = arith.constant -1 : index
            %v264 = arith.addi %v16, %v263 : index
            %v265 = arith.addi %v250, %v264 : index
            %v266 = memref.load %x[%v265] : !x
            %v267 = spirv.CompositeConstruct %v254, %v258, %v262, %v266 : (f16, f16, f16, f16) -> vector<4xf16>
            %v268 = arith.extf %v267 : vector<4xf16> to vector<4xf32>
            %v269 = arith.constant 6 : index
            %v270 = arith.addi %v48, %v269 : index
            %v271 = memref.load %w[%v270] : !w
            %v272 = arith.extf %v271 : f16 to f32
            %v273 = spirv.CompositeConstruct %v272, %v272, %v272, %v272 : (f32, f32, f32, f32) -> vector<4xf32>
            %v274 = arith.mulf %v268, %v273 : vector<4xf32>
            %v275 = arith.addf %v239, %v274 : vector<4xf32>
            %v276 = arith.addi %v49, %v269 : index
            %v277 = memref.load %w[%v276] : !w
            %v278 = arith.extf %v277 : f16 to f32
            %v279 = spirv.CompositeConstruct %v278, %v278, %v278, %v278 : (f32, f32, f32, f32) -> vector<4xf32>
            %v280 = arith.mulf %v268, %v279 : vector<4xf32>
            %v281 = arith.addf %v245, %v280 : vector<4xf32>
            %v282 = arith.constant 0 : index
            %v283 = arith.addi %v10, %v282 : index
            %v284 = arith.addi %v250, %v283 : index
            %v285 = memref.load %x[%v284] : !x
            %v286 = arith.constant 0 : index
            %v287 = arith.addi %v12, %v286 : index
            %v288 = arith.addi %v250, %v287 : index
            %v289 = memref.load %x[%v288] : !x
            %v290 = arith.constant 0 : index
            %v291 = arith.addi %v14, %v290 : index
            %v292 = arith.addi %v250, %v291 : index
            %v293 = memref.load %x[%v292] : !x
            %v294 = arith.constant 0 : index
            %v295 = arith.addi %v16, %v294 : index
            %v296 = arith.addi %v250, %v295 : index
            %v297 = memref.load %x[%v296] : !x
            %v298 = spirv.CompositeConstruct %v285, %v289, %v293, %v297 : (f16, f16, f16, f16) -> vector<4xf16>
            %v299 = arith.extf %v298 : vector<4xf16> to vector<4xf32>
            %v300 = arith.constant 7 : index
            %v301 = arith.addi %v48, %v300 : index
            %v302 = memref.load %w[%v301] : !w
            %v303 = arith.extf %v302 : f16 to f32
            %v304 = spirv.CompositeConstruct %v303, %v303, %v303, %v303 : (f32, f32, f32, f32) -> vector<4xf32>
            %v305 = arith.mulf %v299, %v304 : vector<4xf32>
            %v306 = arith.addf %v275, %v305 : vector<4xf32>
            %v307 = arith.addi %v49, %v300 : index
            %v308 = memref.load %w[%v307] : !w
            %v309 = arith.extf %v308 : f16 to f32
            %v310 = spirv.CompositeConstruct %v309, %v309, %v309, %v309 : (f32, f32, f32, f32) -> vector<4xf32>
            %v311 = arith.mulf %v299, %v310 : vector<4xf32>
            %v312 = arith.addf %v281, %v311 : vector<4xf32>
            %v313 = arith.constant 1 : index
            %v314 = arith.addi %v10, %v313 : index
            %v315 = arith.addi %v250, %v314 : index
            %v316 = memref.load %x[%v315] : !x
            %v317 = arith.constant 1 : index
            %v318 = arith.addi %v12, %v317 : index
            %v319 = arith.addi %v250, %v318 : index
            %v320 = memref.load %x[%v319] : !x
            %v321 = arith.constant 1 : index
            %v322 = arith.addi %v14, %v321 : index
            %v323 = arith.addi %v250, %v322 : index
            %v324 = memref.load %x[%v323] : !x
            %v325 = arith.constant 1 : index
            %v326 = arith.addi %v16, %v325 : index
            %v327 = arith.addi %v250, %v326 : index
            %v328 = memref.load %x[%v327] : !x
            %v329 = spirv.CompositeConstruct %v316, %v320, %v324, %v328 : (f16, f16, f16, f16) -> vector<4xf16>
            %v330 = arith.extf %v329 : vector<4xf16> to vector<4xf32>
            %v331 = arith.constant 8 : index
            %v332 = arith.addi %v48, %v331 : index
            %v333 = memref.load %w[%v332] : !w
            %v334 = arith.extf %v333 : f16 to f32
            %v335 = spirv.CompositeConstruct %v334, %v334, %v334, %v334 : (f32, f32, f32, f32) -> vector<4xf32>
            %v336 = arith.mulf %v330, %v335 : vector<4xf32>
            %v337 = arith.addf %v306, %v336 : vector<4xf32>
            %v338 = arith.addi %v49, %v331 : index
            %v339 = memref.load %w[%v338] : !w
            %v340 = arith.extf %v339 : f16 to f32
            %v341 = spirv.CompositeConstruct %v340, %v340, %v340, %v340 : (f32, f32, f32, f32) -> vector<4xf32>
            %v342 = arith.mulf %v330, %v341 : vector<4xf32>
            %v343 = arith.addf %v312, %v342 : vector<4xf32>
            scf.yield %v337, %v343 : vector<4xf32>, vector<4xf32>
          }
          scf.yield %sum#0, %sum#1 : vector<4xf32>, vector<4xf32>
        } else {
          %sum:2 = scf.for %ci = %v41 to %v42 step %v43 iter_args(%acc0 = %v35, %acc1 = %v35) -> (vector<4xf32>, vector<4xf32>) {
            %v344 = arith.constant 518400 : index
            %v345 = arith.muli %ci, %v344 : index
            %v346 = arith.constant 9 : index
            %v347 = arith.muli %ci, %v346 : index
            %v348 = arith.addi %v38, %v347 : index
            %v349 = arith.addi %v40, %v347 : index
            %v350 = arith.constant -1 : index
            %v351 = arith.addi %v1, %v350 : index
            %v352 = arith.constant 960 : index
            %v353 = arith.muli %v351, %v352 : index
            %v354 = arith.addi %v345, %v353 : index
            %v355 = arith.constant -1 : index
            %v356 = arith.addi %v10, %v355 : index
            %v357 = arith.addi %v354, %v356 : index
            %v358 = arith.constant 540 : index
            %v359 = arith.cmpi ult, %v351, %v358 : index
            %v360 = arith.constant 960 : index
            %v361 = arith.cmpi ult, %v356, %v360 : index
            %v362 = arith.andi %v359, %v361 : i1
            %v363 = scf.if %v362 -> f16 {
              %v364 = memref.load %x[%v357] : !x
              scf.yield %v364 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v365 = arith.constant -1 : index
            %v366 = arith.addi %v12, %v365 : index
            %v367 = arith.addi %v354, %v366 : index
            %v368 = arith.constant 540 : index
            %v369 = arith.cmpi ult, %v351, %v368 : index
            %v370 = arith.constant 960 : index
            %v371 = arith.cmpi ult, %v366, %v370 : index
            %v372 = arith.andi %v369, %v371 : i1
            %v373 = scf.if %v372 -> f16 {
              %v374 = memref.load %x[%v367] : !x
              scf.yield %v374 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v375 = arith.constant -1 : index
            %v376 = arith.addi %v14, %v375 : index
            %v377 = arith.addi %v354, %v376 : index
            %v378 = arith.constant 540 : index
            %v379 = arith.cmpi ult, %v351, %v378 : index
            %v380 = arith.constant 960 : index
            %v381 = arith.cmpi ult, %v376, %v380 : index
            %v382 = arith.andi %v379, %v381 : i1
            %v383 = scf.if %v382 -> f16 {
              %v384 = memref.load %x[%v377] : !x
              scf.yield %v384 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v385 = arith.constant -1 : index
            %v386 = arith.addi %v16, %v385 : index
            %v387 = arith.addi %v354, %v386 : index
            %v388 = arith.constant 540 : index
            %v389 = arith.cmpi ult, %v351, %v388 : index
            %v390 = arith.constant 960 : index
            %v391 = arith.cmpi ult, %v386, %v390 : index
            %v392 = arith.andi %v389, %v391 : i1
            %v393 = scf.if %v392 -> f16 {
              %v394 = memref.load %x[%v387] : !x
              scf.yield %v394 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v395 = spirv.CompositeConstruct %v363, %v373, %v383, %v393 : (f16, f16, f16, f16) -> vector<4xf16>
            %v396 = arith.extf %v395 : vector<4xf16> to vector<4xf32>
            %v397 = spirv.CompositeConstruct %v362, %v372, %v382, %v392 : (i1, i1, i1, i1) -> vector<4xi1>
            %v398 = arith.constant 0 : index
            %v399 = arith.addi %v348, %v398 : index
            %v400 = memref.load %w[%v399] : !w
            %v401 = arith.extf %v400 : f16 to f32
            %v402 = spirv.CompositeConstruct %v401, %v401, %v401, %v401 : (f32, f32, f32, f32) -> vector<4xf32>
            %v403 = arith.mulf %v396, %v402 : vector<4xf32>
            %v404 = arith.addf %acc0, %v403 : vector<4xf32>
            %v405 = arith.select %v397, %v404, %acc0 : vector<4xi1>, vector<4xf32>
            %v406 = arith.addi %v349, %v398 : index
            %v407 = memref.load %w[%v406] : !w
            %v408 = arith.extf %v407 : f16 to f32
            %v409 = spirv.CompositeConstruct %v408, %v408, %v408, %v408 : (f32, f32, f32, f32) -> vector<4xf32>
            %v410 = arith.mulf %v396, %v409 : vector<4xf32>
            %v411 = arith.addf %acc1, %v410 : vector<4xf32>
            %v412 = arith.select %v397, %v411, %acc1 : vector<4xi1>, vector<4xf32>
            %v413 = arith.constant 0 : index
            %v414 = arith.addi %v10, %v413 : index
            %v415 = arith.addi %v354, %v414 : index
            %v416 = arith.constant 540 : index
            %v417 = arith.cmpi ult, %v351, %v416 : index
            %v418 = arith.constant 960 : index
            %v419 = arith.cmpi ult, %v414, %v418 : index
            %v420 = arith.andi %v417, %v419 : i1
            %v421 = scf.if %v420 -> f16 {
              %v422 = memref.load %x[%v415] : !x
              scf.yield %v422 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v423 = arith.constant 0 : index
            %v424 = arith.addi %v12, %v423 : index
            %v425 = arith.addi %v354, %v424 : index
            %v426 = arith.constant 540 : index
            %v427 = arith.cmpi ult, %v351, %v426 : index
            %v428 = arith.constant 960 : index
            %v429 = arith.cmpi ult, %v424, %v428 : index
            %v430 = arith.andi %v427, %v429 : i1
            %v431 = scf.if %v430 -> f16 {
              %v432 = memref.load %x[%v425] : !x
              scf.yield %v432 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v433 = arith.constant 0 : index
            %v434 = arith.addi %v14, %v433 : index
            %v435 = arith.addi %v354, %v434 : index
            %v436 = arith.constant 540 : index
            %v437 = arith.cmpi ult, %v351, %v436 : index
            %v438 = arith.constant 960 : index
            %v439 = arith.cmpi ult, %v434, %v438 : index
            %v440 = arith.andi %v437, %v439 : i1
            %v441 = scf.if %v440 -> f16 {
              %v442 = memref.load %x[%v435] : !x
              scf.yield %v442 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v443 = arith.constant 0 : index
            %v444 = arith.addi %v16, %v443 : index
            %v445 = arith.addi %v354, %v444 : index
            %v446 = arith.constant 540 : index
            %v447 = arith.cmpi ult, %v351, %v446 : index
            %v448 = arith.constant 960 : index
            %v449 = arith.cmpi ult, %v444, %v448 : index
            %v450 = arith.andi %v447, %v449 : i1
            %v451 = scf.if %v450 -> f16 {
              %v452 = memref.load %x[%v445] : !x
              scf.yield %v452 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v453 = spirv.CompositeConstruct %v421, %v431, %v441, %v451 : (f16, f16, f16, f16) -> vector<4xf16>
            %v454 = arith.extf %v453 : vector<4xf16> to vector<4xf32>
            %v455 = spirv.CompositeConstruct %v420, %v430, %v440, %v450 : (i1, i1, i1, i1) -> vector<4xi1>
            %v456 = arith.constant 1 : index
            %v457 = arith.addi %v348, %v456 : index
            %v458 = memref.load %w[%v457] : !w
            %v459 = arith.extf %v458 : f16 to f32
            %v460 = spirv.CompositeConstruct %v459, %v459, %v459, %v459 : (f32, f32, f32, f32) -> vector<4xf32>
            %v461 = arith.mulf %v454, %v460 : vector<4xf32>
            %v462 = arith.addf %v405, %v461 : vector<4xf32>
            %v463 = arith.select %v455, %v462, %v405 : vector<4xi1>, vector<4xf32>
            %v464 = arith.addi %v349, %v456 : index
            %v465 = memref.load %w[%v464] : !w
            %v466 = arith.extf %v465 : f16 to f32
            %v467 = spirv.CompositeConstruct %v466, %v466, %v466, %v466 : (f32, f32, f32, f32) -> vector<4xf32>
            %v468 = arith.mulf %v454, %v467 : vector<4xf32>
            %v469 = arith.addf %v412, %v468 : vector<4xf32>
            %v470 = arith.select %v455, %v469, %v412 : vector<4xi1>, vector<4xf32>
            %v471 = arith.constant 1 : index
            %v472 = arith.addi %v10, %v471 : index
            %v473 = arith.addi %v354, %v472 : index
            %v474 = arith.constant 540 : index
            %v475 = arith.cmpi ult, %v351, %v474 : index
            %v476 = arith.constant 960 : index
            %v477 = arith.cmpi ult, %v472, %v476 : index
            %v478 = arith.andi %v475, %v477 : i1
            %v479 = scf.if %v478 -> f16 {
              %v480 = memref.load %x[%v473] : !x
              scf.yield %v480 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v481 = arith.constant 1 : index
            %v482 = arith.addi %v12, %v481 : index
            %v483 = arith.addi %v354, %v482 : index
            %v484 = arith.constant 540 : index
            %v485 = arith.cmpi ult, %v351, %v484 : index
            %v486 = arith.constant 960 : index
            %v487 = arith.cmpi ult, %v482, %v486 : index
            %v488 = arith.andi %v485, %v487 : i1
            %v489 = scf.if %v488 -> f16 {
              %v490 = memref.load %x[%v483] : !x
              scf.yield %v490 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v491 = arith.constant 1 : index
            %v492 = arith.addi %v14, %v491 : index
            %v493 = arith.addi %v354, %v492 : index
            %v494 = arith.constant 540 : index
            %v495 = arith.cmpi ult, %v351, %v494 : index
            %v496 = arith.constant 960 : index
            %v497 = arith.cmpi ult, %v492, %v496 : index
            %v498 = arith.andi %v495, %v497 : i1
            %v499 = scf.if %v498 -> f16 {
              %v500 = memref.load %x[%v493] : !x
              scf.yield %v500 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v501 = arith.constant 1 : index
            %v502 = arith.addi %v16, %v501 : index
            %v503 = arith.addi %v354, %v502 : index
            %v504 = arith.constant 540 : index
            %v505 = arith.cmpi ult, %v351, %v504 : index
            %v506 = arith.constant 960 : index
            %v507 = arith.cmpi ult, %v502, %v506 : index
            %v508 = arith.andi %v505, %v507 : i1
            %v509 = scf.if %v508 -> f16 {
              %v510 = memref.load %x[%v503] : !x
              scf.yield %v510 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v511 = spirv.CompositeConstruct %v479, %v489, %v499, %v509 : (f16, f16, f16, f16) -> vector<4xf16>
            %v512 = arith.extf %v511 : vector<4xf16> to vector<4xf32>
            %v513 = spirv.CompositeConstruct %v478, %v488, %v498, %v508 : (i1, i1, i1, i1) -> vector<4xi1>
            %v514 = arith.constant 2 : index
            %v515 = arith.addi %v348, %v514 : index
            %v516 = memref.load %w[%v515] : !w
            %v517 = arith.extf %v516 : f16 to f32
            %v518 = spirv.CompositeConstruct %v517, %v517, %v517, %v517 : (f32, f32, f32, f32) -> vector<4xf32>
            %v519 = arith.mulf %v512, %v518 : vector<4xf32>
            %v520 = arith.addf %v463, %v519 : vector<4xf32>
            %v521 = arith.select %v513, %v520, %v463 : vector<4xi1>, vector<4xf32>
            %v522 = arith.addi %v349, %v514 : index
            %v523 = memref.load %w[%v522] : !w
            %v524 = arith.extf %v523 : f16 to f32
            %v525 = spirv.CompositeConstruct %v524, %v524, %v524, %v524 : (f32, f32, f32, f32) -> vector<4xf32>
            %v526 = arith.mulf %v512, %v525 : vector<4xf32>
            %v527 = arith.addf %v470, %v526 : vector<4xf32>
            %v528 = arith.select %v513, %v527, %v470 : vector<4xi1>, vector<4xf32>
            %v529 = arith.constant 0 : index
            %v530 = arith.addi %v1, %v529 : index
            %v531 = arith.constant 960 : index
            %v532 = arith.muli %v530, %v531 : index
            %v533 = arith.addi %v345, %v532 : index
            %v534 = arith.constant -1 : index
            %v535 = arith.addi %v10, %v534 : index
            %v536 = arith.addi %v533, %v535 : index
            %v537 = arith.constant 540 : index
            %v538 = arith.cmpi ult, %v530, %v537 : index
            %v539 = arith.constant 960 : index
            %v540 = arith.cmpi ult, %v535, %v539 : index
            %v541 = arith.andi %v538, %v540 : i1
            %v542 = scf.if %v541 -> f16 {
              %v543 = memref.load %x[%v536] : !x
              scf.yield %v543 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v544 = arith.constant -1 : index
            %v545 = arith.addi %v12, %v544 : index
            %v546 = arith.addi %v533, %v545 : index
            %v547 = arith.constant 540 : index
            %v548 = arith.cmpi ult, %v530, %v547 : index
            %v549 = arith.constant 960 : index
            %v550 = arith.cmpi ult, %v545, %v549 : index
            %v551 = arith.andi %v548, %v550 : i1
            %v552 = scf.if %v551 -> f16 {
              %v553 = memref.load %x[%v546] : !x
              scf.yield %v553 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v554 = arith.constant -1 : index
            %v555 = arith.addi %v14, %v554 : index
            %v556 = arith.addi %v533, %v555 : index
            %v557 = arith.constant 540 : index
            %v558 = arith.cmpi ult, %v530, %v557 : index
            %v559 = arith.constant 960 : index
            %v560 = arith.cmpi ult, %v555, %v559 : index
            %v561 = arith.andi %v558, %v560 : i1
            %v562 = scf.if %v561 -> f16 {
              %v563 = memref.load %x[%v556] : !x
              scf.yield %v563 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v564 = arith.constant -1 : index
            %v565 = arith.addi %v16, %v564 : index
            %v566 = arith.addi %v533, %v565 : index
            %v567 = arith.constant 540 : index
            %v568 = arith.cmpi ult, %v530, %v567 : index
            %v569 = arith.constant 960 : index
            %v570 = arith.cmpi ult, %v565, %v569 : index
            %v571 = arith.andi %v568, %v570 : i1
            %v572 = scf.if %v571 -> f16 {
              %v573 = memref.load %x[%v566] : !x
              scf.yield %v573 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v574 = spirv.CompositeConstruct %v542, %v552, %v562, %v572 : (f16, f16, f16, f16) -> vector<4xf16>
            %v575 = arith.extf %v574 : vector<4xf16> to vector<4xf32>
            %v576 = spirv.CompositeConstruct %v541, %v551, %v561, %v571 : (i1, i1, i1, i1) -> vector<4xi1>
            %v577 = arith.constant 3 : index
            %v578 = arith.addi %v348, %v577 : index
            %v579 = memref.load %w[%v578] : !w
            %v580 = arith.extf %v579 : f16 to f32
            %v581 = spirv.CompositeConstruct %v580, %v580, %v580, %v580 : (f32, f32, f32, f32) -> vector<4xf32>
            %v582 = arith.mulf %v575, %v581 : vector<4xf32>
            %v583 = arith.addf %v521, %v582 : vector<4xf32>
            %v584 = arith.select %v576, %v583, %v521 : vector<4xi1>, vector<4xf32>
            %v585 = arith.addi %v349, %v577 : index
            %v586 = memref.load %w[%v585] : !w
            %v587 = arith.extf %v586 : f16 to f32
            %v588 = spirv.CompositeConstruct %v587, %v587, %v587, %v587 : (f32, f32, f32, f32) -> vector<4xf32>
            %v589 = arith.mulf %v575, %v588 : vector<4xf32>
            %v590 = arith.addf %v528, %v589 : vector<4xf32>
            %v591 = arith.select %v576, %v590, %v528 : vector<4xi1>, vector<4xf32>
            %v592 = arith.constant 0 : index
            %v593 = arith.addi %v10, %v592 : index
            %v594 = arith.addi %v533, %v593 : index
            %v595 = arith.constant 540 : index
            %v596 = arith.cmpi ult, %v530, %v595 : index
            %v597 = arith.constant 960 : index
            %v598 = arith.cmpi ult, %v593, %v597 : index
            %v599 = arith.andi %v596, %v598 : i1
            %v600 = scf.if %v599 -> f16 {
              %v601 = memref.load %x[%v594] : !x
              scf.yield %v601 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v602 = arith.constant 0 : index
            %v603 = arith.addi %v12, %v602 : index
            %v604 = arith.addi %v533, %v603 : index
            %v605 = arith.constant 540 : index
            %v606 = arith.cmpi ult, %v530, %v605 : index
            %v607 = arith.constant 960 : index
            %v608 = arith.cmpi ult, %v603, %v607 : index
            %v609 = arith.andi %v606, %v608 : i1
            %v610 = scf.if %v609 -> f16 {
              %v611 = memref.load %x[%v604] : !x
              scf.yield %v611 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v612 = arith.constant 0 : index
            %v613 = arith.addi %v14, %v612 : index
            %v614 = arith.addi %v533, %v613 : index
            %v615 = arith.constant 540 : index
            %v616 = arith.cmpi ult, %v530, %v615 : index
            %v617 = arith.constant 960 : index
            %v618 = arith.cmpi ult, %v613, %v617 : index
            %v619 = arith.andi %v616, %v618 : i1
            %v620 = scf.if %v619 -> f16 {
              %v621 = memref.load %x[%v614] : !x
              scf.yield %v621 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v622 = arith.constant 0 : index
            %v623 = arith.addi %v16, %v622 : index
            %v624 = arith.addi %v533, %v623 : index
            %v625 = arith.constant 540 : index
            %v626 = arith.cmpi ult, %v530, %v625 : index
            %v627 = arith.constant 960 : index
            %v628 = arith.cmpi ult, %v623, %v627 : index
            %v629 = arith.andi %v626, %v628 : i1
            %v630 = scf.if %v629 -> f16 {
              %v631 = memref.load %x[%v624] : !x
              scf.yield %v631 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v632 = spirv.CompositeConstruct %v600, %v610, %v620, %v630 : (f16, f16, f16, f16) -> vector<4xf16>
            %v633 = arith.extf %v632 : vector<4xf16> to vector<4xf32>
            %v634 = spirv.CompositeConstruct %v599, %v609, %v619, %v629 : (i1, i1, i1, i1) -> vector<4xi1>
            %v635 = arith.constant 4 : index
            %v636 = arith.addi %v348, %v635 : index
            %v637 = memref.load %w[%v636] : !w
            %v638 = arith.extf %v637 : f16 to f32
            %v639 = spirv.CompositeConstruct %v638, %v638, %v638, %v638 : (f32, f32, f32, f32) -> vector<4xf32>
            %v640 = arith.mulf %v633, %v639 : vector<4xf32>
            %v641 = arith.addf %v584, %v640 : vector<4xf32>
            %v642 = arith.select %v634, %v641, %v584 : vector<4xi1>, vector<4xf32>
            %v643 = arith.addi %v349, %v635 : index
            %v644 = memref.load %w[%v643] : !w
            %v645 = arith.extf %v644 : f16 to f32
            %v646 = spirv.CompositeConstruct %v645, %v645, %v645, %v645 : (f32, f32, f32, f32) -> vector<4xf32>
            %v647 = arith.mulf %v633, %v646 : vector<4xf32>
            %v648 = arith.addf %v591, %v647 : vector<4xf32>
            %v649 = arith.select %v634, %v648, %v591 : vector<4xi1>, vector<4xf32>
            %v650 = arith.constant 1 : index
            %v651 = arith.addi %v10, %v650 : index
            %v652 = arith.addi %v533, %v651 : index
            %v653 = arith.constant 540 : index
            %v654 = arith.cmpi ult, %v530, %v653 : index
            %v655 = arith.constant 960 : index
            %v656 = arith.cmpi ult, %v651, %v655 : index
            %v657 = arith.andi %v654, %v656 : i1
            %v658 = scf.if %v657 -> f16 {
              %v659 = memref.load %x[%v652] : !x
              scf.yield %v659 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v660 = arith.constant 1 : index
            %v661 = arith.addi %v12, %v660 : index
            %v662 = arith.addi %v533, %v661 : index
            %v663 = arith.constant 540 : index
            %v664 = arith.cmpi ult, %v530, %v663 : index
            %v665 = arith.constant 960 : index
            %v666 = arith.cmpi ult, %v661, %v665 : index
            %v667 = arith.andi %v664, %v666 : i1
            %v668 = scf.if %v667 -> f16 {
              %v669 = memref.load %x[%v662] : !x
              scf.yield %v669 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v670 = arith.constant 1 : index
            %v671 = arith.addi %v14, %v670 : index
            %v672 = arith.addi %v533, %v671 : index
            %v673 = arith.constant 540 : index
            %v674 = arith.cmpi ult, %v530, %v673 : index
            %v675 = arith.constant 960 : index
            %v676 = arith.cmpi ult, %v671, %v675 : index
            %v677 = arith.andi %v674, %v676 : i1
            %v678 = scf.if %v677 -> f16 {
              %v679 = memref.load %x[%v672] : !x
              scf.yield %v679 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v680 = arith.constant 1 : index
            %v681 = arith.addi %v16, %v680 : index
            %v682 = arith.addi %v533, %v681 : index
            %v683 = arith.constant 540 : index
            %v684 = arith.cmpi ult, %v530, %v683 : index
            %v685 = arith.constant 960 : index
            %v686 = arith.cmpi ult, %v681, %v685 : index
            %v687 = arith.andi %v684, %v686 : i1
            %v688 = scf.if %v687 -> f16 {
              %v689 = memref.load %x[%v682] : !x
              scf.yield %v689 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v690 = spirv.CompositeConstruct %v658, %v668, %v678, %v688 : (f16, f16, f16, f16) -> vector<4xf16>
            %v691 = arith.extf %v690 : vector<4xf16> to vector<4xf32>
            %v692 = spirv.CompositeConstruct %v657, %v667, %v677, %v687 : (i1, i1, i1, i1) -> vector<4xi1>
            %v693 = arith.constant 5 : index
            %v694 = arith.addi %v348, %v693 : index
            %v695 = memref.load %w[%v694] : !w
            %v696 = arith.extf %v695 : f16 to f32
            %v697 = spirv.CompositeConstruct %v696, %v696, %v696, %v696 : (f32, f32, f32, f32) -> vector<4xf32>
            %v698 = arith.mulf %v691, %v697 : vector<4xf32>
            %v699 = arith.addf %v642, %v698 : vector<4xf32>
            %v700 = arith.select %v692, %v699, %v642 : vector<4xi1>, vector<4xf32>
            %v701 = arith.addi %v349, %v693 : index
            %v702 = memref.load %w[%v701] : !w
            %v703 = arith.extf %v702 : f16 to f32
            %v704 = spirv.CompositeConstruct %v703, %v703, %v703, %v703 : (f32, f32, f32, f32) -> vector<4xf32>
            %v705 = arith.mulf %v691, %v704 : vector<4xf32>
            %v706 = arith.addf %v649, %v705 : vector<4xf32>
            %v707 = arith.select %v692, %v706, %v649 : vector<4xi1>, vector<4xf32>
            %v708 = arith.constant 1 : index
            %v709 = arith.addi %v1, %v708 : index
            %v710 = arith.constant 960 : index
            %v711 = arith.muli %v709, %v710 : index
            %v712 = arith.addi %v345, %v711 : index
            %v713 = arith.constant -1 : index
            %v714 = arith.addi %v10, %v713 : index
            %v715 = arith.addi %v712, %v714 : index
            %v716 = arith.constant 540 : index
            %v717 = arith.cmpi ult, %v709, %v716 : index
            %v718 = arith.constant 960 : index
            %v719 = arith.cmpi ult, %v714, %v718 : index
            %v720 = arith.andi %v717, %v719 : i1
            %v721 = scf.if %v720 -> f16 {
              %v722 = memref.load %x[%v715] : !x
              scf.yield %v722 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v723 = arith.constant -1 : index
            %v724 = arith.addi %v12, %v723 : index
            %v725 = arith.addi %v712, %v724 : index
            %v726 = arith.constant 540 : index
            %v727 = arith.cmpi ult, %v709, %v726 : index
            %v728 = arith.constant 960 : index
            %v729 = arith.cmpi ult, %v724, %v728 : index
            %v730 = arith.andi %v727, %v729 : i1
            %v731 = scf.if %v730 -> f16 {
              %v732 = memref.load %x[%v725] : !x
              scf.yield %v732 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v733 = arith.constant -1 : index
            %v734 = arith.addi %v14, %v733 : index
            %v735 = arith.addi %v712, %v734 : index
            %v736 = arith.constant 540 : index
            %v737 = arith.cmpi ult, %v709, %v736 : index
            %v738 = arith.constant 960 : index
            %v739 = arith.cmpi ult, %v734, %v738 : index
            %v740 = arith.andi %v737, %v739 : i1
            %v741 = scf.if %v740 -> f16 {
              %v742 = memref.load %x[%v735] : !x
              scf.yield %v742 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v743 = arith.constant -1 : index
            %v744 = arith.addi %v16, %v743 : index
            %v745 = arith.addi %v712, %v744 : index
            %v746 = arith.constant 540 : index
            %v747 = arith.cmpi ult, %v709, %v746 : index
            %v748 = arith.constant 960 : index
            %v749 = arith.cmpi ult, %v744, %v748 : index
            %v750 = arith.andi %v747, %v749 : i1
            %v751 = scf.if %v750 -> f16 {
              %v752 = memref.load %x[%v745] : !x
              scf.yield %v752 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v753 = spirv.CompositeConstruct %v721, %v731, %v741, %v751 : (f16, f16, f16, f16) -> vector<4xf16>
            %v754 = arith.extf %v753 : vector<4xf16> to vector<4xf32>
            %v755 = spirv.CompositeConstruct %v720, %v730, %v740, %v750 : (i1, i1, i1, i1) -> vector<4xi1>
            %v756 = arith.constant 6 : index
            %v757 = arith.addi %v348, %v756 : index
            %v758 = memref.load %w[%v757] : !w
            %v759 = arith.extf %v758 : f16 to f32
            %v760 = spirv.CompositeConstruct %v759, %v759, %v759, %v759 : (f32, f32, f32, f32) -> vector<4xf32>
            %v761 = arith.mulf %v754, %v760 : vector<4xf32>
            %v762 = arith.addf %v700, %v761 : vector<4xf32>
            %v763 = arith.select %v755, %v762, %v700 : vector<4xi1>, vector<4xf32>
            %v764 = arith.addi %v349, %v756 : index
            %v765 = memref.load %w[%v764] : !w
            %v766 = arith.extf %v765 : f16 to f32
            %v767 = spirv.CompositeConstruct %v766, %v766, %v766, %v766 : (f32, f32, f32, f32) -> vector<4xf32>
            %v768 = arith.mulf %v754, %v767 : vector<4xf32>
            %v769 = arith.addf %v707, %v768 : vector<4xf32>
            %v770 = arith.select %v755, %v769, %v707 : vector<4xi1>, vector<4xf32>
            %v771 = arith.constant 0 : index
            %v772 = arith.addi %v10, %v771 : index
            %v773 = arith.addi %v712, %v772 : index
            %v774 = arith.constant 540 : index
            %v775 = arith.cmpi ult, %v709, %v774 : index
            %v776 = arith.constant 960 : index
            %v777 = arith.cmpi ult, %v772, %v776 : index
            %v778 = arith.andi %v775, %v777 : i1
            %v779 = scf.if %v778 -> f16 {
              %v780 = memref.load %x[%v773] : !x
              scf.yield %v780 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v781 = arith.constant 0 : index
            %v782 = arith.addi %v12, %v781 : index
            %v783 = arith.addi %v712, %v782 : index
            %v784 = arith.constant 540 : index
            %v785 = arith.cmpi ult, %v709, %v784 : index
            %v786 = arith.constant 960 : index
            %v787 = arith.cmpi ult, %v782, %v786 : index
            %v788 = arith.andi %v785, %v787 : i1
            %v789 = scf.if %v788 -> f16 {
              %v790 = memref.load %x[%v783] : !x
              scf.yield %v790 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v791 = arith.constant 0 : index
            %v792 = arith.addi %v14, %v791 : index
            %v793 = arith.addi %v712, %v792 : index
            %v794 = arith.constant 540 : index
            %v795 = arith.cmpi ult, %v709, %v794 : index
            %v796 = arith.constant 960 : index
            %v797 = arith.cmpi ult, %v792, %v796 : index
            %v798 = arith.andi %v795, %v797 : i1
            %v799 = scf.if %v798 -> f16 {
              %v800 = memref.load %x[%v793] : !x
              scf.yield %v800 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v801 = arith.constant 0 : index
            %v802 = arith.addi %v16, %v801 : index
            %v803 = arith.addi %v712, %v802 : index
            %v804 = arith.constant 540 : index
            %v805 = arith.cmpi ult, %v709, %v804 : index
            %v806 = arith.constant 960 : index
            %v807 = arith.cmpi ult, %v802, %v806 : index
            %v808 = arith.andi %v805, %v807 : i1
            %v809 = scf.if %v808 -> f16 {
              %v810 = memref.load %x[%v803] : !x
              scf.yield %v810 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v811 = spirv.CompositeConstruct %v779, %v789, %v799, %v809 : (f16, f16, f16, f16) -> vector<4xf16>
            %v812 = arith.extf %v811 : vector<4xf16> to vector<4xf32>
            %v813 = spirv.CompositeConstruct %v778, %v788, %v798, %v808 : (i1, i1, i1, i1) -> vector<4xi1>
            %v814 = arith.constant 7 : index
            %v815 = arith.addi %v348, %v814 : index
            %v816 = memref.load %w[%v815] : !w
            %v817 = arith.extf %v816 : f16 to f32
            %v818 = spirv.CompositeConstruct %v817, %v817, %v817, %v817 : (f32, f32, f32, f32) -> vector<4xf32>
            %v819 = arith.mulf %v812, %v818 : vector<4xf32>
            %v820 = arith.addf %v763, %v819 : vector<4xf32>
            %v821 = arith.select %v813, %v820, %v763 : vector<4xi1>, vector<4xf32>
            %v822 = arith.addi %v349, %v814 : index
            %v823 = memref.load %w[%v822] : !w
            %v824 = arith.extf %v823 : f16 to f32
            %v825 = spirv.CompositeConstruct %v824, %v824, %v824, %v824 : (f32, f32, f32, f32) -> vector<4xf32>
            %v826 = arith.mulf %v812, %v825 : vector<4xf32>
            %v827 = arith.addf %v770, %v826 : vector<4xf32>
            %v828 = arith.select %v813, %v827, %v770 : vector<4xi1>, vector<4xf32>
            %v829 = arith.constant 1 : index
            %v830 = arith.addi %v10, %v829 : index
            %v831 = arith.addi %v712, %v830 : index
            %v832 = arith.constant 540 : index
            %v833 = arith.cmpi ult, %v709, %v832 : index
            %v834 = arith.constant 960 : index
            %v835 = arith.cmpi ult, %v830, %v834 : index
            %v836 = arith.andi %v833, %v835 : i1
            %v837 = scf.if %v836 -> f16 {
              %v838 = memref.load %x[%v831] : !x
              scf.yield %v838 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v839 = arith.constant 1 : index
            %v840 = arith.addi %v12, %v839 : index
            %v841 = arith.addi %v712, %v840 : index
            %v842 = arith.constant 540 : index
            %v843 = arith.cmpi ult, %v709, %v842 : index
            %v844 = arith.constant 960 : index
            %v845 = arith.cmpi ult, %v840, %v844 : index
            %v846 = arith.andi %v843, %v845 : i1
            %v847 = scf.if %v846 -> f16 {
              %v848 = memref.load %x[%v841] : !x
              scf.yield %v848 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v849 = arith.constant 1 : index
            %v850 = arith.addi %v14, %v849 : index
            %v851 = arith.addi %v712, %v850 : index
            %v852 = arith.constant 540 : index
            %v853 = arith.cmpi ult, %v709, %v852 : index
            %v854 = arith.constant 960 : index
            %v855 = arith.cmpi ult, %v850, %v854 : index
            %v856 = arith.andi %v853, %v855 : i1
            %v857 = scf.if %v856 -> f16 {
              %v858 = memref.load %x[%v851] : !x
              scf.yield %v858 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v859 = arith.constant 1 : index
            %v860 = arith.addi %v16, %v859 : index
            %v861 = arith.addi %v712, %v860 : index
            %v862 = arith.constant 540 : index
            %v863 = arith.cmpi ult, %v709, %v862 : index
            %v864 = arith.constant 960 : index
            %v865 = arith.cmpi ult, %v860, %v864 : index
            %v866 = arith.andi %v863, %v865 : i1
            %v867 = scf.if %v866 -> f16 {
              %v868 = memref.load %x[%v861] : !x
              scf.yield %v868 : f16
            } else {
              scf.yield %v36 : f16
            }
            %v869 = spirv.CompositeConstruct %v837, %v847, %v857, %v867 : (f16, f16, f16, f16) -> vector<4xf16>
            %v870 = arith.extf %v869 : vector<4xf16> to vector<4xf32>
            %v871 = spirv.CompositeConstruct %v836, %v846, %v856, %v866 : (i1, i1, i1, i1) -> vector<4xi1>
            %v872 = arith.constant 8 : index
            %v873 = arith.addi %v348, %v872 : index
            %v874 = memref.load %w[%v873] : !w
            %v875 = arith.extf %v874 : f16 to f32
            %v876 = spirv.CompositeConstruct %v875, %v875, %v875, %v875 : (f32, f32, f32, f32) -> vector<4xf32>
            %v877 = arith.mulf %v870, %v876 : vector<4xf32>
            %v878 = arith.addf %v821, %v877 : vector<4xf32>
            %v879 = arith.select %v871, %v878, %v821 : vector<4xi1>, vector<4xf32>
            %v880 = arith.addi %v349, %v872 : index
            %v881 = memref.load %w[%v880] : !w
            %v882 = arith.extf %v881 : f16 to f32
            %v883 = spirv.CompositeConstruct %v882, %v882, %v882, %v882 : (f32, f32, f32, f32) -> vector<4xf32>
            %v884 = arith.mulf %v870, %v883 : vector<4xf32>
            %v885 = arith.addf %v828, %v884 : vector<4xf32>
            %v886 = arith.select %v871, %v885, %v828 : vector<4xi1>, vector<4xf32>
            scf.yield %v879, %v886 : vector<4xf32>, vector<4xf32>
          }
          scf.yield %sum#0, %sum#1 : vector<4xf32>, vector<4xf32>
        }
        %v887 = arith.constant 960 : index
        %v888 = arith.muli %v1, %v887 : index
        %v889 = memref.load %b[%v6] : !b
        %v890 = arith.extf %v889 : f16 to f32
        %v891 = spirv.CompositeConstruct %v890, %v890, %v890, %v890 : (f32, f32, f32, f32) -> vector<4xf32>
        %v892 = arith.addf %outputs#0, %v891 : vector<4xf32>
        %v893 = arith.truncf %v892 : vector<4xf32> to vector<4xf16>
        %v894 = arith.constant 518400 : index
        %v895 = arith.muli %v6, %v894 : index
        %v896 = arith.addi %v895, %v888 : index
        %v897 = spirv.CompositeExtract %v893[0 : i32] : vector<4xf16>
        %v898 = arith.addi %v896, %v10 : index
        memref.store %v897, %out[%v898] : !out
        %v899 = spirv.CompositeExtract %v893[1 : i32] : vector<4xf16>
        %v900 = arith.addi %v896, %v12 : index
        memref.store %v899, %out[%v900] : !out
        %v901 = spirv.CompositeExtract %v893[2 : i32] : vector<4xf16>
        %v902 = arith.addi %v896, %v14 : index
        memref.store %v901, %out[%v902] : !out
        %v903 = spirv.CompositeExtract %v893[3 : i32] : vector<4xf16>
        %v904 = arith.addi %v896, %v16 : index
        memref.store %v903, %out[%v904] : !out
        %v905 = memref.load %b[%v8] : !b
        %v906 = arith.extf %v905 : f16 to f32
        %v907 = spirv.CompositeConstruct %v906, %v906, %v906, %v906 : (f32, f32, f32, f32) -> vector<4xf32>
        %v908 = arith.addf %outputs#1, %v907 : vector<4xf32>
        %v909 = arith.truncf %v908 : vector<4xf32> to vector<4xf16>
        %v910 = arith.constant 518400 : index
        %v911 = arith.muli %v8, %v910 : index
        %v912 = arith.addi %v911, %v888 : index
        %v913 = spirv.CompositeExtract %v909[0 : i32] : vector<4xf16>
        %v914 = arith.addi %v912, %v10 : index
        memref.store %v913, %out[%v914] : !out
        %v915 = spirv.CompositeExtract %v909[1 : i32] : vector<4xf16>
        %v916 = arith.addi %v912, %v12 : index
        memref.store %v915, %out[%v916] : !out
        %v917 = spirv.CompositeExtract %v909[2 : i32] : vector<4xf16>
        %v918 = arith.addi %v912, %v14 : index
        memref.store %v917, %out[%v918] : !out
        %v919 = spirv.CompositeExtract %v909[3 : i32] : vector<4xf16>
        %v920 = arith.addi %v912, %v16 : index
        memref.store %v919, %out[%v920] : !out
      }
      gpu.return
    }
  }
}
