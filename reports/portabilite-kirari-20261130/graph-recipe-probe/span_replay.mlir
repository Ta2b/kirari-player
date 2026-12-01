!values = memref<?xf32, #spirv.storage_class<StorageBuffer>>
!params = memref<8xi32, #spirv.storage_class<StorageBuffer>>

module attributes {gpu.container_module, spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>} {
  gpu.module @span_replay {
    gpu.func @main(%source: !values, %weight: !values, %bias: !values, %destination: !values,
                   %aux0: !values, %aux1: !values, %aux2: !values, %params: !params) kernel
      attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [64,1,1]>} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c5 = arith.constant 5 : index
      %c6 = arith.constant 6 : index
      %c7 = arith.constant 7 : index
      %c16 = arith.constant 16 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c192 = arith.constant 192 : index
      %c256 = arith.constant 256 : index
      %zero = arith.constant 0.0 : f32
      %op_i32 = memref.load %params[%c0] : !params
      %first_i32 = memref.load %params[%c1] : !params
      %end_i32 = memref.load %params[%c2] : !params
      %inputs_i32 = memref.load %params[%c3] : !params
      %outputs_i32 = memref.load %params[%c4] : !params
      %taps_i32 = memref.load %params[%c5] : !params
      %width_i32 = memref.load %params[%c6] : !params
      %height_i32 = memref.load %params[%c7] : !params
      %op = arith.index_castui %op_i32 : i32 to index
      %first = arith.index_castui %first_i32 : i32 to index
      %end = arith.index_castui %end_i32 : i32 to index
      %inputs = arith.index_castui %inputs_i32 : i32 to index
      %outputs = arith.index_castui %outputs_i32 : i32 to index
      %taps = arith.index_castui %taps_i32 : i32 to index
      %width = arith.index_castui %width_i32 : i32 to index
      %height = arith.index_castui %height_i32 : i32 to index
      %bx = gpu.block_id x
      %by = gpu.block_id y
      %grid_x = gpu.grid_dim x
      %tx = gpu.thread_id x
      %grid_row = arith.muli %by, %grid_x : index
      %group = arith.addi %grid_row, %bx : index
      %offset = arith.muli %group, %c64 : index
      %index = arith.addi %offset, %tx : index
      %rows = arith.subi %end, %first : index
      %band = arith.muli %rows, %width : index
      %co = arith.divui %index, %band : index
      %valid = arith.cmpi ult, %co, %outputs : index
      scf.if %valid {
        %x = arith.remui %index, %width : index
        %index_y = arith.divui %index, %width : index
        %local_y = arith.remui %index_y, %rows : index
        %y = arith.addi %local_y, %first : index
        %plane = arith.muli %width, %height : index
        %row = arith.muli %y, %width : index
        %pixel = arith.addi %row, %x : index
        %output_base = arith.muli %co, %plane : index
        %output_index = arith.addi %output_base, %pixel : index
        %unpack = arith.cmpi eq, %op, %c4 : index
        %copy = arith.cmpi eq, %op, %c5 : index
        %cat = arith.cmpi eq, %op, %c3 : index
        %relu = arith.cmpi eq, %op, %c1 : index
        %gate = arith.cmpi eq, %op, %c2 : index
        %shuffle = arith.cmpi eq, %op, %c6 : index
        %value = scf.if %unpack -> f32 {
          %input_channel = arith.divui %co, %c4 : index
          %sub_y = arith.divui %co, %c2 : index
          %phase_y = arith.remui %sub_y, %c2 : index
          %phase_x = arith.remui %co, %c2 : index
          %y2 = arith.muli %y, %c2 : index
          %sy = arith.addi %y2, %phase_y : index
          %x2 = arith.muli %x, %c2 : index
          %sx = arith.addi %x2, %phase_x : index
          %w2 = arith.muli %width, %c2 : index
          %input_row = arith.muli %sy, %w2 : index
          %p4 = arith.muli %plane, %c4 : index
          %input_base = arith.muli %input_channel, %p4 : index
          %base_row = arith.addi %input_base, %input_row : index
          %source_index = arith.addi %base_row, %sx : index
          %v = memref.load %source[%source_index] : !values
          scf.yield %v : f32
        } else {
          %not_unpack = scf.if %copy -> f32 {
            %v = memref.load %source[%output_index] : !values
            scf.yield %v : f32
          } else {
            %offset_bias = memref.load %bias[%co] : !values
            %computed = scf.if %cat -> f32 {
              %filter_base = arith.muli %co, %c256 : index
              %result = scf.for %ci = %c0 to %c64 step %c1 iter_args(%sum = %offset_bias) -> f32 {
                %plane_base = arith.muli %ci, %plane : index
                %operand_index = arith.addi %plane_base, %pixel : index
                %filter0 = arith.addi %filter_base, %ci : index
                %filter1 = arith.addi %filter0, %c64 : index
                %filter2 = arith.addi %filter0, %c128 : index
                %filter3 = arith.addi %filter0, %c192 : index
                %a = memref.load %source[%operand_index] : !values
                %b = memref.load %aux0[%operand_index] : !values
                %c = memref.load %aux1[%operand_index] : !values
                %d = memref.load %aux2[%operand_index] : !values
                %wa = memref.load %weight[%filter0] : !values
                %wb = memref.load %weight[%filter1] : !values
                %wc = memref.load %weight[%filter2] : !values
                %wd = memref.load %weight[%filter3] : !values
                %sum_a = spirv.GL.Fma %a, %wa, %sum : f32
                %sum_b = spirv.GL.Fma %b, %wb, %sum_a : f32
                %sum_c = spirv.GL.Fma %c, %wc, %sum_b : f32
                %sum_d = spirv.GL.Fma %d, %wd, %sum_c : f32
                scf.yield %sum_d : f32
              }
              scf.yield %result : f32
            } else {
              %pad = arith.divui %taps, %c2 : index
              %tap_area = arith.muli %taps, %taps : index
              %filter_span = arith.muli %inputs, %tap_area : index
              %filter_base = arith.muli %co, %filter_span : index
              %result = scf.for %k = %c0 to %filter_span step %c1 iter_args(%sum = %offset_bias) -> f32 {
                %ci = arith.divui %k, %tap_area : index
                %tap = arith.remui %k, %tap_area : index
                %ky = arith.divui %tap, %taps : index
                %kx = arith.remui %tap, %taps : index
                %y_offset = arith.addi %y, %ky : index
                %sy = arith.subi %y_offset, %pad : index
                %x_offset = arith.addi %x, %kx : index
                %sx = arith.subi %x_offset, %pad : index
                %y_valid = arith.cmpi ult, %sy, %height : index
                %x_valid = arith.cmpi ult, %sx, %width : index
                %within = arith.andi %y_valid, %x_valid : i1
                %next = scf.if %within -> f32 {
                  %plane_base = arith.muli %ci, %plane : index
                  %line = arith.muli %sy, %width : index
                  %base_row = arith.addi %plane_base, %line : index
                  %source_index = arith.addi %base_row, %sx : index
                  %filter_index = arith.addi %filter_base, %k : index
                  %a = memref.load %source[%source_index] : !values
                  %w = memref.load %weight[%filter_index] : !values
                  %v = spirv.GL.Fma %a, %w, %sum : f32
                  scf.yield %v : f32
                } else {
                  scf.yield %sum : f32
                }
                scf.yield %next : f32
              }
              %activated = scf.if %gate -> f32 {
                %c3v = memref.load %source[%output_index] : !values
                %skip = memref.load %aux0[%output_index] : !values
                %residual = arith.addf %c3v, %skip : f32
                %gain = spirv.GL.Tanh %result : f32
                %gated = arith.mulf %residual, %gain : f32
                scf.yield %gated : f32
              } else {
                %max = spirv.GL.FMax %result, %zero : f32
                %v = arith.select %relu, %max, %result : f32
                scf.yield %v : f32
              }
              scf.yield %activated : f32
            }
            scf.yield %computed : f32
          }
          scf.yield %not_unpack : f32
        }
        %dest_index = scf.if %shuffle -> index {
          %channel = arith.divui %co, %c16 : index
          %p16 = arith.muli %plane, %c16 : index
          %dest_base = arith.muli %channel, %p16 : index
          %sub_y = arith.divui %co, %c4 : index
          %phase_y = arith.remui %sub_y, %c4 : index
          %phase_x = arith.remui %co, %c4 : index
          %y4 = arith.muli %y, %c4 : index
          %out_y = arith.addi %y4, %phase_y : index
          %w4 = arith.muli %width, %c4 : index
          %out_row = arith.muli %out_y, %w4 : index
          %x4 = arith.muli %x, %c4 : index
          %out_x = arith.addi %x4, %phase_x : index
          %base_row = arith.addi %dest_base, %out_row : index
          %v = arith.addi %base_row, %out_x : index
          scf.yield %v : index
        } else {
          scf.yield %output_index : index
        }
        memref.store %value, %destination[%dest_index] : !values
      }
      gpu.return
    }
  }
}
