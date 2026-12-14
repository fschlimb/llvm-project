// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -split-input-file -verify-diagnostics %s

func.func @not_a_policy(%lb: index, %ub: index, %step: index) {
  // expected-error @below {{expected xegpu.prefetch to be a prefetch policy}}
  scf.for %iv = %lb to %ub step %step {
  } {xegpu.prefetch = 1 : i64}
  return
}

// -----

func.func @negative_distance(%lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
  // expected-error @below {{expected a nonnegative distance}}
  } {xegpu.prefetch = #xegpu.prefetch_policy<distance = -1>}
  return
}

// -----

func.func @near_load_issue_order(%lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
  // expected-error @below {{expected issue_order with loop_start placement}}
  } {xegpu.prefetch = #xegpu.prefetch_policy<placement = near_load, issue_order = 1>}
  return
}

// -----

func.func @subgroup_layout(%lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
  // expected-error @below {{expected a workgroup layout}}
  } {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<inst_data = [8, 16]>>}
  return
}

// -----

func.func @loop_issue_order(%lb: index, %ub: index, %step: index) {
  // expected-error @below {{prefetch layout and issue_order are load-only fields}}
  scf.for %iv = %lb to %ub step %step {
  } {xegpu.prefetch = #xegpu.prefetch_policy<placement = loop_start, issue_order = 1>}
  return
}

// -----

func.func @inherited_near_load_issue_order(%desc: !xegpu.tensor_desc<32x32xf16>, %lb: index, %ub: index, %step: index) {
  scf.for %iv = %lb to %ub step %step {
    // expected-error @below {{prefetch issue_order requires loop_start placement}}
    %value = xegpu.load_nd %desc[0, %iv] {xegpu.prefetch = #xegpu.prefetch_policy<issue_order = 1>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
  } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
  return
}

// -----

gpu.module @test {
  gpu.func @too_many_subgroups(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %lb = arith.constant 0 : index
    %step = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %iv = %lb to %ub step %step {
      // expected-error @below {{cannot prefetch: no valid prefetch layout for the target and subgroups}}
      %value = xegpu.load_nd %desc[0, %iv] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    }
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @unsupported_prefetch_inst_tile(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %lb = arith.constant 0 : index
    %step = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %iv = %lb to %ub step %step {
      // expected-error @below {{cannot prefetch: no valid prefetch layout for the target and subgroups}}
      %value = xegpu.load_nd %desc[0, %iv] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [1, 1], sg_data = [32, 32], inst_data = [8, 8]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    }
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @no_supported_prefetch_inst_tile(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
    %lb = arith.constant 0 : index
    %step = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %iv = %lb to %ub step %step {
      // expected-error @below {{cannot prefetch: no valid prefetch layout for the target and subgroups}}
      %value = xegpu.load_nd %desc[0, %iv] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 8]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    }
    gpu.return
  }
}

// -----

// The layout fits the kernel's 2 subgroups but not the 1-subgroup range.
gpu.module @test {
  gpu.func @sg_id_range_mismatch(%src: memref<256x1024xf16>, %ub: index, %cond: i1) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
    %lb = arith.constant 0 : index
    %step = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.if %cond {
      scf.for %iv = %lb to %ub step %step {
        // expected-error @below {{cannot prefetch: no valid prefetch layout for the target and subgroups}}
        %value = xegpu.load_nd %desc[0, %iv] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1, layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      }
    } {sg_id_range = #xegpu.range<[0, 1]>}
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @unreplayable_offset(%src: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 16, 1, 1>} {
    %lb = arith.constant 0 : index
    %step = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %r = scf.for %iv = %lb to %ub step %step iter_args(%x = %lb) -> (index) {
      // expected-error @below {{cannot prefetch: offset computation is not replayable}}
      %value = xegpu.load_nd %desc[0, %x] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      %next = arith.muli %x, %step : index
      scf.yield %next : index
    }
    gpu.return
  }
}

// -----

func.func @outside_loop(%desc: !xegpu.tensor_desc<32x32xf16>) {
  // expected-error @below {{xegpu.prefetch requires an scf.for or a load_nd in its body}}
  %value = xegpu.load_nd %desc[0, 0] {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
  return
}
