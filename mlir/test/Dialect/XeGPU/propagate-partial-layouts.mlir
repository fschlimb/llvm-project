// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-propagate-layout='layout-kind=subgroup' %s | FileCheck %s --check-prefix=WG
// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-propagate-layout='layout-kind=subgroup' -xegpu-wg-to-sg-distribute -xegpu-propagate-layout='layout-kind=inst' -xegpu-blocking %s | FileCheck %s --check-prefix=BLOCK
// RUN: mlir-opt -pass-pipeline='builtin.module(gpu-lower-to-xevm-pipeline{enable-vector-to-xegpu=false xegpu-op-level=workgroup zebin-chip=cri binary-format=skip})' %s | FileCheck %s --check-prefix=LOWER

#store = #xegpu.layout<sg_layout = [4, 4], sg_data = [16, 32]>

gpu.module @test {
  // WG-LABEL: gpu.func @partial_layouts
  // WG: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 4], sg_data = [16, 32], inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2], order = [1, 0]>}>
  // WG: xegpu.dpas
  // WG-SAME: layout_a = #xegpu.layout<sg_layout = [4, 4], sg_data = [16, 32]>
  // WG-SAME: layout_b = #xegpu.layout<sg_layout = [4, 4], sg_data = [32, 32]>
  // WG-SAME: layout_cd = #xegpu.layout<sg_layout = [4, 4], sg_data = [16, 32], inst_data = [8, 16]>
  // BLOCK-LABEL: gpu.func @partial_layouts
  // BLOCK: xegpu.load_nd {{.*}} -> vector<8x32xf16>
  // BLOCK: xegpu.dpas {{.*}} : vector<8x16xf16>, vector<16x16xf16>
  // LOWER-LABEL: llvm.func spir_kernelcc @partial_layouts
  // LOWER-DAG: llvm.call{{.*}}intel_sub_group_2d_block_read_16b_8r32x1c
  // LOWER-DAG: llvm.call{{.*}}intel_sub_group_f16_f16_matrix_mad_k16
  gpu.func @partial_layouts(%a: memref<128x32xf16>, %b: memref<32x128xf16>,
                            %c: memref<128x128xf32>) kernel
      attributes {known_block_size = array<i32: 512, 1, 1>} {
    %sgid = gpu.subgroup_id : index
    %c16 = arith.constant 16 : index
    %active = arith.cmpi uge, %sgid, %c16 : index
    scf.if %active {
      %ad = xegpu.create_nd_tdesc %a : memref<128x32xf16> -> !xegpu.tensor_desc<128x32xf16>
      %bd = xegpu.create_nd_tdesc %b : memref<32x128xf16> -> !xegpu.tensor_desc<32x128xf16>
      %cd = xegpu.create_nd_tdesc %c : memref<128x128xf32> -> !xegpu.tensor_desc<128x128xf32>
      %va = xegpu.load_nd %ad[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2], order = [1, 0]>}>
        : !xegpu.tensor_desc<128x32xf16> -> vector<128x32xf16>
      %vb = xegpu.load_nd %bd[0, 0] : !xegpu.tensor_desc<32x128xf16> -> vector<32x128xf16>
      %acc = arith.constant dense<0.0> : vector<128x128xf32>
      %d = xegpu.dpas %va, %vb, %acc <{layout_cd = #xegpu.layout<sg_layout = [4, 4], sg_data = [16, 32], inst_data = [8, 16]>}>
        : vector<128x32xf16>, vector<32x128xf16>, vector<128x128xf32> -> vector<128x128xf32>
      xegpu.store_nd %d, %cd[0, 0] <{layout = #store}>
        : vector<128x128xf32>, !xegpu.tensor_desc<128x128xf32>
    } {sg_id_range = #xegpu.range<[16, 32]>}
    gpu.return
  }

  // WG-LABEL: gpu.func @dpas_replicated_m
  // WG: xegpu.dpas
  // WG-SAME: layout_a = #xegpu.layout<sg_layout = [8, 4], sg_data = [128, 32]>
  // WG-SAME: layout_b = #xegpu.layout<sg_layout = [8, 4], sg_data = [32, 32]>
  // BLOCK-LABEL: gpu.func @dpas_replicated_m
  gpu.func @dpas_replicated_m() kernel
      attributes {known_block_size = array<i32: 384, 1, 1>} {
    %a = arith.constant dense<0.0> : vector<128x32xf16>
    %b = arith.constant dense<0.0> : vector<32x128xf16>
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<sg_layout = [8, 4], sg_data = [128, 32], inst_data = [8, 16]>}>
      : vector<128x32xf16>, vector<32x128xf16> -> vector<128x128xf32>
    gpu.return
  }

  // WG-LABEL: gpu.func @load_inst_uses_compatible_grid
  // WG: %[[LOADED:.*]] = xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32], inst_data = [8, 32]>}>
  // WG: xegpu.convert_layout %[[LOADED]]
  // LOWER-LABEL: llvm.func spir_kernelcc @load_inst_uses_compatible_grid
  // LOWER: llvm.call{{.*}}intel_sub_group_2d_block_read_16b_8r16x2c
  gpu.func @load_inst_uses_compatible_grid(%src: memref<64x64xf16>,
                                          %dst: memref<64x64xf16>) kernel
      attributes {known_block_size = array<i32: 128, 1, 1>} {
    %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
    %v = xegpu.load_nd %srcd[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32]>}>
      : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
    xegpu.store_nd %v, %dstd[0, 0] <{layout = #xegpu.layout<sg_layout = [2, 4], sg_data = [32, 16]>}>
      : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    gpu.return
  }
}
