// RUN: not mlir-opt -xevm-attach-target='chip=cri' -xegpu-propagate-layout='layout-kind=subgroup' -xegpu-wg-to-sg-distribute %s 2>&1 | FileCheck %s

#src = #xegpu.layout<sg_layout = [4, 2], sg_data = [16, 32]>
#dst = #xegpu.layout<sg_layout = [2, 4], sg_data = [32, 16]>
gpu.module @test {
  gpu.func @redistribute_in_subgroup_range(%src: memref<64x64xf16>,
                                          %dst: memref<64x64xf16>) kernel
      attributes {known_block_size = array<i32: 256, 1, 1>} {
    %sgid = gpu.subgroup_id : index
    %c8 = arith.constant 8 : index
    %active = arith.cmpi ult, %sgid, %c8 : index
    scf.if %active {
      %srcd = xegpu.create_nd_tdesc %src : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %dstd = xegpu.create_nd_tdesc %dst : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %v = xegpu.load_nd %srcd[0, 0] <{layout = #src}> : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      // CHECK: error: failed to legalize operation 'xegpu.convert_layout'
      xegpu.store_nd %v, %dstd[0, 0] <{layout = #dst}> : vector<64x64xf16>, !xegpu.tensor_desc<64x64xf16>
    } {sg_id_range = #xegpu.range<[0, 8]>}
    gpu.return
  }
}