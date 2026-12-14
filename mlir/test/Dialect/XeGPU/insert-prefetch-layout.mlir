// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -xegpu-propagate-layout='layout-kind=subgroup' -split-input-file %s | FileCheck %s
// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -xegpu-propagate-layout='layout-kind=subgroup' -xegpu-wg-to-sg-distribute -xegpu-propagate-layout='layout-kind=inst' -xegpu-blocking -split-input-file %s | FileCheck %s --check-prefix=BLOCK

// The load can inherit the store's layout, but a fresh prefetch would need a
// subgroup count of its own. Leave this kernel compilable without one.
// CHECK-LABEL: gpu.func @unknown_block_size
// CHECK-NOT: xegpu.prefetch_nd
// CHECK: xegpu.load_nd {{.*}} -> vector<32x32xf16>
// CHECK-NOT: xegpu.prefetch_nd
// CHECK: gpu.return
gpu.module @test {
  gpu.func @unknown_block_size(%src: memref<256x1024xf16>, %dst: memref<256x1024xf16>, %ub: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %a = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b = xegpu.create_nd_tdesc %dst : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %a[0, %k] : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      xegpu.store_nd %v, %b[0, %k] <{layout = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 16]>}> : vector<32x32xf16>, !xegpu.tensor_desc<32x32xf16>
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}

// -----

// The policy layout survives layout propagation and sets the prefetch tiles.
// CHECK-LABEL: gpu.func @explicit_layout
// CHECK-COUNT-2: xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]
// BLOCK-LABEL: gpu.func @explicit_layout
// BLOCK-COUNT-2: xegpu.create_nd_tdesc
// BLOCK:         %[[PF:[^ ]+]] = xegpu.create_nd_tdesc {{.*}} -> !xegpu.tensor_desc<8x16xf16
// BLOCK-COUNT-4: xegpu.prefetch_nd %[[PF]]
// BLOCK:         scf.for
// BLOCK-COUNT-4:   xegpu.prefetch_nd %[[PF]]
// BLOCK:           xegpu.load_nd
gpu.module @test {
  gpu.func @explicit_layout(%src: memref<256x1024xf16>, %dst: memref<256x1024xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %a = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    %b = xegpu.create_nd_tdesc %dst : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      %v = xegpu.load_nd %a[0, %k] {xegpu.prefetch = #xegpu.prefetch_policy<layout = #xegpu.layout<sg_layout = [2, 1], sg_data = [16, 32], inst_data = [8, 16]>>} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      xegpu.store_nd %v, %b[0, %k] <{layout = #xegpu.layout<sg_layout = [1, 2], sg_data = [32, 16]>}> : vector<32x32xf16>, !xegpu.tensor_desc<32x32xf16>
    } {xegpu.prefetch = #xegpu.prefetch_policy<distance = 1>}
    gpu.return
  }
}