// RUN: triton-opt %s '--add_dynamic_cv_pipeline=compile-on-910-95=True' -mlir-print-ir-after-all 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: triton-opt %s '--add_dynamic_cv_pipeline=compile-on-910-95=True after-compute-block=true' -mlir-print-ir-after-all 2>&1 | FileCheck %s --check-prefix=AFTER
// RUN: triton-opt %s '--add_dynamic_cv_pipeline=compile-on-910-95=True compute-block-only=true' -verify-each | FileCheck %s --check-prefix=CBO

// Pipeline stop points of add_dynamic_cv_pipeline, one RUN line each:
//   default            ComputeBlockOpt hands over directly to SplitDataflow.
//   after-compute-block inserts one more block_id reorder in between.
//   compute-block-only returns the compute block plan and stops there.

// DEFAULT: IR Dump After mlir::triton::ComputeBlockOptPass
// DEFAULT-NOT: IR Dump After mlir::triton::ReorderOpsByBlockIdPass
// DEFAULT: IR Dump After (anonymous namespace)::CheckUnsupportedScenario

// AFTER: IR Dump After mlir::triton::ComputeBlockOptPass
// AFTER: IR Dump After mlir::triton::ReorderOpsByBlockIdPass
// AFTER: IR Dump After (anonymous namespace)::CheckUnsupportedScenario

// CBO-LABEL: func.func @dcv_pipeline_stop_points(
// CBO-DAG: linalg.matmul {ssbuffer.block_id = {{[0-9]+}} : i32, ssbuffer.core_type = "CUBE"
// CBO-DAG: ssbuffer.core_type = "VECTOR"
// CBO-DAG: scf.for
// CBO-NOT: scope.scope
// CBO-NOT: hivm.tcore_type
// CBO-NOT: ssbuffer.main_loop
// CBO-NOT: triton_ascend.dynamic_cv_pipeline.rc
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.intra_buf_count = 2 : i32, ssbuffer.inter_core_buf_count = 2 : i32} {
  func.func @dcv_pipeline_stop_points(%q: tensor<16x16xf16>, %k: tensor<16x16xf16>,
                                      %v: tensor<16x16xf16>, %out: memref<16x16xf32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x16xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %init) -> tensor<16x16xf32> : i32 {
      %qk = linalg.matmul ins(%q, %k : tensor<16x16xf16>, tensor<16x16xf16>)
          outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %p32 = math.exp %qk : tensor<16x16xf32>
      %p = arith.truncf %p32 : tensor<16x16xf32> to tensor<16x16xf16>
      %pv = linalg.matmul ins(%p, %v : tensor<16x16xf16>, tensor<16x16xf16>)
          outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %next = arith.addf %acc, %pv : tensor<16x16xf32>
      scf.yield %next : tensor<16x16xf32>
    }
    bufferization.materialize_in_destination %result in restrict writable %out
        : (tensor<16x16xf32>, memref<16x16xf32>) -> ()
    return
  }
}
