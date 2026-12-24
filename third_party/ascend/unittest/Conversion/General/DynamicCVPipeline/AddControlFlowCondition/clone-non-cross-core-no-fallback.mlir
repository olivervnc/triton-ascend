// RUN: triton-opt --clone-ops --allow-unregistered-dialect %s | FileCheck %s

// A surviving clone that does not touch an L1 (cbuf) memref keeps normal
// CloneOps output and must not request the no-DCV fallback.
// CHECK-NOT: triton_ascend.dynamic_cv_pipeline.rc
// CHECK: func.func @clone_non_cbuf_does_not_fall_back
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @clone_non_cbuf_does_not_fall_back() attributes {global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    scope.scope : () -> () {
      scf.for %iv = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
        %a = arith.addi %iv, %c1_i32 {ssbuffer.block_id = 10 : i32} : i32
        %b = arith.muli %a, %c2_i32 {ssbuffer.block_id = 11 : i32} : i32
      } {ssbuffer.block_id = 10 : i32, ssbuffer.main_loop = 0 : i32}
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
