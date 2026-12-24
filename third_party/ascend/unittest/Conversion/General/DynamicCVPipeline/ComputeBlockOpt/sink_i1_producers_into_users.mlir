// RUN: triton-opt --sink-i1-producers-into-users %s | FileCheck %s

// ============================================================================
// SinkI1ProducersIntoUsersPass: sink i1-producing ops next to their i1 uses.
//
// Covers:
//   1. Valid i1 producers must be regionless and memory-effect-free
//      (op->getNumRegions() == 0 && mlir::isMemoryEffectFree(op)).
//      Region-bearing ops such as scope.scope are rejected even when their
//      body is pure, and ops without MemoryEffectOpInterface are not treated
//      as pure.
//   2. Missing seenBlockIds.insert(consumerBlockId) after moving the producer
//      to the first consumer's block. Without it, the subsequent consumer loop
//      would re-clone the producer in the same block, producing a duplicate.
//   3. Regionless producers are still sunk and cloned per consumer block.
//
// Covered scenarios:
//   1. @sink_scope_i1_producer          – region-bearing op stays in place.
//   2. @sink_i1_same_block_no_clone     – two consumers in one block → one move,
//                                          zero clones.
//   3. @sink_scope_i1_same_block_no_clone – region-bearing op stays in place
//                                          with same-block consumers.
//   4. @sink_i1_diff_block_clones       – consumers in different blocks still
//                                          get separate clones.
// ============================================================================

module {
  // ---- Fix 1: region-bearing scope.scope is not sunk ----------------------
  // scope.scope has a region, so isPureAndRegionless rejects it even though
  // its body only contains a pure arith.cmpi. It stays in block 110 and the
  // consumer in block 120 uses it directly.
  // CHECK-LABEL: func.func @sink_scope_i1_producer
  func.func @sink_scope_i1_producer(%arg0: tensor<8xi32>, %arg1: tensor<8xi32>, %arg2: tensor<8xi1>) -> tensor<8xi1> {
    // CHECK: %[[SCOPE:.*]] = scope.scope : () -> tensor<8xi1> {
    %mask = scope.scope : () -> tensor<8xi1> {
      // CHECK: arith.cmpi slt, %{{.*}}, %{{.*}} : tensor<8xi32>
      %cmp = arith.cmpi slt, %arg0, %arg1 : tensor<8xi32>
      // CHECK: scope.return %{{.*}} : tensor<8xi1>
      scope.return %cmp : tensor<8xi1>
    // CHECK: } {ssbuffer.block_id = 110
    } {ssbuffer.block_id = 110 : i32, ssbuffer.core_type = "VECTOR"}
    // CHECK: arith.andi %[[SCOPE]], %{{.*}} {ssbuffer.block_id = 120
    %result = arith.andi %mask, %arg2 {ssbuffer.block_id = 120 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    return %result : tensor<8xi1>
  }

  // ---- Fix 2: two consumers in the same block → no duplicate clone -------
  // Producer arith.cmpi is in block 210; both arith.andi consumers are in
  // block 220. After moving the producer to block 220 the fix inserts
  // consumerBlockId into seenBlockIds, so the second consumer reuses the
  // already-moved producer instead of cloning a duplicate.
  // CHECK-LABEL: func.func @sink_i1_same_block_no_clone
  func.func @sink_i1_same_block_no_clone(%arg0: tensor<8xi32>, %arg1: tensor<8xi32>, %arg2: tensor<8xi1>, %arg3: tensor<8xi1>) -> (tensor<8xi1>, tensor<8xi1>) {
    // CHECK: %[[PROD:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} {ssbuffer.block_id = 220
    %mask = arith.cmpi slt, %arg0, %arg1 {ssbuffer.block_id = 210 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi32>
    // CHECK: arith.andi %[[PROD]], %{{.*}} {ssbuffer.block_id = 220
    %c1 = arith.andi %mask, %arg2 {ssbuffer.block_id = 220 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    // CHECK: arith.andi %[[PROD]], %{{.*}} {ssbuffer.block_id = 220
    %c2 = arith.andi %mask, %arg3 {ssbuffer.block_id = 220 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    // CHECK-NOT: arith.cmpi
    return %c1, %c2 : tensor<8xi1>, tensor<8xi1>
  }

  // ---- Region-bearing producer with two same-block consumers --------------
  // The scope.scope producer stays in block 310; both consumers in block 320
  // use it directly and no clone is created.
  // CHECK-LABEL: func.func @sink_scope_i1_same_block_no_clone
  func.func @sink_scope_i1_same_block_no_clone(%arg0: tensor<8xi32>, %arg1: tensor<8xi32>, %arg2: tensor<8xi1>, %arg3: tensor<8xi1>) -> (tensor<8xi1>, tensor<8xi1>) {
    // CHECK: %[[SCOPE:.*]] = scope.scope : () -> tensor<8xi1> {
    %mask = scope.scope : () -> tensor<8xi1> {
      %cmp = arith.cmpi slt, %arg0, %arg1 : tensor<8xi32>
      scope.return %cmp : tensor<8xi1>
    // CHECK: } {ssbuffer.block_id = 310
    } {ssbuffer.block_id = 310 : i32, ssbuffer.core_type = "VECTOR"}
    // CHECK: arith.andi %[[SCOPE]], %{{.*}} {ssbuffer.block_id = 320
    %c1 = arith.andi %mask, %arg2 {ssbuffer.block_id = 320 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    // CHECK: arith.andi %[[SCOPE]], %{{.*}} {ssbuffer.block_id = 320
    %c2 = arith.andi %mask, %arg3 {ssbuffer.block_id = 320 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    return %c1, %c2 : tensor<8xi1>, tensor<8xi1>
  }

  // ---- Regression: consumers in different blocks still get clones ---------
  // Producer in block 410 has consumers in block 420 and block 430. The pass
  // should clone the producer for the second distinct block (430), producing
  // two arith.cmpi ops.
  // CHECK-LABEL: func.func @sink_i1_diff_block_clones
  func.func @sink_i1_diff_block_clones(%arg0: tensor<8xi32>, %arg1: tensor<8xi32>, %arg2: tensor<8xi1>, %arg3: tensor<8xi1>) -> (tensor<8xi1>, tensor<8xi1>) {
    // CHECK: %[[P1:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} {ssbuffer.block_id = 420
    %mask = arith.cmpi slt, %arg0, %arg1 {ssbuffer.block_id = 410 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi32>
    // CHECK: arith.andi %[[P1]], %{{.*}} {ssbuffer.block_id = 420
    %c1 = arith.andi %mask, %arg2 {ssbuffer.block_id = 420 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    // CHECK: %[[P2:.*]] = arith.cmpi slt, %{{.*}}, %{{.*}} {ssbuffer.block_id = 430
    // CHECK: arith.andi %[[P2]], %{{.*}} {ssbuffer.block_id = 430
    %c2 = arith.andi %mask, %arg3 {ssbuffer.block_id = 430 : i32, ssbuffer.core_type = "VECTOR"} : tensor<8xi1>
    return %c1, %c2 : tensor<8xi1>, tensor<8xi1>
  }
}
