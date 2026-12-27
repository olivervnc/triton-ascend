# 1. parallel_deltaformer_bwd_kernel_qk — SyncAnalysis 跨 region 顺序边导致 C->V 依赖被误删

- 仓库 / 基线：`triton-ascend`，基于 `main-dev@upstream` (`8060b4e5`)
- 复现用例：`tests/ops/test_deltaformer.py::test_parallel_deltaformer_u[B2-T17-H2-D64-C64-torch.float16-contiguous]`
- 附件（DCV off 对照 ttadapter）：`fix_docs/ir/01-parallel_deltaformer_bwd_kernel_qk.dcv_off.ttadapter`
- 文件：
  - `third_party/ascend/lib/DynamicCVPipeline/SplitDataflow/SyncAnalysis.cpp`
  - `third_party/ascend/unittest/Conversion/General/DynamicCVPipeline/SplitDataflow/test_redundant_c2v_edge_cross_region_keep.mlir`

## 现象
deltaformer `dq diff 0.764160`（T=17、C=64）。

## 根因
`SyncAnalysis::RedundantEdgeAnalyzer::buildIntraCoreExecutionOrderEdges` 把同一 core 的 block
按 IR 文本顺序串成“执行顺序”边，跨 `scf.for` / `scf.if` region 也照串。该 case 里两个循环都是
0 趟，块 2→4 的 C->V 依赖唯一的“替代路径”经过循环块，于是 `analyzeRedundantEdges` 把这条依赖
标成 redundant（`flagId=-1`）删掉，vector 块不等 CUBE 写完就读 UB。

## 出问题的 IR 示例
```mlir
// block 1 (CUBE) 产生 %matA；block 3/4 在循环体内，循环 0 趟
%matA = linalg.matmul {ssbuffer.block_id = 1 : i32, ssbuffer.core_type = "CUBE"} ...
scf.for %iv = %c0 to %c2 step %c1 {
  %matB = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ...
  %expB = math.exp %matB {ssbuffer.block_id = 4 : i32, ssbuffer.core_type = "VECTOR"} ...
}
%expA = math.exp %matA {ssbuffer.block_id = 2 : i32, ssbuffer.core_type = "VECTOR"} ...
```
文本顺序把 1 -> 3 -> 4 当作无条件握手，1->2 的依赖就有了经 3/4 的“替代路径”。

修复后的期望（`test_redundant_c2v_edge_cross_region_keep.mlir`）：
```mlir
// CHECK: hivm.hir.sync_block_set {{.*}}ssbuffer.transfer_id = 1
// CHECK: scf.for
// CHECK: hivm.hir.sync_block_wait {{.*}}ssbuffer.transfer_id = 1
// CHECK: memref.memory_space_cast {{.*}}ssbuffer.transfer_id = 1
// CHECK: math.exp
```

## 修复
- 顺序边只在同一 `Region*` 内建立（`lastCubeBlock` / `lastVectorBlock` 按 region 分桶），
  `blockRegion_` 记录每个 block 所属 region。
- `analyzeRedundantEdges` 对 producer/consumer 不在同一 region 的依赖不标 redundant，一律保留。
