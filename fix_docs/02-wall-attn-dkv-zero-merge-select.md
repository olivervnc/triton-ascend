# 2. parallel_wall_attn_bwd_kernel_dkv — 零合并 select 不在 direct-store 跳过列表

- 仓库 / 基线：`triton-ascend`，基于 `main-dev@upstream` (`8060b4e5`)
- 复现用例：`tests/ops/test_wall_attn.py::test_backward_matches_eager_reference[B1-T24-H2-HQ4-K16-V12]`
- 附件（DCV off 对照 ttadapter）：`fix_docs/ir/02-parallel_wall_attn_bwd_kernel_dkv.dcv_off.ttadapter`
- 文件：
  - `third_party/ascend/include/DynamicCVPipeline/Common/Utils.h`
  - `third_party/ascend/lib/DynamicCVPipeline/Common/Utils.cpp`
  - `third_party/ascend/include/DynamicCVPipeline/SplitDataflow/InterCoreTransferAndSync.h`
  - `third_party/ascend/lib/DynamicCVPipeline/SplitDataflow/InterCoreTransferAndSync.cpp`
  - `third_party/ascend/unittest/Conversion/General/DynamicCVPipeline/SplitDataflow/test_cube_to_vector_direct_store_select.mlir`

## 现象
`dv` 偶行精确、奇行是未写入的 UB 垃圾（NaN 或旧值）；T≤24 错、T=25 奇行错、T≥26 精确；DCV off 精确。

## 根因
DCV 生成的 dv 路径是「环后 fixpipe（CUBE）→ AIV UB → `tl.where(cond, x, 0)` 的零合并 → MTE3 store」。
DCV 本有专门的 fixpipe→MTE3 同步分支（`getTransferPipeConfig` 的 `isStoreDirectly`，
`forReadPipe = PIPE_MTE3`），但两处消费者链遍历（`isStoreDirectlyInUserChain` /
`isNotVFOperation`）的“可跳过用户”只有 view-like / zero-add / mayNotExec，没收录零合并形态
（原位零 `linalg.fill` + `arith.select`），遍历在 fill/select 处返回 false，跨核等待退回
`PIPE_V`。NPUIR `hivm-graph-sync-solver` 把核内 `set_flag[PIPE_V, PIPE_MTE3]` 锚在 PIPE_V
生产者上（在该跨核 wait 之前），store 的 `wait_flag` 不排在 fixpipe 之后，读到 fixpipe 还没写完的行。

## 出问题的 IR 示例
```mlir
// CUBE block 3 产出 %mm；VECTOR block 10 做零合并后直接 store
%mm   = linalg.matmul {ssbuffer.block_id = 3 : i32, ssbuffer.core_type = "CUBE"} ins(%a, %b) outs(%init) : tensor<64x16xf32>
%zero = linalg.fill   {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} ins(%cst : f32) outs(%mm : tensor<64x16xf32>)
%sel  = arith.select   %cond, %mm, %zero {ssbuffer.block_id = 10 : i32, ssbuffer.core_type = "VECTOR"} : tensor<64x16xi1>, tensor<64x16xf32>
%slice = tensor.extract_slice %sel[0, 0] [64, 16] [1, 1] ...
bufferization.materialize_in_destination %slice in writable %out ...
```
修复前生成的同步：
```mlir
hivm.hir.sync_block_set  [<CUBE>,   <PIPE_FIX>, <PIPE_MTE3>] flag = N
hivm.hir.sync_block_wait [<VECTOR>, <PIPE_FIX>, <PIPE_V>]    flag = N   // 错：等 PIPE_V
```
修复后（`test_cube_to_vector_direct_store_select.mlir`）：
```mlir
// CHECK: hivm.hir.sync_block_set  {{.*}}[<CUBE>, <PIPE_FIX>, <PIPE_MTE3>] flag = [[FLAG:.*]]
// CHECK: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_MTE3>] flag = [[FLAG]]
// CHECK-NOT: hivm.hir.sync_block_wait {{.*}}[<VECTOR>, <PIPE_FIX>, <PIPE_V>]
```

## 修复
新增 `CVPipeline::isZeroMergeOp(op, value)`：
- 原位零 `linalg.fill`：init operand 就是 `value` 且 fill 结果是零；
- `arith.select`：`value` 是数据操作数且另一臂是零 fill。
接入 `isStoreDirectlyInUserChain` 与 `isNotVFOperation`（改为传 `value`），跨核等待走 PIPE_MTE3。
