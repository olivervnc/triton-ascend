# 4. chunk_kda_bwd_kernel_wy_dw_part_npu — CloneCubeDepInIf cleanupSide 误擦仍被引用的 clone

- 仓库 / 基线：`triton-ascend`，基于 `main-dev@upstream` (`8060b4e5`)
- 复现用例：`tests/ops/test_kda.py::test_chunk_varlen_graph[default]`
- 附件（DCV off 对照 ttadapter）：`fix_docs/ir/04-chunk_kda_bwd_kernel_wy_dw_part_npu.dcv_off.ttadapter`
- 文件：`third_party/ascend/lib/DynamicCVPipeline/ComputeBlockOpt/CloneCubeDepInIf/CloneCubeDepInIf.cpp`

## 现象
KDA graph `default` / `safe_gate` 编译失败：
`dynamic plan requires exactly four logical UB TCB buffer IDs`，并伴随
`operation destroyed but still has uses`。

## 根因
`CloneCubeDepInIf::cleanupSide` Rule 2 只按“同一 block_id 的 user”判断 clone 是否还有 live user。
user 在嵌套 region 里且自身没有 `block_id` 时不算，于是仍被引用的 clone 被当死 op `erase()`，
触发 `operation destroyed but still has uses`，并在旧 IR 上留下 `hivm.dynamic_plan`。
（`MarkTightlyCoupledBuffer` 的 dynamic_plan 跳过、`TcbPoolPlan` 放宽都只是旧 IR 的规避，根因不在这两处。）

## 出问题的 IR 示例
```mlir
// clone 的结果被嵌套 region 里的 op 使用；该 user 没有自己的 ssbuffer.block_id
%clone = "hivm.hir.pointer_cast"(%addr) ... {ssbuffer.block_id = 7 : i32, ssbuffer.clone}
scf.if %cond {
  // user 无 block_id -> 旧 Rule 2 认为没有 same-block_id user，erase(%clone)
  hivm.hir.fixpipe ins(%clone : ...) outs(%dst : ...) {ssbuffer.block_id = 8 : i32}
  scf.yield
} {hivm.dynamic_plan}
```
旧逻辑得到的 IR：`%clone` 被删、`fixpipe` 仍引用它 → MLIR 报
`operation destroyed but still has uses`，并且 `hivm.dynamic_plan` 留在 IR 里，最终在
`AddMultiBufferInnerScope` 处报 `dynamic plan requires exactly four logical UB TCB buffer IDs`。

## 修复
Rule 2 改为“任一未擦除 user 即 live”：遍历所有 result 的 user，只要 `!erasedOps.contains(user)`
就保留 clone。修复后 fresh ttadapter 不再带 `hivm.dynamic_plan`，graph 两例与 B2-T1024 bf16 均 PASS。
