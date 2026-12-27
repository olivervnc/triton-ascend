# 3. parallel_parallax_* — scf.for 携带值取错 core type 索引（TA 侧）

- 仓库 / 基线：`triton-ascend`，基于 `main-dev@upstream` (`8060b4e5`)
- 复现用例：`tests/ops/test_parallax.py::test_parallel[B1-T63-H1-HQ1-D64-scale1.0-dtype0]`
- 附件（DCV off 对照 ttadapter）：`fix_docs/ir/03-parallel_parallax_bwd_kernel_dkv_npu.dcv_off.ttadapter`
- 文件：`third_party/ascend/lib/DynamicCVPipeline/SplitDataflow/DataDependencyAnalysis.cpp`
- 无 NPUIR 侧改动。

## 现象
基线（第 2 个 commit）上上述用例编译 `parallel_parallax_bwd_kernel_dkv_npu` 时，在
`ConvertLinalgIRToBinary` 阶段崩溃：`NormalizeMatmulPass::runOnOperation()` 触发
`mlir::ShapedType::getShape()` 段错误，调用栈落在 `NormalizeMatmul.cpp`；整个
`parallel_parallax_bwd_npu` 用例失败。同一输入关闭 DCV 时可正常编译（ttadapter 中没有
`scope.scope`）。

## 根因
`DataDependencyAnalysis::analyzeExternalOutputs` 遍历 CUBE block 输出的使用者时，需要按
use 的 operand 槽位，从 `ssbuffer.core_type` 的逗号分隔列表里取对应结果的 core type。
原代码只对 `scf.yield` 按 operand 下标取；对其它 user（包括 `scf.for` 的 `iter_args`
初始化操作数）固定 `outputIndex = 0`。

parallax 的 DCV 输入（DCV off ttadapter）里没有 `scf.while`，只有 `scf.for` + `iter_args`。
流水线中的 `%91:2` 循环结果带 `ssbuffer.core_type = "VECTOR, CUBE"`：

- result 0 是 vector 侧的累加（`arith.addf`），
- result 1 是 cube 侧的 matmul（`%299`）。

它的 cube 结果 `%91#1` 被外层 `scf.for` 作为第二个 `iter_args` 初值使用。`scf.for` 的
operand 布局是 `[lower, upper, step, init0, init1]`，所以这个 use 在 operand slot 4。
旧代码忽略槽位而固定取 index 0，`getCoreTypeWithIndex(outerFor, 0)` 返回 `VECTOR`，
把这个本应继续留在 CUBE 的循环携带值误判为 VECTOR 消费者；`analyzeExternalOutputs`
于是记录了不存在的 CubeToVector 依赖/传输。后续 `NormalizeMatmul` 收到被错误拆分/传输的
matmul 初始化 IR，在 `ShapedType::getShape()` 上崩溃。

基线（错误索引）与修复后生成的 DCV ttadapter 对比也显示了这条假依赖的后果：基线多出
一个 UB 的 `%alloc_22 = memref.alloc() : memref<32x64xf32, #hivm.address_space<ub>>`
以及 `hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 8`，修复后该 UB
分配与多余同步消失，恢复为 cbuf 分配。

## 出问题的 IR 示例
```mlir
%91:2 = scf.for %arg24 = %71 to %81 step %c1_i64
    iter_args(%arg25 = %3, %arg26 = %3)
    -> (tensor<32x64xf32>, tensor<32x64xf32>) : i64 {
  // result 0（VECTOR）：vector 侧归约
  %300 = arith.addf %295, %arg25 {ssbuffer.core_type = "VECTOR"} : tensor<32x64xf32>
  %301 = arith.addf %298, %300 {ssbuffer.core_type = "VECTOR"} : tensor<32x64xf32>
  // result 1（CUBE）：matmul
  %299 = linalg.matmul {ssbuffer.core_type = "CUBE", ssbuffer.block_id = 9} ...
      outs(%arg26 : tensor<32x64xf32>) -> tensor<32x64xf32>
  scf.yield {ssbuffer.core_type = "VECTOR, CUBE"} %301, %299
} {may_not_exec = true, ssbuffer.block_id = 56,
   ssbuffer.core_type = "VECTOR, CUBE", ssbuffer.loop_depth = 1}

// 外层循环把两个结果分别作为 init0 / init1；%91#1 位于 operand slot 4
%outer:2 = scf.for ... iter_args(%arg25 = %91#0, %arg26 = %91#1)
    -> (tensor<32x64xf32>, tensor<32x64xf32>) {
  ...
}
```

修复前：

```cpp
for (mlir::Operation *user : output.getUsers()) {
  int outputIndex = 0;
  if (isa<scf::YieldOp>(user)) {
    for (unsigned i = 0; i < user->getNumOperands(); ++i) {
      if (user->getOperand(i) == output) {
        outputIndex = i;
        break;
      }
    }
  }
  auto userCoreType = getCoreTypeWithIndex(user, outputIndex);
  ...
}
```

对 `%91#1` 的 use 得到 `outputIndex = 0` → 选中结果 0 的 `VECTOR`。

修复后：

```cpp
// 把一次 use 映射到 user 结果列表中的 core type 下标。
static int getCoreTypeIndexForLoopUse(OpOperand &use) {
  Operation *user = use.getOwner();
  int operandIndex = use.getOperandNumber();
  if (isa<scf::YieldOp>(user))
    return operandIndex;
  if (auto forOp = dyn_cast<scf::ForOp>(user)) {
    int initBegin = forOp->getNumOperands() - forOp.getNumResults();
    return operandIndex >= initBegin ? operandIndex - initBegin : 0;
  }
  return 0;
}

// analyzeExternalOutputs 遍历 output.getUses()，按每个 use 的槽位取值
for (OpOperand &use : output.getUses()) {
  Operation *user = use.getOwner();
  int outputIndex = getCoreTypeIndexForLoopUse(use);
  auto userCoreType = getCoreTypeWithIndex(user, outputIndex);
  ...
}
```

`operand slot 4 - initBegin(3) = 1` → 选中 `CUBE`，不再产生错误的 CubeToVector 依赖。

## 为什么不是 scf.while / SplitMatmulPattern
- 该输入在 DCV 入口（也就是 `PreCheckAvailable` / `StandardizeOp` / `SplitDataflow` 看到的
  ttadapter）中 `scf.while` 计数为 0，三个外层循环都是 `scf.for`。
- `scf.while` 由 DCV 后期 `AllocMultiCache` / `AddControlFlowCondition` 生成，晚于
  `StandardizeOp` 和 `DataDependencyAnalysis`，因此 `SplitMatmulPattern` 的 while 分支在
  parallax 上不会被执行。
- 实测保持 `SplitMatmulPattern` 为父提交版本、只保留本修复，用例仍 PASS。
- `collectBlockInfo` 的 any_of/all_of 改动同样不是根因：只保留该改动仍复现
  `NormalizeMatmulPass` 崩溃，已从本 commit 移除。

## 验证
- 基线（父提交）：`parallel_parallax_bwd_kernel_dkv_npu` 在 `NormalizeMatmulPass` 崩溃，FAIL。
- 仅 `DataDependencyAnalysis` 的循环 use 槽位修复（fresh `TRITON_CACHE_DIR`）：
  `test_parallel[B1-T63-H1-HQ1-D64-scale1.0-dtype0]` PASSED；
  全文件 `tests/ops/test_parallax.py` 76 passed（263.07s）。
