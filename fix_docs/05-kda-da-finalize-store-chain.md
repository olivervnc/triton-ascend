# 5. chunk_kda_bwd_kernel_wy_dA_finalize_npu — 写侧释放链只认 addf→mulf 形状

- 仓库 / 基线：`triton-ascend`，基于 `main-dev@upstream` (`8060b4e5`)
- 复现用例：`tests/ops/test_kda.py::test_chunk[B2-T1500-H4-HV4-K128-V128-scale0.1-gate_logit_normalizer10.0-mask_p0.0-has_initial_stateTrue-output_final_stateTrue-use_qk_l2normFalse-use_gateTrue-use_beta_sigmoidFalse-allow_neg_eigvalFalse-safe_gateFalse-disable_recomputeTrue-has_A_logTrue-has_dt_biasTrue-state_v_firstFalse-chunk_size64-torch.float16]`
- 附件（DCV off 对照 ttadapter）：`fix_docs/ir/05-chunk_kda_bwd_kernel_wy_dA_finalize_npu.dcv_off.ttadapter`
- 文件：`third_party/ascend/lib/DynamicCVPipeline/SplitDataflow/Utils.cpp`

## 现象
KDA B2-T1500 `db diff 0.887`（精度错）。

## 根因
写侧（V->C）释放链 `isMte3ToFixForwardChain` 只匹配
`addf -> mulf -> extract_slice -> materialize_in_destination`。该 kernel 的消费者链是
`subf -> select -> materialize_in_destination`，匹配失败后释放留在 `PIPE_V`，Cube 在 Vector 的
MTE3 store 完成前就复用了 TCB UB buffer。

## 出问题的 IR 示例
```mlir
// CUBE->VECTOR 传输后，VECTOR 侧消费者链（旧实现只认 addf->mulf）
%t   = ... // transferredValue (block 12, VECTOR)
%sub = arith.subf %t, %x : tensor<...>
%sel = arith.select %cond, %sub, %zero : tensor<...>
%sl  = tensor.extract_slice %sel[...]
bufferization.materialize_in_destination %sl in writable %out ...
```
旧实现给这条链生成的是 `PIPE_V` 的释放；修复后沿消费者块内所有非 yield 路径走到尾部，要求尾部
是 store-like，于是释放改为：
```mlir
hivm.hir.sync_block_set  [<VECTOR>, <PIPE_MTE3>, <PIPE_FIX>] ...
hivm.hir.sync_block_wait [<CUBE>,   <PIPE_MTE3>, <PIPE_FIX>] ...
```

## 修复
`isMte3ToFixForwardChain` 改为 worklist 遍历：忽略 `scf.yield`，每个 user 必须在该 consumer
block 内；遇到 store-like 记 `hasStore` 并结束该路径；无结果的非 store op 判 false；其余结果继续入
worklist；最后要求 `hasStore`。B2-T1500 由 `db diff 0.887` 变为 `0.007812`（PASS）。
