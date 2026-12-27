
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "ascend/include/DynamicCVPipeline/SplitDataflow/Utils.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#define DEBUG_TYPE "mte3-chain"

using namespace mlir;
using namespace llvm;

void triton::setOpBlockId(mlir::Operation *op, int blockId) {
  static constexpr int kIntegerBitWidth = 32;
  op->setAttr(
      CVPipeline::kBlockId,
      IntegerAttr::get(IntegerType::get(op->getContext(), kIntegerBitWidth),
                       blockId));
}

int triton::getOpLoopDepth(mlir::Operation *op) {
  if (auto loopDepthAttr =
          op->getAttrOfType<IntegerAttr>(CVPipeline::kLoopDepthAttr)) {
    return loopDepthAttr.getInt();
  }
  return 0;
}

void triton::setOpLoopDepth(mlir::Operation *op) {
  static constexpr int kIntegerBitWidth = 32;
  int loopDepth = 1;
  for (mlir::Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<scf::ForOp, scf::WhileOp>(parent)) {
      ++loopDepth;
    }
  }
  op->setAttr(
      CVPipeline::kLoopDepthAttr,
      IntegerAttr::get(IntegerType::get(op->getContext(), kIntegerBitWidth),
                       loopDepth));
}

void triton::setOpCoreType(mlir::Operation *op, llvm::StringRef coreType) {
  op->setAttr(CVPipeline::kCoreType,
              StringAttr::get(op->getContext(), coreType));
}

bool triton::isScalarDependency(mlir::Value depValue) {
  return isa<FloatType, IntegerType>(depValue.getType());
}

bool triton::is1DTensorDependency(mlir::Value depValue) {
  static constexpr int SHAPE_1D_LENGTH = 1;
  auto tensorTy = dyn_cast<TensorType>(depValue.getType());
  if (tensorTy && tensorTy.getRank() == SHAPE_1D_LENGTH) {
    return true;
  }
  return false;
}

bool triton::isMte3ToFixForwardChain(mlir::Value transferredValue,
                                     int consumerBlockId) {
  // A Cube->Vector transfer whose consumer chain ends in a GM store must
  // release the vector side on PIPE_MTE3, after the store, rather than on
  // PIPE_V. Follow every non-yield consumer path in the consumer block and
  // require all of them to terminate in a store-like op.
  llvm::SmallVector<mlir::Value> workList = {transferredValue};
  llvm::DenseSet<mlir::Value> visited;
  bool hasStore = false;
  LLVM_DEBUG(llvm::dbgs() << "[mte3-chain] start " << transferredValue
                          << " block=" << consumerBlockId << "\n");
  while (!workList.empty()) {
    mlir::Value value = workList.pop_back_val();
    if (!visited.insert(value).second) {
      continue;
    }
    for (mlir::Operation *user : value.getUsers()) {
      if (isa<scf::YieldOp>(user)) {
        continue;
      }
      LLVM_DEBUG(llvm::dbgs()
                 << "[mte3-chain]   " << value << " -> " << user->getName()
                 << " blk=" << CVPipeline::getOpBlockId(user).value_or(-1)
                 << " store=" << CVPipeline::isStoreLike(user)
                 << " res=" << user->getNumResults() << "\n");
      if (CVPipeline::getOpBlockId(user).value_or(-1) != consumerBlockId) {
        return false;
      }
      if (CVPipeline::isStoreLike(user)) {
        hasStore = true;
        continue;
      }
      if (user->getNumResults() == 0) {
        return false;
      }
      for (mlir::Value result : user->getResults()) {
        workList.push_back(result);
      }
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "[mte3-chain] end " << transferredValue
                          << " hasStore=" << hasStore << "\n");
  return hasStore;
}

// Helper: ssbuffer.core_type
llvm::StringRef triton::getSsbufferCoreType(Operation *op) {
  if (auto attr = op->getAttrOfType<mlir::StringAttr>(CVPipeline::kCoreType)) {
    return attr.getValue();
  }
  return "";
}

// Helper: Get CoreType from op and index
llvm::StringRef triton::getCoreTypeWithIndex(Operation *op, int index) {
  llvm::StringRef typeStr = getSsbufferCoreType(op);
  if (typeStr.contains(", ")) {
    llvm::SmallVector<llvm::StringRef> types;
    typeStr.split(types, ", ", -1, false);
    if (index < types.size()) {
      return types[index].trim();
    }
    // LOG_DEBUG("Warning: Core type string has multiple types but value is not
    // "
    //           "an OpResult or index out of range.\n");
    return "";
  }

  return typeStr;
}
