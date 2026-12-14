#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/Module.h"

namespace llvm_module_split {

enum class PartitionStrategy {
  Hash,
  LPT,
  CallGraph,
  Namespace,
};

enum class WeightMode {
  Inst,
  Superlinear,
  Balanced,
};

struct PartitionOptions {
  unsigned num_partitions = 8;
  PartitionStrategy strategy = PartitionStrategy::CallGraph;
  WeightMode weight_mode = WeightMode::Balanced;
  double balance_slack = 1.05;
  bool merge_affinity = true;
  unsigned hub_degree_threshold = 100;
};

struct PartitionResult {
  llvm::DenseMap<const llvm::GlobalValue *, unsigned> gv_to_part;
  std::vector<double> part_weights;
  std::vector<uint64_t> part_insts;
  std::vector<unsigned> part_fns;
  std::vector<unsigned> part_gvs;
  uint64_t total_call_edges = 0;
  uint64_t cut_call_edges = 0;
  uint64_t total_ref_edges = 0;
  uint64_t cut_ref_edges = 0;
  unsigned num_atomic_bundles = 0;
  double elapsed_ms = 0.0;
};

PartitionStrategy parsePartitionStrategy(const std::string &name);
WeightMode parseWeightMode(const std::string &name);

void collectReferencedGVs(
    const llvm::GlobalValue *GV,
    llvm::SmallPtrSetImpl<const llvm::GlobalValue *> &OutRefs);

uint64_t countFunctionInstructions(const llvm::Function &F);

PartitionResult partitionModule(const llvm::Module &M,
                                const PartitionOptions &opts);

}  // namespace llvm_module_split
