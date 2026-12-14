#pragma once

#include <cstdint>
#include <string>

#include "llvm/IR/Module.h"

namespace llvm_module_split {

enum class PrepassMode {
  None,
  DCE,
  DCEMerge,
  Light,
};

struct PrepassStats {
  unsigned fns_before = 0;
  unsigned fns_after = 0;
  unsigned gvs_before = 0;
  unsigned gvs_after = 0;
  uint64_t insts_before = 0;
  uint64_t insts_after = 0;
  double elapsed_ms = 0.0;
};

PrepassMode parsePrepassMode(const std::string &name);
PrepassStats runPrepass(llvm::Module &M, PrepassMode mode);

}  // namespace llvm_module_split
